"""Who copies read-ahead K/V to the GPU: ``gpu_copy="main_thread"`` (the existing behaviour, default)
or ``gpu_copy="worker_stream"``.

Contract: docs/gpu_copy_contract.md; source table: docs/hyperinfer_port_contract.md, row m.

The public HyperInfer code (commit 91df7a2, ``my_pcache_fast.py``) lets the prefetch worker bring the
prefetched K/V all the way to the GPU: inside ``torch.cuda.stream(self._prefetch_stream)`` it copies
each chunk from the store into a page-locked buffer, then from that buffer to a GPU tensor with
``non_blocking=True``, and records a CUDA event (P 1469-1479, 1481-1531, 2104-2118); the request
thread waits for the future and the event when the next layer starts (P 23-35, F 1040, 1636-1657).
Our ports let the worker read the disk only; the request thread copies to the GPU.

``worker_stream`` is that public-code rule, applied the same way to the three stored methods:

  worker          after each disk read of the read-ahead: the bytes go into a page-locked host buffer,
                  then to a GPU tensor with ``non_blocking=True`` inside the worker's own CUDA stream,
                  and a CUDA event is recorded on that stream.
  request thread  right before it uses the data: waits for the event, then writes the GPU tensor into
                  the prefix cache (a GPU-to-GPU write on its own stream).

  FullLoad        every layer's K block and V block (the worker's ``layer_stream`` read-ahead).
  Ours            every byte range of the packed file the worker reads (separator block, one range per layer).
  HyperInfer      the prefetched K chunks and V chunks.  The probe block (read by the worker, copied by the
                  request thread) and the K/V the request thread reads itself (missing chunks, fallback
                  layers, layer 0) are untouched: read, copied and waited for by the request thread.
  IMPRESS         has no K/V prefetch; nothing changes (both values run the same code).

What is read (bytes, order, read calls of FullLoad and Ours), the selection, the stop of the prefetch and the
read-ahead bound (``max_ahead``) are not changed.  The existing request functions are called as they are;
inside ``using("worker_stream")`` the selector class they instantiate is a subclass defined here that
overrides only the worker's read body and the request thread's take-and-write step.

Host memory: FullLoad and HyperInfer read with ``os.pread`` (bytes objects), so the worker copies the
bytes into a page-locked arena that ``prepare`` allocates per store context, outside every request timer
(the packed store of Ours already reads into a page-locked buffer allocated at activation).  This copy
replaces the ``ndarray.copy()`` / ``out[...] = rows`` host copy of the existing path, it is not an extra one.
GPU memory: the worker allocates the GPU tensor of each upload (as the public code does); the request
thread releases it after use with ``Tensor.record_stream`` so that the allocator does not hand the block
to a later upload before the request thread's queued kernels have read it.

``debug_nan`` (gates): every GPU tensor of an upload is filled with NaN bytes -- and that fill is waited
for -- before its copy is queued, and the arena is filled with NaN bytes before the request; a tensor used
before its copy completed would put NaN into the cache, and the generated tokens would differ.
"""
from __future__ import annotations

import contextlib
import time

import numpy as np
import torch

from mmimpress import hyperinfer as h1
from mmimpress import hyperinfer_v2 as h2
from mmimpress import impress_official as io_
from mmimpress.store import IOCounter, byte_range, chunk_span

MAIN_THREAD, WORKER_STREAM = "main_thread", "worker_stream"
GPU_COPY = (MAIN_THREAD, WORKER_STREAM)
NAN_BYTE = 0xFF                      # 0xFFFF is a NaN both as float16 and as bfloat16
FULLLOAD, HYPERINFER, PACKED = "fullload", "hyperinfer", "packed"


def validate(gpu_copy):
    if gpu_copy not in GPU_COPY:
        raise ValueError(f"gpu_copy must be one of {GPU_COPY}, got {gpu_copy!r}")
    return gpu_copy


# ================================================================ mechanism
class Staged:
    """One upload: the GPU tensor (uint8 bytes) and the CUDA event recorded after its copy."""

    __slots__ = ("gpu", "event", "nbytes")

    def __init__(self, gpu, event, nbytes):
        self.gpu, self.event, self.nbytes = gpu, event, int(nbytes)


class WorkerCopy:
    """The worker's CUDA stream and the two sides of the rule.

    ``upload``  worker thread.   ``wait`` / ``retire`` / ``drain``  request thread.
    On a CPU device (host tests) the upload is an ordinary copy and there is no event.
    """

    def __init__(self, device):
        self.device = torch.device(device)
        self.cuda = self.device.type == "cuda"
        self.stream = torch.cuda.Stream(device=self.device) if self.cuda else None
        self.poison = False
        self.wait_events = True          # tests only: False shows what the NaN check sees without the wait
        self.begin_request()

    def begin_request(self, poison=False):
        self.poison = bool(poison)
        self.uploads = self.upload_bytes = self.waits = self.ready = self.retired = 0
        self.upload_seconds = self.wait_seconds = 0.0

    # ------------------------------------------------------------- worker
    def _before_copy(self):
        """Nothing in a request.  Tests queue work on the worker's stream here to delay the copy."""

    def upload(self, host):
        """host: page-locked uint8 tensor (already holding the bytes that were read)."""
        t0 = time.perf_counter()
        if self.cuda:
            if not host.is_pinned():
                raise ValueError("the worker's GPU copy needs a page-locked host buffer")
            with torch.cuda.stream(self.stream):
                gpu = torch.empty(host.shape, dtype=host.dtype, device=self.device)
                if self.poison:                      # gates: the tensor holds NaN until its copy has run
                    gpu.fill_(NAN_BYTE)
                    self.stream.synchronize()
                self._before_copy()
                gpu.copy_(host, non_blocking=True)
                event = torch.cuda.Event()
                event.record(self.stream)
        else:
            gpu = torch.empty(host.shape, dtype=host.dtype)
            if self.poison:
                gpu.fill_(NAN_BYTE)
            gpu.copy_(host)
            event = None
        self.uploads += 1
        self.upload_bytes += int(host.numel())
        self.upload_seconds += time.perf_counter() - t0
        return Staged(gpu, event, host.numel())

    # ----------------------------------------------------- request thread
    def wait(self, staged):
        """The uploaded tensor, after its copy completed."""
        t0 = time.perf_counter()
        if staged.event is not None:
            ready = bool(staged.event.query())
            if self.wait_events:
                staged.event.synchronize()
        else:
            ready = True
        self.waits += 1
        self.ready += int(ready)
        self.wait_seconds += time.perf_counter() - t0
        return staged.gpu

    def retire(self, staged):
        """Drop an upload after the request thread queued its use on its own stream."""
        gpu, staged.gpu = staged.gpu, None
        if gpu is not None:
            if self.cuda:
                gpu.record_stream(torch.cuda.current_stream(self.device))
            self.retired += 1

    def drain(self):
        """Nothing of this worker stream is in flight afterwards (end of a request)."""
        if self.cuda:
            self.stream.synchronize()

    def summary(self):
        return {"mode": WORKER_STREAM, "uploads": int(self.uploads), "upload_bytes": int(self.upload_bytes),
                "worker_upload_call_ms": self.upload_seconds * 1e3, "event_waits": int(self.waits),
                "events_done_on_arrival": int(self.ready), "event_wait_ms": self.wait_seconds * 1e3,
                "retired": int(self.retired), "debug_nan": bool(self.poison)}


_COPIERS = {}


def warm_host_allocator(max_bytes=1 << 31, min_bytes=1 << 25):
    """Outside every timer, once per process: one page-locked block of every power-of-two size up to
    ``max_bytes`` is allocated and released.  PyTorch keeps released page-locked blocks by size class, so a
    later arena of any store context is taken from them (microseconds) instead of being page-locked anew
    (hundreds of milliseconds) between a journal line and a request."""
    if not torch.cuda.is_available():
        return []
    sizes, n = [], int(min_bytes)
    while n <= int(max_bytes):
        sizes.append(n)
        n *= 2
    for n in sizes:
        torch.empty(n, dtype=torch.uint8, pin_memory=True)
    return sizes


def copier_for(device):
    """One worker stream per device, for the life of the process (created outside request timers)."""
    device = torch.device(device)
    key = (device.type, device.index if device.index is not None else (torch.cuda.current_device() if device.type == "cuda" else 0))
    if key not in _COPIERS:
        _COPIERS[key] = WorkerCopy(device)
    return _COPIERS[key]


class PinnedArena:
    """Page-locked host bytes; ``put`` copies a blob that was read into its slot and returns that slot."""

    def __init__(self, nbytes):
        self.nbytes = int(nbytes)
        self.buf = torch.empty(self.nbytes, dtype=torch.uint8, pin_memory=torch.cuda.is_available())
        self.np = self.buf.numpy()

    def put(self, offset, blob):
        n = len(blob)
        if offset < 0 or offset + n > self.nbytes:
            raise ValueError("read does not fit its arena slot")
        np.copyto(self.np[offset:offset + n], np.frombuffer(blob, dtype=np.uint8))
        return self.buf[offset:offset + n]

    def fill(self, byte):
        self.buf.fill_(byte)


def _layer_bytes(reader):
    m = reader.meta
    return int(m["v_token_num"]) * int(m["num_heads"]) * int(m["head_dim"]) * int(reader.itemsize)


def _arena(ctx, family):
    arenas = ctx.__dict__.setdefault("_gpu_copy_arenas", {})
    if family not in arenas:
        n = _layer_bytes(ctx.reader)
        # FullLoad: one slot per (layer, kind).  HyperInfer: per (layer parity, kind) -- the job of layer l+2
        # is submitted after every copy of layer l's job completed.
        arenas[family] = PinnedArena((int(ctx.meta["num_layers"]) if family == FULLLOAD else 2) * 2 * n)
    return arenas[family]


def prepare(ctx, family, gpu_copy=WORKER_STREAM, debug_nan=False, device=None):
    """Outside the request timer: the worker stream of the device and the store context's page-locked arena.

    family: "fullload" | "hyperinfer" | "packed" (the packed store has its own page-locked buffer)."""
    validate(gpu_copy)
    if gpu_copy != WORKER_STREAM:
        return None
    if family not in (FULLLOAD, HYPERINFER, PACKED):
        raise ValueError(family)
    copier_for(device if device is not None else _device_of(ctx))
    if family == PACKED:
        if debug_nan:
            _packed_buffer(ctx).fill_(NAN_BYTE)
        return None
    arena = _arena(ctx, family)
    if debug_nan:
        arena.fill(NAN_BYTE)
    return arena


def _device_of(ctx, runner=None):
    """The device of the request's prefix cache (the context's, else the model's)."""
    for owner in (getattr(ctx, "cache", None), ctx):
        dev = getattr(owner, "device", None) if owner is not None else None
        if dev is not None:
            return torch.device(dev)
    if runner is None:
        raise AttributeError("the store context names no device")
    return torch.device(runner.model.device)


def _packed_buffer(ctx):
    reader = getattr(ctx, "reader", None)
    return reader.buf if reader is not None and hasattr(reader, "buf") else ctx.buffer


def stored_dtype(reader):
    return torch.from_numpy(np.empty(0, dtype=reader.np_dtype)).dtype


# ----------------------------------------------------- the worker's reads
def read_full_staged(reader, layer, kind, counter, arena, copier):
    """``ChunkReader.read_full`` (the same single pread and the same accounting) whose bytes go to the
    page-locked arena and from there to the GPU on the worker's stream."""
    m = reader.meta
    if m.get("storage_policy") in ("prefix25", "prefix25_layerwise"):
        raise ValueError("FullLoad is unavailable for a prefix25 store")
    nbytes = _layer_bytes(reader)
    blobs = reader._read(layer, kind, [(0, nbytes)], counter, kind, m["n_chunks_per_layer"])
    slot = (2 * int(layer) + (0 if kind == "k" else 1)) * nbytes
    return copier.upload(arena.put(slot, blobs[0][1]))


def read_chunk_staged(reader, layer, kind, cid, counter, arena, copier):
    """``hyperinfer.read_one_chunk`` (the same single pread) -> page-locked arena -> GPU on the worker's stream."""
    m = reader.meta
    H, hd = int(m["num_heads"]), int(m["head_dim"])
    s, e = chunk_span(int(cid), int(m["v_token_num"]), int(m["chunk_size"]))
    off, ln = byte_range(s, e, H, hd, reader.itemsize)
    blobs = reader._read(layer, kind, [(off, ln)], counter, kind, 1)
    slot = (2 * (int(layer) % 2) + (0 if kind == "k" else 1)) * _layer_bytes(reader) + off
    return copier.upload(arena.put(slot, blobs[0][1]))


# ====================================================== settings of a request
class _Settings:
    def __init__(self, debug_nan):
        self.debug_nan = bool(debug_nan)


_ACTIVE = None


def _settings():
    if _ACTIVE is None:
        raise RuntimeError("a worker_stream selector was created outside gpu_copy.using('worker_stream')")
    return _ACTIVE


@contextlib.contextmanager
def _swapped(swaps, settings):
    global _ACTIVE
    if _ACTIVE is not None:
        raise RuntimeError("gpu_copy.using is not re-entrant")
    saved = [(mod, name, getattr(mod, name)) for mod, name, _ in swaps]
    for mod, name, new in swaps:
        setattr(mod, name, new)
    _ACTIVE = settings
    try:
        yield
    finally:
        _ACTIVE = None
        for mod, name, old in saved:
            setattr(mod, name, old)


def _llava_swaps():
    from mmimpress import packed_serve, serve
    from mmimpress.llava15 import serve as l15
    return [(serve, "LayerSelector", WorkerStreamLayerSelector), (packed_serve, "PackedStreamSelector", WorkerStreamPackedSelector),
            (l15, "Llava15StreamSelector", WorkerStreamLlava15Selector), (h2, "HyperInferSelector", WorkerStreamHyperInferSelector)]


def using(gpu_copy, *, debug_nan=False):
    """Context in which the existing LLaVA request functions (``Server.request(mode="fullload",
    prefetch="layer_stream")``, ``request_packed(readahead="layer_stream")``,
    ``request_llava15_packed(readahead="layer_stream")``, ``hyperinfer_v2.request_hyperinfer``) serve with
    the given copy rule.  "main_thread": nothing is touched."""
    validate(gpu_copy)
    if gpu_copy == MAIN_THREAD:
        if debug_nan:
            raise ValueError("debug_nan belongs to gpu_copy='worker_stream'")
        return contextlib.nullcontext()
    return _swapped(_llava_swaps(), _Settings(debug_nan))


@contextlib.contextmanager
def host_copy_converts_on_gpu():
    """Reference arms only -- not a value of ``gpu_copy``.

    ``PrefixCache.write`` / ``write_full`` copy with ``vals.to(device, dtype)``.  For a blocking copy from the
    host PyTorch converts the dtype on the host first, so with a float16 store and a bfloat16 cache the request
    thread spends host time on the conversion.  Under ``gpu_copy="worker_stream"`` the stored bytes are uploaded
    as they are and converted on the GPU.  This context keeps the copy on the request thread (blocking) and
    moves only the conversion to the GPU, so that the two effects can be told apart.  The bits written are the
    same (every float16 pattern but NaN payloads).  Yields a counter of the writes that ran this way."""
    from mmimpress.serve import PrefixCache
    write, write_full = PrefixCache.write, PrefixCache.write_full
    seen = {"writes": 0}

    def _write(self, layer, kind, rows, vals):
        buf = (self.k if kind == "k" else self.v)[layer]
        idx = rows.to(self.device) + self.v_start
        buf[0, :, idx, :] = vals.to(self.device).to(self.dtype).permute(1, 0, 2)
        seen["writes"] += 1

    def _write_full(self, layer, kind, block):
        buf = (self.k if kind == "k" else self.v)[layer]
        buf[0, :, self.v_start:, :] = block.to(self.device).to(self.dtype).permute(1, 0, 2)
        seen["writes"] += 1

    PrefixCache.write, PrefixCache.write_full = _write, _write_full
    try:
        yield seen
    finally:
        PrefixCache.write, PrefixCache.write_full = write, write_full


def _finite_rows(cache, meta, layers, kinds=("k", "v")):
    """Gates: are the visual rows of the given layers finite in the request's GPU cache?"""
    v0, p0 = int(meta["v_token_start"]), int(meta["v_token_start"]) + int(meta["v_token_num"])
    bad = []
    for li in layers:
        for kind in kinds:
            buf = (cache.k if kind == "k" else cache.v)[li]
            if not bool(torch.isfinite(buf[0, :, v0:p0]).all()):
                bad.append([int(li), kind])
    return bad


# ================================================================= FullLoad
def _layer_selector_base():
    from mmimpress.serve import LayerSelector
    return LayerSelector


class WorkerStreamLayerSelector(_layer_selector_base()):
    """``serve.LayerSelector`` whose FullLoad layer stream uploads on the worker.  Every other mode is the parent's."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ws = _settings()
        self._copier = self._arena_ = None
        self._nan_layers = None
        if self._stream_on:
            self._copier = copier_for(_device_of(self.ctx, self.runner))
            self._copier.begin_request(self._ws.debug_nan)
            self._arena_ = _arena(self.ctx, FULLLOAD)
            self._dtype = stored_dtype(self.ctx.reader)

    def _stream_read(self, li):
        if self._copier is None:
            return super()._stream_read(li)
        counter = IOCounter()
        k = read_full_staged(self.ctx.reader, li, "k", counter, self._arena_, self._copier)
        v = read_full_staged(self.ctx.reader, li, "v", counter, self._arena_, self._copier)
        return k, v, counter

    def _load_layer_stream(self, li):
        if self._copier is None:
            return super()._load_layer_stream(li)
        m = self.ctx.meta
        shape = (int(m["v_token_num"]), int(m["num_heads"]), int(m["head_dim"]))
        t0 = time.perf_counter()
        k, v, counter = self._stream.take(li)
        self.read_blocked_seconds += time.perf_counter() - t0
        self._fold(counter)
        for kind, staged in (("k", k), ("v", v)):
            block = self._copier.wait(staged).view(self._dtype).view(shape)
            self.ctx.cache.write_full(li, kind, block)
            self._copier.retire(staged)

    def close_readahead(self):
        super().close_readahead()
        if self._copier is not None:
            self._copier.drain()
            if self._ws.debug_nan and self._nan_layers is None and self.ctx.cache.k is not None:
                self._nan_layers = _finite_rows(self.ctx.cache, self.ctx.meta, sorted(self.done))

    def gpu_copy_stats(self):
        if self._copier is None:
            return {"mode": MAIN_THREAD}
        out = self._copier.summary()
        if self._ws.debug_nan:
            out["non_finite_cache_rows_after_request"] = self._nan_layers
        return out

    def stats(self):
        return dict(super().stats(), gpu_copy=self.gpu_copy_stats())


# ===================================================================== Ours
class _GpuPackedReader:
    """The packed reader as ``_scatter_layer`` sees it: the layer / separator views are views of the
    worker's uploads (GPU) instead of views of the page-locked host buffer."""

    def __init__(self, base, owner):
        self._base, self._owner = base, owner

    def __getattr__(self, name):
        return getattr(self._base, name)

    def layer_view(self, layer, kind):
        gpu = self._owner._gpu.get(layer)
        if gpu is None:                                   # a layer without rows: nothing was read or uploaded
            return self._base.layer_view(layer, kind)
        b = self._base
        k = int(b.table[layer]["rows"])
        n = k * b.row_bytes
        part = gpu[:n] if kind == "k" else gpu[n:2 * n]
        return part.view(torch.float16).view(k, b.H, b.hd)

    def sep_view(self):
        gpu = self._owner._gpu.get("sep")
        if gpu is None:
            return self._base.sep_view()
        b = self._base
        n = 2 * b.L * b.n_sep * b.H * b.hd
        return gpu[:n * 2].view(torch.float16).view(2, b.L, b.n_sep, b.H, b.hd)


class _PackedContext:
    def __init__(self, ctx, owner):
        self._ctx = ctx
        self.meta = ctx.meta
        self.reader = _GpuPackedReader(ctx.reader, owner)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


class _PackedWorkerStream:
    """Mixin for the two layer-stream selectors of the packed store (LLaVA-NeXT, LLaVA-1.5)."""

    def _ws_init(self):
        self._ws = _settings()
        self._copier = copier_for(_device_of(self.ctx, self.runner))
        self._copier.begin_request(self._ws.debug_nan)
        self._base_ctx = self.ctx
        self._staged, self._gpu = {}, {}
        self._nan_layers = None
        self.ctx = _PackedContext(self.ctx, self)

    def _read_item(self, key):
        """Worker body: the parent's ``preadv`` into the page-locked buffer, then that range to the GPU."""
        out = super()._read_item(key)
        offset, length = self._plan[key]
        if length:
            self._staged[key] = self._copier.upload(self._base_ctx.reader.buf[offset:offset + length])
        return out

    def _take(self, key):
        super()._take(key)
        staged = self._staged.get(key)
        if staged is not None:
            self._gpu[key] = self._copier.wait(staged)

    def _scatter_layer(self, li, *args):
        super()._scatter_layer(li, *args)
        self._gpu.pop(li, None)
        staged = self._staged.pop(li, None)
        if staged is not None:
            self._copier.retire(staged)

    def close(self):
        super().close()
        self._copier.drain()
        if self._ws.debug_nan and self._nan_layers is None and self._base_ctx.cache.k is not None:
            self._nan_layers = self._kept_rows_not_finite()
        self._gpu.clear()
        for staged in list(self._staged.values()):
            self._copier.retire(staged)
        self._staged.clear()

    def _kept_rows_not_finite(self):
        ctx, cache = self._base_ctx, self._base_ctx.cache
        v0 = int(ctx.meta["v_token_start"])
        bad = []
        for li in sorted(self.done):
            rows = (ctx.layer_rows[li] if self.original_rows else torch.arange(self.k_per_layer[li])).to(cache.device) + v0
            for kind, buf in (("k", cache.k[li]), ("v", cache.v[li])):
                if not bool(torch.isfinite(buf[0, :, rows]).all()):
                    bad.append([int(li), kind])
        return bad

    def gpu_copy_stats(self):
        out = self._copier.summary()
        if self._ws.debug_nan:
            out["non_finite_cache_rows_after_request"] = self._nan_layers
        return out

    def stats(self):
        return dict(super().stats(), gpu_copy=self.gpu_copy_stats())


def _packed_bases():
    from mmimpress.llava15.serve import Llava15StreamSelector
    from mmimpress.packed_serve import PackedStreamSelector
    return PackedStreamSelector, Llava15StreamSelector


class WorkerStreamPackedSelector(_PackedWorkerStream, _packed_bases()[0]):
    """``packed_serve.PackedStreamSelector`` (LLaVA-NeXT Ours) with the worker's upload."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ws_init()


class WorkerStreamLlava15Selector(_PackedWorkerStream, _packed_bases()[1]):
    """``llava15.serve.Llava15StreamSelector`` (LLaVA-1.5 Ours) with the worker's upload."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ws_init()


# =============================================================== HyperInfer
class _Partial:
    """What ``read_full`` returns on a fallback layer that had prefetched chunks: the rows the request
    thread read itself (the prefetched rows are already in the cache)."""

    __slots__ = ("rows", "vals")

    def __init__(self, rows, vals):
        self.rows, self.vals = rows, vals


class _HyperReader(h2._Reader):
    """``hyperinfer_v2._Reader`` for prefetched chunks that are on the GPU.

    The first K/V read of a layer joins that layer's job (parent) and waits for the job's uploads (owner).
    Prefetched chunks the layer needs are left for the cache write that follows (``_HyperCache``); the other
    chunks are read from the store with the parent's read call (adjacent ones in one pread) and returned
    to the IMPRESS selector, which copies them as before.
    """

    def _split(self, layer, kind, cids, buf, counter, max_gap=0):
        base, owner, m = self._base, self._owner, self._base.meta
        vn, H, hd, cs = int(m["v_token_num"]), int(m["num_heads"]), int(m["head_dim"]), int(m["chunk_size"])
        hit = [c for c in cids if c in buf]
        miss = [c for c in cids if c not in buf]
        if hit:                                            # written by the cache write that follows this read
            spans = [chunk_span(c, vn, cs) for c in hit]
            owner._hits[(layer, kind)] = (torch.cat([torch.arange(s, e) for s, e in spans]),
                                          [(buf[c], e - s) for c, (s, e) in zip(hit, spans)])
        t1 = time.perf_counter()
        if miss:
            row_bytes = H * hd * base.itemsize
            spans = [chunk_span(c, vn, cs) for c in miss]
            start, total = {}, 0
            for c, (s, e) in zip(miss, spans):
                start[c] = total
                total += e - s
            out = np.empty((total, H, hd), dtype=base.np_dtype)
            ranges = [byte_range(s, e, H, hd, base.itemsize) for s, e in spans]
            blobs = base._read(layer, kind, ranges, counter, kind, len(miss), max_gap)
            for off, blob in blobs:
                first = (off // row_bytes) // cs
                n = len(blob) // row_bytes
                out[start[first]:start[first] + n] = np.frombuffer(blob, dtype=base.np_dtype).reshape(n, H, hd)
            rows_m, vals_m = torch.cat([torch.arange(s, e) for s, e in spans]), torch.from_numpy(out)
        else:
            rows_m = torch.empty(0, dtype=torch.long)
            vals_m = torch.from_numpy(np.empty((0, H, hd), dtype=base.np_dtype))
        owner._note_read(layer, kind, cids, miss, 0.0, time.perf_counter() - t1)
        return rows_m, vals_m

    def read_chunks(self, layer, kind, cids, counter=None, max_gap=0):
        buf = self._owner._begin_reads(layer).get(kind)
        if not buf:
            return super().read_chunks(layer, kind, cids, counter, max_gap)
        return self._split(layer, kind, sorted(set(int(c) for c in cids)), buf, counter, max_gap)

    def read_full(self, layer, kind, counter=None):
        buf = self._owner._begin_reads(layer).get(kind)
        if not buf:
            return super().read_full(layer, kind, counter)
        every = list(range(int(self._base.meta["n_chunks_per_layer"])))
        return _Partial(*self._split(layer, kind, every, buf, counter))


class _HyperCache(h1._Cache):
    """The timed prefix cache.  A write first takes the layer's prefetched chunks that the read before it
    found on the GPU (each one after its event), then the rows the request thread read itself."""

    def write(self, layer, kind, rows, vals):
        owner = self._owner
        hits = owner._hits.pop((layer, kind), None)
        t0 = time.perf_counter()
        if hits is not None:
            rows_h, staged = hits
            m = owner._base_ctx.meta
            H, hd = int(m["num_heads"]), int(m["head_dim"])
            parts = [owner._copier.wait(st).view(owner._dtype).view(n, H, hd) for st, n in staged]
            self._base.write(layer, kind, rows_h, parts[0] if len(parts) == 1 else torch.cat(parts))
        if hits is None or int(rows.numel()):
            self._base.write(layer, kind, rows, vals)
        owner._gpu_load_s[layer] = owner._gpu_load_s.get(layer, 0.0) + time.perf_counter() - t0

    def write_full(self, layer, kind, block):
        if isinstance(block, _Partial):                    # fallback layer that had prefetched chunks
            return self.write(layer, kind, block.rows, block.vals)
        return super().write_full(layer, kind, block)


class _HyperContext:
    def __init__(self, ctx, owner):
        self._ctx = ctx
        self.meta = ctx.meta
        self.reader = _HyperReader(ctx.reader, owner)
        self.cache = _HyperCache(ctx.cache, owner)

    def __getattr__(self, name):
        return getattr(self._ctx, name)


class HyperWorkerStream:
    """Mixin in front of ``hyperinfer_v2.HyperInferSelector`` (or a subclass of it): the prefetched K/V
    chunks are uploaded by the worker.  The probe block, the stop, the selection and the reads of the
    request thread are the parent's."""

    _read_probe = staticmethod(io_.read_probe_block)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ws = _settings()
        self._copier = None
        if self.kv_prefetch == "off":
            return
        self._copier = copier_for(_device_of(self._base_ctx, self.runner))
        self._copier.begin_request(self._ws.debug_nan)
        self._arena_ = _arena(self._base_ctx, HYPERINFER)
        self._dtype = stored_dtype(self._base_ctx.reader)
        self.ctx = _HyperContext(self._base_ctx, self)
        self._event_wait_s = {}
        self._hits = {}                 # (layer, kind) -> (rows, [(upload, rows of the chunk)]) until the cache write

    def _read_chunk(self, reader, layer, kind, cid, counter):
        return read_chunk_staged(reader, layer, kind, cid, counter, self._arena_, self._copier)

    def _submit(self, li):
        if self._copier is None:
            return super()._submit(li)
        nxt = li + 1
        if nxt >= self._base_ctx.meta["num_layers"]:
            return
        job = h2.PrefetchJob(nxt, self.keep_masks[li])
        job.future = self._executor.submit(h2.run_prefetch_job, job, self._base_ctx.reader, self._maps[nxt - 1],
                                           self._base_ctx.meta["chunk_size"], self._read_probe, self._read_chunk)
        self._job = job
        self._submit_at = time.perf_counter()
        self.layers.setdefault(li, {})["submitted_at"] = self._submit_at

    def _begin_reads(self, li):
        fresh = self._copier is not None and self._cur is not None and self._cur.layer == li
        buffers = super()._begin_reads(li)                 # joins the worker (the read in flight ends here)
        if fresh:
            job = self.jobs[li]
            t0 = time.perf_counter()
            last = None
            for kind, cid, *_ in job.reads:                # uploads were queued in this order on one stream
                last = job.done[kind][cid]
            if last is not None:
                self._copier.wait(last)                    # every copy of the job is done
            wait = time.perf_counter() - t0
            self._event_wait_s[li] = wait
            self.read_blocked_seconds += wait
        return buffers

    def _run(self, li, layer, h, kwargs):
        super()._run(li, layer, h, kwargs)
        if self._copier is not None:
            self._retire(self.jobs.get(li))

    def _retire(self, job):
        if job is None:
            return
        for kind in h2.KINDS:
            for staged in job.done[kind].values():
                if isinstance(staged, Staged):
                    self._copier.retire(staged)

    def __exit__(self, *exc):
        if self._copier is None:
            return super().__exit__(*exc)
        pending = [j for j in (self._job, self._cur) if j is not None]
        out = super().__exit__(*exc)
        self._copier.drain()
        for job in pending + list(self.jobs.values()):
            self._retire(job)
        return out

    def gpu_copy_stats(self):
        if self._copier is None:
            return {"mode": MAIN_THREAD}
        out = self._copier.summary()
        out["job_event_wait_ms"] = 1e3 * float(sum(self._event_wait_s.values()))
        return out

    def stats(self):
        return dict(super().stats(), gpu_copy=self.gpu_copy_stats())


class WorkerStreamHyperInferSelector(HyperWorkerStream, h2.HyperInferSelector):
    """LLaVA-NeXT / LLaVA-1.5 HyperInfer with the worker's upload of the prefetched chunks."""


class HeldStop:
    """Gates only: the stop of every prefetch job waits until the worker has read every predicted chunk
    (``_before_stop``), so that what is prefetched -- and with it the bytes and the read calls of the
    request -- does not depend on timing.  Not a timing arm."""

    def _before_stop(self, li, job):
        job.future.result()


class HeldHyperInferSelector(HeldStop, h2.HyperInferSelector):
    pass


class HeldWorkerStreamHyperInferSelector(HeldStop, WorkerStreamHyperInferSelector):
    pass


@contextlib.contextmanager
def held_stop(gpu_copy):
    """Gates only: ``hyperinfer_v2.request_hyperinfer`` with the held stop, under either copy rule."""
    validate(gpu_copy)
    if gpu_copy == MAIN_THREAD:
        prev = h2.HyperInferSelector
        h2.HyperInferSelector = HeldHyperInferSelector
        try:
            yield
        finally:
            h2.HyperInferSelector = prev
    else:
        swaps = [(m, n, c) if (m, n) != (h2, "HyperInferSelector") else (m, n, HeldWorkerStreamHyperInferSelector)
                 for m, n, c in _llava_swaps()]
        with _swapped(swaps, _Settings(False)):
            yield


# ================================================================= requests
def request_fullload(server, ctx, *, gpu_copy=MAIN_THREAD, debug_nan=False, **kwargs):
    """FullLoad with the layer-ordered read-ahead: ``server.request(ctx, mode="fullload", prefetch="layer_stream", ...)``."""
    validate(gpu_copy)
    kwargs.setdefault("prefetch", "layer_stream")
    if gpu_copy == WORKER_STREAM and kwargs["prefetch"] != "layer_stream":
        raise ValueError("gpu_copy='worker_stream' applies to the worker's read-ahead (prefetch='layer_stream')")
    prepare(ctx, FULLLOAD, gpu_copy, debug_nan, server.runner.model.device)
    with using(gpu_copy, debug_nan=debug_nan):
        return server.request(ctx, mode="fullload", **kwargs)


def request_packed(server, ctx, *, gpu_copy=MAIN_THREAD, debug_nan=False, **kwargs):
    """Ours on LLaVA-NeXT: ``packed_serve.request_packed(..., readahead="layer_stream")``."""
    from mmimpress import packed_serve
    return _request_packed(packed_serve.request_packed, server, ctx, gpu_copy, debug_nan, kwargs)


def request_llava15_packed(server, ctx, *, gpu_copy=MAIN_THREAD, debug_nan=False, **kwargs):
    """Ours on LLaVA-1.5: ``llava15.serve.request_llava15_packed(..., readahead="layer_stream")``."""
    from mmimpress.llava15 import serve as l15
    return _request_packed(l15.request_llava15_packed, server, ctx, gpu_copy, debug_nan, kwargs)


def _request_packed(fn, server, ctx, gpu_copy, debug_nan, kwargs):
    validate(gpu_copy)
    kwargs.setdefault("readahead", "layer_stream")
    if gpu_copy == WORKER_STREAM and kwargs["readahead"] != "layer_stream":
        raise ValueError("gpu_copy='worker_stream' applies to the worker's read-ahead (readahead='layer_stream')")
    prepare(ctx, PACKED, gpu_copy, debug_nan, server.runner.model.device)
    with using(gpu_copy, debug_nan=debug_nan):
        return fn(server, ctx, **kwargs)


def request_hyperinfer(server, ctx, suffix_ids, *, gpu_copy=MAIN_THREAD, **kwargs):
    """``hyperinfer_v2.request_hyperinfer``; with ``debug_unread_nan`` the uploads are NaN-filled first as well."""
    validate(gpu_copy)
    debug = bool(kwargs.get("debug_unread_nan", False)) and gpu_copy == WORKER_STREAM
    if kwargs.get("kv_prefetch", "async") != "off":
        prepare(ctx, HYPERINFER, gpu_copy, debug, server.runner.model.device)
    with using(gpu_copy, debug_nan=debug):
        return h2.request_hyperinfer(server, ctx, suffix_ids, **kwargs)


def request_impress(server, ctx, suffix_ids, *, gpu_copy=MAIN_THREAD, **kwargs):
    """IMPRESS (``impress_official.request_official``).  It prefetches no K/V, so the two values of
    ``gpu_copy`` run the same code; the option exists so that an arm can state it."""
    validate(gpu_copy)
    with using(gpu_copy):
        return io_.request_official(server, ctx, suffix_ids, **kwargs)


__all__ = ["MAIN_THREAD", "WORKER_STREAM", "GPU_COPY", "validate", "Staged", "WorkerCopy", "copier_for", "warm_host_allocator", "PinnedArena", "prepare",
           "using", "held_stop", "host_copy_converts_on_gpu", "read_full_staged", "read_chunk_staged", "WorkerStreamLayerSelector", "WorkerStreamPackedSelector",
           "WorkerStreamLlava15Selector", "HyperWorkerStream", "WorkerStreamHyperInferSelector", "HeldStop", "request_fullload",
           "request_packed", "request_llava15_packed", "request_hyperinfer", "request_impress"]
