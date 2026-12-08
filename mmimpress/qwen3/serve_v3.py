"""``gpu_copy`` for the Qwen3-VL stored-KV requests (docs/gpu_copy_contract.md).

``mmimpress/qwen3/serve.py`` and ``serve_v2.py`` are not changed.  Every function here takes
``gpu_copy="main_thread"`` (default: the existing request, called as it is) or ``"worker_stream"``
(``mmimpress.gpu_copy``: the read-ahead worker copies what it read from a page-locked buffer to the GPU
with ``non_blocking=True`` on its own CUDA stream and records an event; the request thread waits for the
event right before it writes the data into the prefix cache).

  FullLoad     every layer's K and V block of the worker's layer-ordered read-ahead
  Ours         every per-layer byte range of the packed file (``readahead="layer_stream"``)
  HyperInfer   the prefetched K / V chunks; the probe block and the request thread's own reads are untouched
  IMPRESS      no K/V prefetch: the same code under both values

Ours has one more, older switch that only concerns ``gpu_copy="main_thread"``: ``hook_copy`` -- how the
request thread's hook copies a layer's range ("blocking": README 61, the LLaVA call; "non_blocking":
README 60, kept as a reference arm).
"""
from __future__ import annotations

import contextlib
import time

import torch

from mmimpress import gpu_copy as GC
from mmimpress.store import IOCounter

from . import serve as S1
from . import serve_v2 as V2
from . import store as S
from . import store_v2 as S2

MAIN_THREAD, WORKER_STREAM, GPU_COPY = GC.MAIN_THREAD, GC.WORKER_STREAM, GC.GPU_COPY
HOOK_COPY = V2.GPU_COPY                               # ("non_blocking", "blocking")


# ================================================================= FullLoad
class WorkerStreamFullLoadSelector(S1.FullLoadSelector):
    """``serve.FullLoadSelector`` whose read-ahead worker uploads each block."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._ws = GC._settings()
        if self._executor is None:
            raise ValueError("gpu_copy='worker_stream' needs the read-ahead worker")
        self._copier = GC.copier_for(self.ctx.cache.device)
        self._copier.begin_request(self._ws.debug_nan)
        self._arena = GC._arena(self.ctx, GC.FULLLOAD)
        self._dtype = GC.stored_dtype(self.ctx.reader)
        self._nan_layers = None

    def _read_item(self, li):
        counter = IOCounter()
        k = GC.read_full_staged(self.ctx.reader, li, "k", counter, self._arena, self._copier)
        v = GC.read_full_staged(self.ctx.reader, li, "v", counter, self._arena, self._copier)
        return k, v, counter

    def _hook(self, li):
        m = self.ctx.meta
        shape = (int(m["v_token_num"]), int(m["num_heads"]), int(m["head_dim"]))

        def hook(module, args, kwargs):
            if li in self.done:
                return                     # decoding: nothing left to load
            t0 = time.perf_counter()
            k, v, counter = self._stream.take(li)
            self.read_blocked_seconds += time.perf_counter() - t0
            for kind, d in counter.per_kind.items():
                self.io.record(kind, d["bytes"], d["seconds"], preads=d["preads"], units=d["units"])
            for kind, staged in (("k", k), ("v", v)):
                self.ctx.cache.write_full(li, kind, self._copier.wait(staged).view(self._dtype).view(shape))
                self._copier.retire(staged)
            self.done.add(li)
            self.hook_seconds += time.perf_counter() - t0
        return hook

    def __exit__(self, *exc):
        out = super().__exit__(*exc)
        self._copier.drain()
        if self._ws.debug_nan and self.ctx.cache.k is not None:
            self._nan_layers = GC._finite_rows(self.ctx.cache, self.ctx.meta, sorted(self.done))
        return out

    def stats(self):
        gc = self._copier.summary()
        if self._ws.debug_nan:
            gc["non_finite_cache_rows_after_request"] = self._nan_layers
        return dict(super().stats(), gpu_copy=gc)


# ===================================================================== Ours
class WorkerStreamPackedSelector(V2.PackedStreamSelector):
    """``serve_v2.PackedStreamSelector`` whose read-ahead worker uploads each layer's range."""

    def __init__(self, runner, ctx, counter, executor=None, max_ahead=None, poison=False, gpu_copy="blocking"):
        super().__init__(runner, ctx, counter, executor, max_ahead, poison=poison, gpu_copy="blocking")
        self._ws = GC._settings()
        if executor is None:
            raise ValueError("gpu_copy='worker_stream' needs the read-ahead worker")
        if not ctx.buffer.is_pinned() and ctx.device.type == "cuda":
            raise ValueError("gpu_copy='worker_stream' needs the page-locked host buffer")
        self.gpu_copy = WORKER_STREAM
        self._copier = GC.copier_for(ctx.device)
        self._copier.begin_request(self._ws.debug_nan or poison)
        self._staged = {}

    def _read_item(self, li):
        out = super()._read_item(li)                     # the same preadv into the page-locked buffer
        _, offset, length = self.ranges[li]
        self._staged[li] = self._copier.upload(self.ctx.buffer[offset:offset + length])
        return out

    def _hook(self, li):
        def hook(module, args, kwargs):
            if li in self.done:
                return                     # decoding: nothing left to load
            t0 = time.perf_counter()
            n, dt, counter = self._stream.take(li)
            t1 = time.perf_counter()
            self.read_blocked_seconds += t1 - t0
            for kind, d in counter.per_kind.items():
                self.io.record(kind, d["bytes"], d["seconds"], preads=d["preads"], units=d["units"])
            self.read_bytes += n
            self.read_calls += 1
            self.worker_read_seconds += dt
            staged = self._staged.pop(li)
            block = self._copier.wait(staged).view(torch.bfloat16).view(2, self.H, self.R, self.hd)
            self.k[li][0, :, self.v0:] = block[0]
            self.v[li][0, :, self.v0:] = block[1]
            self._copier.retire(staged)
            self.done.add(li)
            now = time.perf_counter()
            self.copy_seconds += now - t1
            self.hook_seconds += now - t0
        return hook

    def __exit__(self, *exc):
        out = super().__exit__(*exc)
        self._copier.drain()
        for staged in list(self._staged.values()):
            self._copier.retire(staged)
        self._staged.clear()
        return out

    def stats(self):
        return dict(super().stats(), gpu_copy=WORKER_STREAM, gpu_copy_stats=self._copier.summary())


# =============================================================== HyperInfer
class WorkerStreamHyperInferSelectorKV(GC.HyperWorkerStream, V2.Qwen3HyperInferSelectorKV):
    """The KV-head HyperInfer selector with the worker's upload of the prefetched chunks."""

    _read_probe = staticmethod(S.read_probe_block)


class WorkerStreamHyperInferSelector(GC.HyperWorkerStream, S1.Qwen3HyperInferSelector):
    """The query-head HyperInfer selector (README 59) with the worker's upload."""

    _read_probe = staticmethod(S.read_probe_block)


class HeldHyperInferSelectorKV(GC.HeldStop, V2.Qwen3HyperInferSelectorKV):
    pass


class HeldWorkerStreamHyperInferSelectorKV(GC.HeldStop, WorkerStreamHyperInferSelectorKV):
    pass


# ============================================================== the switches
@contextlib.contextmanager
def _selectors(kv_cls, qh_cls=None):
    prev = dict(V2.SELECTORS)
    V2.SELECTORS[V2.KV_HEAD] = (prev[V2.KV_HEAD][0], kv_cls)
    prev_qh = S1.Qwen3HyperInferSelector
    if qh_cls is not None:
        V2.SELECTORS[V2.QUERY_HEAD] = (prev[V2.QUERY_HEAD][0], qh_cls)
        S1.Qwen3HyperInferSelector = qh_cls
    try:
        yield
    finally:
        V2.SELECTORS.clear()
        V2.SELECTORS.update(prev)
        S1.Qwen3HyperInferSelector = prev_qh


def using(gpu_copy, *, debug_nan=False, held_stop=False):
    """Context in which ``serve.request_fullload``, ``serve_v2.request_ours(readahead="layer_stream")`` and
    ``serve_v2.request_hyperinfer`` serve with the given copy rule.  ``held_stop`` (gates only): every
    prefetch job is read to its end before its stop, under either rule."""
    GC.validate(gpu_copy)
    if gpu_copy == MAIN_THREAD:
        if debug_nan:
            raise ValueError("debug_nan belongs to gpu_copy='worker_stream'")
        return _selectors(HeldHyperInferSelectorKV) if held_stop else contextlib.nullcontext()
    stack = contextlib.ExitStack()
    stack.enter_context(GC._swapped([(S1, "FullLoadSelector", WorkerStreamFullLoadSelector),
                                     (V2, "PackedStreamSelector", WorkerStreamPackedSelector)], GC._Settings(debug_nan)))
    stack.enter_context(_selectors(HeldWorkerStreamHyperInferSelectorKV if held_stop else WorkerStreamHyperInferSelectorKV,
                                   None if held_stop else WorkerStreamHyperInferSelector))
    return stack


def prepare(ctx, family, gpu_copy=WORKER_STREAM, debug_nan=False):
    """Outside the request timer: the worker stream and the context's page-locked arena (``mmimpress.gpu_copy.prepare``)."""
    GC.validate(gpu_copy)
    if gpu_copy != WORKER_STREAM:
        return None
    if family == GC.PACKED:
        GC.copier_for(ctx.device)
        return None                                      # request_ours(debug_unread_nan=True) fills the host buffer itself
    return GC.prepare(ctx, family, gpu_copy, debug_nan, ctx.cache.device)


# ================================================================= requests
def request_fullload(runner, ctx, factory, *, worker, gpu_copy=MAIN_THREAD, debug_nan=False, cold=True, max_ahead=None):
    """``serve.request_fullload`` with the asynchronous layer-ordered read-ahead."""
    GC.validate(gpu_copy)
    if gpu_copy == MAIN_THREAD:
        if debug_nan:
            raise ValueError("debug_nan belongs to gpu_copy='worker_stream'")
        out = S1.request_fullload(runner, ctx, factory, worker=worker, cold=cold, max_ahead=max_ahead)
        out["gpu_copy"] = MAIN_THREAD
        return out
    if worker is None:
        raise ValueError("gpu_copy='worker_stream' needs the read-ahead worker")
    prepare(ctx, GC.FULLLOAD, gpu_copy, debug_nan)
    seen = []
    with using(gpu_copy, debug_nan=debug_nan), _capture(S1, "FullLoadSelector", seen):
        out = S1.request_fullload(runner, ctx, factory, worker=worker, cold=cold, max_ahead=max_ahead)
    out["gpu_copy"] = WORKER_STREAM
    out["gpu_copy_stats"] = seen[0].stats()["gpu_copy"]
    return out


@contextlib.contextmanager
def _capture(module, name, seen):
    """Keep the selector a request function creates (its statistics are read after the request)."""
    cls = getattr(module, name)

    def make(*args, **kwargs):
        obj = cls(*args, **kwargs)
        seen.append(obj)
        return obj

    setattr(module, name, make)
    try:
        yield
    finally:
        setattr(module, name, cls)


def request_ours(runner, ctx, factory, *, worker=None, gpu_copy=MAIN_THREAD, hook_copy="blocking", cold=True, max_ahead=None,
                 debug_unread_nan=False, return_cache=None):
    """Ours, ``readahead="layer_stream"``.  ``gpu_copy="main_thread"``: ``serve_v2.request_ours`` with the hook's
    copy call ``hook_copy``; ``"worker_stream"``: the worker uploads each layer's range."""
    GC.validate(gpu_copy)
    if hook_copy not in HOOK_COPY:
        raise ValueError(f"hook_copy must be one of {HOOK_COPY}, got {hook_copy!r}")
    if gpu_copy == MAIN_THREAD:
        out = V2.request_ours(runner, ctx, factory, worker=worker, cold=cold, readahead="layer_stream", max_ahead=max_ahead,
                              debug_unread_nan=debug_unread_nan, return_cache=return_cache, gpu_copy=hook_copy)
        out["hook_copy"] = hook_copy
        out["gpu_copy"] = MAIN_THREAD
        return out
    if worker is None:
        raise ValueError("gpu_copy='worker_stream' needs the read-ahead worker")
    prepare(ctx, GC.PACKED, gpu_copy)
    with using(gpu_copy, debug_nan=debug_unread_nan):
        out = V2.request_ours(runner, ctx, factory, worker=worker, cold=cold, readahead="layer_stream", max_ahead=max_ahead,
                              debug_unread_nan=debug_unread_nan, return_cache=return_cache, gpu_copy="blocking")
    out["hook_copy"] = None
    return out


def request_hyperinfer(runner, ctx, factory, *, worker, gpu_copy=MAIN_THREAD, held_stop=False, **kwargs):
    """``serve_v2.request_hyperinfer`` (HyperInfer: ``kv_prefetch="async"``; IMPRESS: ``impl="impress"``,
    ``kv_prefetch="off"`` -- no K/V prefetch, so both values of ``gpu_copy`` run the same code)."""
    GC.validate(gpu_copy)
    on = kwargs.get("kv_prefetch", "async") != "off"
    debug = bool(kwargs.get("debug_unread_nan", False)) and gpu_copy == WORKER_STREAM and on
    if held_stop and (not on or kwargs.get("probe_unit", V2.QUERY_HEAD) != V2.KV_HEAD):
        raise ValueError("held_stop is for the KV-head HyperInfer arms")
    if on:
        prepare(ctx, GC.HYPERINFER, gpu_copy, debug)
    seen = []
    kwargs.setdefault("selector_out", seen)
    with using(gpu_copy, debug_nan=debug, held_stop=held_stop):
        out = V2.request_hyperinfer(runner, ctx, factory, worker=worker, **kwargs)
    sel = kwargs["selector_out"][-1]
    out["gpu_copy"] = gpu_copy
    out["gpu_copy_stats"] = sel.gpu_copy_stats() if hasattr(sel, "gpu_copy_stats") else {"mode": MAIN_THREAD}
    out["held_stop"] = bool(held_stop)
    return out


__all__ = ["MAIN_THREAD", "WORKER_STREAM", "GPU_COPY", "HOOK_COPY", "WorkerStreamFullLoadSelector", "WorkerStreamPackedSelector",
           "WorkerStreamHyperInferSelectorKV", "WorkerStreamHyperInferSelector", "using", "prepare", "request_fullload", "request_ours",
           "request_hyperinfer"]
