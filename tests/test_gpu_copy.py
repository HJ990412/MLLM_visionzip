"""``gpu_copy="worker_stream"``: the read-ahead worker copies what it read to the GPU.

Contract: docs/gpu_copy_contract.md; source table: docs/hyperinfer_port_contract.md, row m.

  mechanism   the upload runs on the worker's own CUDA stream from a page-locked buffer and records an
              event; the request thread gets the tensor after the event.  Negative control: with the wait
              switched off and the worker's stream busy, the request thread sees the NaN fill.
  conversion  float16 -> bfloat16 gives the same bits on the host (the existing path converts before its
              blocking copy) and on the GPU (the worker_stream path converts after the upload).
  FullLoad    the same reads (order, ranges, thread), bytes, read calls and cache as the existing layer
              stream; LLaVA (``serve.LayerSelector``) and Qwen3 (``qwen3.serve.FullLoadSelector``).
  Ours        the same ranges, bytes, read calls, cache and masks; LLaVA-NeXT, LLaVA-1.5, Qwen3.
  HyperInfer  the tests of ``tests/test_hyperinfer_v2.py`` are run again on the worker_stream selector
              (IMPRESS's selection, mask and cache whatever was prefetched; byte accounting); with the stop
              held until every predicted chunk is read, both rules issue the same read calls.
  IMPRESS     the selector classes IMPRESS runs are not replaced.

The host tests use the CPU fallback of the mechanism (an ordinary copy, no event); the ``Cuda`` classes run
the same comparisons on the GPU when one is present.
"""
from __future__ import annotations

import sys
import tempfile
import threading
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))

import test_hyperinfer_v2 as TH2  # noqa: E402
import test_llava15_original_order as TL  # noqa: E402
import test_qwen3_v2 as Q  # noqa: E402
from test_hyperinfer import _Run  # noqa: E402
from test_impress_fidelity import _FakeCache, _FakeDecoderLayer  # noqa: E402
from test_impress_official import _World  # noqa: E402
from test_llava15_mtvqa_impress import _stream_runner  # noqa: E402
from test_packed_store import _stores  # noqa: E402

from mmimpress import gpu_copy as GC  # noqa: E402
from mmimpress import hyperinfer_v2 as h2  # noqa: E402
from mmimpress import impress_official as io_  # noqa: E402
from mmimpress import packed_serve, serve  # noqa: E402
from mmimpress.llava15 import serve as l15  # noqa: E402
from mmimpress.packed_serve import PackedImageContext, PackedReadTrace  # noqa: E402
from mmimpress.qwen3 import serve as S1  # noqa: E402
from mmimpress.qwen3 import serve_v2 as V2  # noqa: E402
from mmimpress.qwen3 import serve_v3 as V3  # noqa: E402
from mmimpress.qwen3 import store as S  # noqa: E402
from mmimpress.qwen3 import store_v2 as S2  # noqa: E402
from mmimpress.serve import BIAS  # noqa: E402
from mmimpress.store import ChunkReader, IOCounter  # noqa: E402

CUDA = torch.cuda.is_available()
MAIN, WS = GC.MAIN_THREAD, GC.WORKER_STREAM


def _pool(test):
    pool = ThreadPoolExecutor(max_workers=1)
    pool.submit(lambda: None).result()
    test.addCleanup(pool.shutdown, True)
    return pool


def _per_kind(counter):
    return {k: (v["bytes"], v["preads"], v["units"]) for k, v in counter.per_kind.items()}


def _trace(reader, calls):
    """Record every store read of a ``ChunkReader``: (thread, layer, file, byte ranges)."""
    real = reader._read

    def _read(layer, name, ranges, *args, **kwargs):
        calls.append((threading.get_ident(), int(layer), name, tuple((int(a), int(b)) for a, b in ranges)))
        return real(layer, name, ranges, *args, **kwargs)

    reader._read = _read


# ================================================================ mechanism
class OptionTests(unittest.TestCase):
    def test_values(self):
        self.assertEqual(GC.GPU_COPY, ("main_thread", "worker_stream"))
        self.assertEqual(V3.GPU_COPY, GC.GPU_COPY)
        for bad in ("worker", "non_blocking", None):
            with self.assertRaises(ValueError):
                GC.validate(bad)
            with self.assertRaises(ValueError):
                GC.using(bad)
            with self.assertRaises(ValueError):
                V3.using(bad)
        with self.assertRaises(ValueError):
            GC.using(MAIN, debug_nan=True)
        with self.assertRaises(ValueError):
            V3.using(MAIN, debug_nan=True)
        with self.assertRaises(ValueError):
            V3.request_ours(None, None, None, hook_copy="async")
        with self.assertRaises(ValueError):
            V3.request_fullload(None, None, None, worker=None, gpu_copy=WS)

    def test_main_thread_touches_nothing_and_worker_stream_is_undone(self):
        names = [(serve, "LayerSelector"), (packed_serve, "PackedStreamSelector"), (l15, "Llava15StreamSelector"),
                 (h2, "HyperInferSelector"), (S1, "FullLoadSelector"), (V2, "PackedStreamSelector"), (S1, "Qwen3HyperInferSelector")]
        before = [getattr(m, n) for m, n in names]
        selectors = dict(V2.SELECTORS)
        with GC.using(MAIN), V3.using(MAIN):
            self.assertEqual([getattr(m, n) for m, n in names], before)
            self.assertEqual(V2.SELECTORS, selectors)
        with GC.using(WS):
            self.assertIs(serve.LayerSelector, GC.WorkerStreamLayerSelector)
            self.assertIs(packed_serve.PackedStreamSelector, GC.WorkerStreamPackedSelector)
            self.assertIs(l15.Llava15StreamSelector, GC.WorkerStreamLlava15Selector)
            self.assertIs(h2.HyperInferSelector, GC.WorkerStreamHyperInferSelector)
            self.assertIs(io_.OfficialImpressSelector, GC.WorkerStreamHyperInferSelector.__mro__[3])     # IMPRESS: not replaced
            with self.assertRaises(RuntimeError):
                with GC.using(WS):
                    pass
        self.assertEqual([getattr(m, n) for m, n in names], before)
        with self.assertRaises(KeyError):
            with V3.using(WS):
                self.assertIs(S1.FullLoadSelector, V3.WorkerStreamFullLoadSelector)
                self.assertIs(V2.PackedStreamSelector, V3.WorkerStreamPackedSelector)
                self.assertIs(V2.SELECTORS[V2.KV_HEAD][1], V3.WorkerStreamHyperInferSelectorKV)
                self.assertIs(V2.SELECTORS[V2.KV_HEAD][0], selectors[V2.KV_HEAD][0])               # IMPRESS: not replaced
                self.assertIs(V2.SELECTORS[V2.QUERY_HEAD][0], selectors[V2.QUERY_HEAD][0])
                raise KeyError("a request failed")
        self.assertEqual([getattr(m, n) for m, n in names], before)
        self.assertEqual(V2.SELECTORS, selectors)
        with V3.using(MAIN, held_stop=True):
            self.assertIs(V2.SELECTORS[V2.KV_HEAD][1], V3.HeldHyperInferSelectorKV)
        with V3.using(WS, held_stop=True):
            self.assertIs(V2.SELECTORS[V2.KV_HEAD][1], V3.HeldWorkerStreamHyperInferSelectorKV)
        with GC.held_stop(MAIN):
            self.assertIs(h2.HyperInferSelector, GC.HeldHyperInferSelector)
        with GC.held_stop(WS):
            self.assertIs(h2.HyperInferSelector, GC.HeldWorkerStreamHyperInferSelector)
        self.assertEqual([getattr(m, n) for m, n in names], before)
        self.assertEqual(V2.SELECTORS, selectors)

    def test_a_worker_stream_selector_needs_the_context(self):
        with self.assertRaises(RuntimeError):
            GC._settings()

    def test_arena_slots(self):
        arena = GC.PinnedArena(16)
        self.assertEqual(arena.buf.is_pinned(), CUDA)
        slot = arena.put(4, bytes(range(8)))
        self.assertEqual(slot.tolist(), list(range(8)))
        self.assertEqual(arena.buf[4:12].tolist(), list(range(8)))
        with self.assertRaises(ValueError):
            arena.put(12, bytes(8))
        arena.fill(GC.NAN_BYTE)
        self.assertTrue(bool(torch.isnan(arena.buf.view(torch.float16)).all()))
        self.assertTrue(bool(torch.isnan(arena.buf.view(torch.bfloat16)).all()))

    def test_host_fallback_counts(self):
        copier = GC.WorkerCopy("cpu")
        host = torch.arange(32, dtype=torch.uint8)
        staged = copier.upload(host)
        self.assertIsNone(staged.event)
        got = copier.wait(staged)
        self.assertTrue(torch.equal(got, host))
        self.assertIsNot(got, host)
        copier.retire(staged)
        copier.retire(staged)                                # idempotent
        copier.drain()
        s = copier.summary()
        self.assertEqual((s["uploads"], s["upload_bytes"], s["event_waits"], s["events_done_on_arrival"], s["retired"]), (1, 32, 1, 1, 1))


class HostCopyConvertTests(unittest.TestCase):
    """Reference arms: the request thread's blocking copy with the dtype conversion on the cache's device."""
    DEVICE = "cpu"

    def _cache(self):
        meta = {"v_token_start": 3, "num_heads": 4, "prefix_len": 3 + 10, "head_dim": 8, "num_layers": 2}
        cache = serve.PrefixCache(meta, None, torch.device(self.DEVICE))
        cache.k = [torch.zeros(cache.shape, dtype=torch.bfloat16, device=self.DEVICE) for _ in range(2)]
        cache.v = [torch.zeros(cache.shape, dtype=torch.bfloat16, device=self.DEVICE) for _ in range(2)]
        return cache

    def _fill(self, cache):
        g = torch.Generator().manual_seed(7)
        block = torch.randn(10, 4, 8, generator=g).to(torch.float16)
        rows = torch.tensor([7, 1, 4])
        cache.write_full(0, "k", block)
        cache.write(1, "v", rows, block[:3])
        return [t.cpu().view(torch.int16).clone() for t in (cache.k[0], cache.v[1])]

    def test_same_bits_and_the_class_is_restored(self):
        before = (serve.PrefixCache.write, serve.PrefixCache.write_full)
        want = self._fill(self._cache())
        with GC.host_copy_converts_on_gpu() as seen:
            self.assertIsNot(serve.PrefixCache.write, before[0])
            got = self._fill(self._cache())
        self.assertEqual(seen["writes"], 2)
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(want, got)))
        self.assertTrue(any(bool(a.any()) for a in want))
        self.assertEqual((serve.PrefixCache.write, serve.PrefixCache.write_full), before)
        with self.assertRaises(RuntimeError):
            with GC.host_copy_converts_on_gpu():
                raise RuntimeError("x")
        self.assertEqual((serve.PrefixCache.write, serve.PrefixCache.write_full), before)


@unittest.skipUnless(CUDA, "needs a GPU")
class HostCopyConvertCudaTests(HostCopyConvertTests):
    DEVICE = "cuda"


@unittest.skipUnless(CUDA, "needs a GPU")
class MechanismCudaTests(unittest.TestCase):
    def setUp(self):
        self.dev = torch.device("cuda")
        self.pool = _pool(self)

    def _host(self, n, seed=0):
        host = torch.empty(n, dtype=torch.uint8, pin_memory=True)
        host.copy_(torch.randint(0, 255, (n,), dtype=torch.uint8, generator=torch.Generator().manual_seed(seed)))   # no 0xFF byte
        return host

    def test_upload_runs_on_the_workers_stream_and_the_wait_returns_the_bytes(self):
        seen = {}

        class Probe(GC.WorkerCopy):
            def _before_copy(self_):
                seen["stream"] = torch.cuda.current_stream(self.dev)
                seen["thread"] = threading.get_ident()

        copier = Probe(self.dev)
        self.assertNotEqual(copier.stream, torch.cuda.default_stream(self.dev))
        host = self._host(1 << 20)
        staged = self.pool.submit(copier.upload, host).result()
        self.assertEqual(seen["stream"], copier.stream)
        self.assertNotEqual(seen["thread"], threading.get_ident())
        self.assertEqual(torch.cuda.current_stream(self.dev), torch.cuda.default_stream(self.dev))       # the request thread's is untouched
        self.assertIsNotNone(staged.event)
        got = copier.wait(staged)
        self.assertTrue(staged.event.query())
        self.assertEqual((got.device.type, got.dtype, tuple(got.shape)), ("cuda", torch.uint8, (1 << 20,)))
        self.assertTrue(torch.equal(got.cpu(), host))
        copier.retire(staged)
        self.assertIsNone(staged.gpu)
        copier.drain()
        with self.assertRaises(ValueError):                  # pageable memory would make the copy synchronous
            copier.upload(torch.zeros(8, dtype=torch.uint8))

    def test_without_the_wait_the_request_thread_would_read_the_nan_fill(self):
        """Negative control of the NaN check: the worker's stream is busy, so the copy has not run."""
        ballast = torch.randn(4096, 4096, device=self.dev)

        class Slow(GC.WorkerCopy):
            def _before_copy(self_):
                a = ballast
                for _ in range(60):
                    a = (a @ ballast) * 1e-3

        copier = Slow(self.dev)
        copier.begin_request(poison=True)
        host = self._host(1 << 20, seed=1)
        staged = self.pool.submit(copier.upload, host).result()
        copier.wait_events = False
        early = copier.wait(staged).clone().cpu()             # what a request thread that did not wait would have used
        copier.wait_events = True
        done = copier.wait(staged).clone().cpu()
        self.assertTrue(bool((early == GC.NAN_BYTE).all()))
        self.assertTrue(torch.equal(done, host))
        self.assertEqual(copier.summary()["events_done_on_arrival"], 0)
        copier.retire(staged)
        copier.drain()

    def test_many_uploads_with_release_keep_their_bytes(self):
        copier = GC.WorkerCopy(self.dev)
        hosts = [self._host(4096 * (1 + i % 7), seed=i) for i in range(64)]
        outs = []
        for rep in range(4):
            staged = [self.pool.submit(copier.upload, h) for h in hosts]
            for h, f in zip(hosts, staged):
                st = f.result()
                view = copier.wait(st).view(torch.int16)
                outs.append((h, view + 1))                   # the request thread's use, queued on its own stream
                copier.retire(st)                            # ... and the block is released right behind it
        copier.drain()
        for h, got in outs:
            self.assertTrue(torch.equal(got.cpu(), h.view(torch.int16) + 1))
        s = copier.summary()
        self.assertEqual((s["uploads"], s["retired"], s["event_waits"]), (256, 256, 256))

    def test_float16_to_bfloat16_is_the_same_on_the_host_and_on_the_gpu(self):
        x = torch.from_numpy(np.arange(65536, dtype=np.uint16).view(np.float16).copy())
        host = x.to(torch.bfloat16)                          # the existing path: converted, then copied
        blocking = x.to(self.dev, torch.bfloat16).cpu()      # the very call of PrefixCache.write
        gpu = x.to(self.dev).to(torch.bfloat16).cpu()        # worker_stream: uploaded as stored, converted on the GPU
        ok = ~torch.isnan(x)
        for other in (blocking, gpu):
            self.assertTrue(torch.equal(host.view(torch.int16)[ok], other.view(torch.int16)[ok]))
            self.assertTrue(torch.equal(torch.isnan(host), torch.isnan(other)))
        self.assertEqual(int(ok.sum()), 65536 - 2 * 1023)


# ============================================================ LLaVA: FullLoad
def _drive(world, selector):
    with selector:
        for li, layer in enumerate(world.layers):
            layer(hidden_states=world.hidden[li], position_embeddings=(None, None))
        for li, layer in enumerate(world.layers):          # decoding steps load nothing
            layer(hidden_states=world.hidden[li][:, :1], position_embeddings=(None, None))


class _DeviceCache(_FakeCache):
    """``_FakeCache`` on a device, with the two write calls of ``serve.PrefixCache``."""

    def __init__(self, meta, sys_k, device, dtype=torch.float32):
        super().__init__(meta, sys_k)
        self.meta, self.device, self.dtype = meta, torch.device(device), dtype
        self.k = [t.to(self.device, dtype) for t in self.k]
        self.v = [t.to(self.device, dtype) for t in self.v]

    def write(self, layer, kind, rows, vals):
        buf = (self.k if kind == "k" else self.v)[layer]
        buf[0, :, rows.to(self.device) + self.v_start, :] = vals.to(self.device, self.dtype).permute(1, 0, 2)

    def write_full(self, layer, kind, block):
        buf = (self.k if kind == "k" else self.v)[layer]
        buf[0, :, self.v_start:, :] = block.to(self.device, self.dtype).permute(1, 0, 2)


class _DeviceWorld(_World):
    """``test_impress_official._World`` whose request runs on ``device`` (cache dtype as given)."""

    def __init__(self, td, device, dtype=torch.float32, **kw):
        super().__init__(td, **kw)
        self.device, self.dtype = torch.device(device), dtype
        self.hidden = [h.to(self.device) for h in self.hidden]
        self.runner = SimpleNamespace(layers=self.layers, model=SimpleNamespace(device=self.device))

    def context(self):
        return SimpleNamespace(meta=self.meta, reader=ChunkReader(self.root, self.meta, drop_cache=False),
                               cache=_DeviceCache(self.meta, self.sys_k, self.device, self.dtype))


class FullLoadTests(unittest.TestCase):
    DEVICE, DTYPE = "cpu", torch.float32

    def tearDown(self):
        BIAS.clear()

    def _run(self, w, gpu_copy, debug_nan=False):
        ctx = w.context()
        calls = []
        _trace(ctx.reader, calls)
        counter = IOCounter()
        GC.prepare(ctx, GC.FULLLOAD, gpu_copy, debug_nan, w.device)
        with GC.using(gpu_copy, debug_nan=debug_nan):
            sel = serve.LayerSelector(w.runner, ctx, torch.empty(0, dtype=torch.long), mode="fullload", counter=counter,
                                      prefetch="layer_stream", prefetch_executor=_pool(self))
            _drive(w, sel)
        ctx.reader.close()
        return SimpleNamespace(ctx=ctx, counter=counter, sel=sel, calls=calls)

    def test_same_reads_bytes_and_cache(self):
        with tempfile.TemporaryDirectory() as td:
            w = _DeviceWorld(td, self.DEVICE, self.DTYPE)
            a, b, c = self._run(w, MAIN), self._run(w, WS), self._run(w, WS, debug_nan=True)
            L, main = w.L, threading.get_ident()
            self.assertIsInstance(b.sel, GC.WorkerStreamLayerSelector)
            self.assertNotIsInstance(a.sel, GC.WorkerStreamLayerSelector)
            for r in (b, c):
                self.assertEqual([x[1:] for x in r.calls], [x[1:] for x in a.calls])           # order, files, byte ranges
                self.assertEqual([x[1:3] for x in r.calls], [(li, kind) for li in range(L) for kind in ("k", "v")])
                self.assertTrue(all(x[0] != main for x in r.calls))                              # the worker reads
                self.assertEqual(_per_kind(r.counter), _per_kind(a.counter))
                self.assertEqual(r.sel.log, a.sel.log)
                for li in range(L):
                    self.assertTrue(torch.equal(r.ctx.cache.k[li], a.ctx.cache.k[li]), li)
                    self.assertTrue(torch.equal(r.ctx.cache.v[li], a.ctx.cache.v[li]), li)
                g = r.sel.stats()["gpu_copy"]
                self.assertEqual((g["mode"], g["uploads"], g["retired"], g["event_waits"]), (WS, 2 * L, 2 * L, 2 * L))
                self.assertEqual(g["upload_bytes"], a.counter.bytes)
                st, sa = r.sel.stats(), a.sel.stats()
                for key in sa:
                    if key != "hook_ms":
                        self.assertEqual(st[key], sa[key], key)
            self.assertTrue(all(x[0] != main for x in a.calls))
            self.assertNotIn("gpu_copy", a.sel.stats())
            self.assertEqual(c.sel.stats()["gpu_copy"]["non_finite_cache_rows_after_request"], [])
            self.assertTrue(c.sel.stats()["gpu_copy"]["debug_nan"])
            self.assertEqual(BIAS, {})

    def test_other_modes_of_the_selector_are_the_parents(self):
        with tempfile.TemporaryDirectory() as td:
            w = _DeviceWorld(td, self.DEVICE, self.DTYPE)
            ctx = w.context()
            with GC.using(WS):
                sel = serve.LayerSelector(w.runner, ctx, torch.empty(0, dtype=torch.long), mode="fullload", counter=IOCounter())
            self.assertIsNone(sel._copier)
            self.assertEqual(sel.gpu_copy_stats(), {"mode": MAIN})
            _drive(w, sel)                                    # the synchronous FullLoad
            ref = self._run(w, MAIN)
            for li in range(w.L):
                self.assertTrue(torch.equal(ctx.cache.k[li], ref.ctx.cache.k[li]))
            ctx.reader.close()


@unittest.skipUnless(CUDA, "needs a GPU")
class FullLoadCudaTests(FullLoadTests):
    DEVICE, DTYPE = "cuda", torch.bfloat16


# ========================================================= LLaVA: HyperInfer
class _WSHeld(GC.HyperWorkerStream, TH2._Held):
    pass


class _WSHeldAfter(GC.HyperWorkerStream, TH2._Held):
    """The stop arrives while the worker's ``n``-th chunk read (and upload) of every job is in flight."""

    n = 3

    def _submit(self, li):
        nxt = li + 1
        if nxt >= self._base_ctx.meta["num_layers"]:
            return
        job = h2.PrefetchJob(nxt, self.keep_masks[li])
        seen = []

        def chunk(reader, layer, kind, cid, counter):
            staged = self._read_chunk(reader, layer, kind, cid, counter)
            seen.append(cid)
            if len(seen) == self.n:
                job.request_stop()
            return staged

        job.future = self._executor.submit(h2.run_prefetch_job, job, self._base_ctx.reader, self._maps[nxt - 1],
                                           self._base_ctx.meta["chunk_size"], io_.read_probe_block, chunk)
        self._job = job
        self._submit_at = __import__("time").perf_counter()
        self.layers.setdefault(li, {})["submitted_at"] = self._submit_at


class HyperInferTests(TH2.SelectorTests):
    """Every test of ``test_hyperinfer_v2.SelectorTests`` with the worker_stream selector in the HyperInfer runs."""

    CLS = {h2.HyperInferSelector: GC.WorkerStreamHyperInferSelector, TH2._Held: _WSHeld, TH2._HeldAfter: _WSHeldAfter}
    DEBUG = False

    def _hyper(self, w, cls=h2.HyperInferSelector, mode="async"):
        cls = self.CLS[cls]
        with GC.using(WS, debug_nan=self.DEBUG):
            return _Run(w, lambda runner, ctx, counter: cls(runner, ctx, kv_prefetch=mode, counter=counter, prefetch_executor=self.pool))

    def test_the_worker_uploads_what_it_prefetched_and_nothing_else(self):
        with tempfile.TemporaryDirectory() as td:
            w = _World(td)
            for cls in (h2.HyperInferSelector, TH2._Held, TH2._HeldAfter):
                b = self._hyper(w, cls)
                s, g = b.selector.hyperinfer_stats(), b.selector.gpu_copy_stats()
                with self.subTest(cls=cls.__name__):
                    self.assertIsInstance(b.selector, GC.HyperWorkerStream)
                    self.assertEqual(g["mode"], WS)
                    self.assertEqual(g["uploads"], len(s["k_read_ms"]) + len(s["v_read_ms"]))
                    self.assertEqual(g["upload_bytes"], s["prefetched_bytes"])
                    self.assertEqual(g["retired"], g["uploads"])
                    self.assertEqual(b.selector._hits, {})
                    self.assertEqual(s["copy_ms"], 0.0)       # no host-side copy of a prefetched chunk
                    if cls is not h2.HyperInferSelector:
                        self.assertGreater(g["uploads"], 0)
            off = self._hyper(w, mode="off")
            self.assertEqual(off.selector.gpu_copy_stats(), {"mode": MAIN})

    def test_held_stop_issues_the_same_read_calls_under_both_rules(self):
        with tempfile.TemporaryDirectory() as td:
            w = _World(td)
            runs = {}
            for rule in GC.GPU_COPY:
                calls = []

                def make(runner, ctx, counter, calls=calls):
                    _trace(ctx.reader, calls)
                    return h2.HyperInferSelector(runner, ctx, kv_prefetch="async", counter=counter, prefetch_executor=self.pool)

                with GC.held_stop(rule):
                    run = _Run(w, make)
                runs[rule] = (run, calls)
            (a, ca), (b, cb) = runs[MAIN], runs[WS]
            self.assertIsInstance(a.selector, GC.HeldHyperInferSelector)
            self.assertIsInstance(b.selector, GC.HeldWorkerStreamHyperInferSelector)
            self._same_outcome(a, b)
            self.assertEqual([x[1:] for x in ca], [x[1:] for x in cb])                 # order, files, byte ranges
            main = threading.get_ident()
            self.assertEqual([x[0] == main for x in ca], [x[0] == main for x in cb])   # and who issued each of them
            self.assertEqual(_per_kind(a.counter), _per_kind(b.counter))
            for li in range(w.L):
                self.assertTrue(torch.equal(a.ctx.cache.k[li], b.ctx.cache.k[li]))
                self.assertTrue(torch.equal(a.ctx.cache.v[li], b.ctx.cache.v[li]))
            sa, sb = a.selector.hyperinfer_stats(), b.selector.hyperinfer_stats()
            for key in ("prefetched_bytes", "wasted_bytes", "sync_bytes", "predicted_chunks", "jobs_exhausted", "hit_tokens"):
                self.assertEqual(sa[key], sb[key], key)
            self.assertEqual(sa["jobs_exhausted"], w.L - 1)
            self.assertGreater(sb["sync_bytes"], 0)             # the request thread still reads what was not predicted

    def test_a_request_that_stops_early_leaves_nothing_on_the_workers_stream(self):
        with tempfile.TemporaryDirectory() as td:
            w = _World(td)
            ctx = w.context()
            with GC.using(WS):
                sel = h2.HyperInferSelector(w.runner, ctx, kv_prefetch="async", prefetch_executor=self.pool)
            with mock.patch("mmimpress.impress_official.ml.apply_rotary_pos_emb", side_effect=lambda query, key, cos, sin: (query, key)):
                with sel:
                    w.layers[0](hidden_states=w.hidden[0], position_embeddings=(None, None))
                    job = sel._job
            self.assertTrue(job.future.done() and job.stop)
            self.assertTrue(all(st.gpu is None for kind in h2.KINDS for st in job.done[kind].values()))
            self.assertEqual(sel.gpu_copy_stats()["retired"], sel.gpu_copy_stats()["uploads"])
            BIAS.clear()
            ctx.reader.close()


class HyperInferNanTests(HyperInferTests):
    """The same, with every upload NaN-filled before its copy."""

    DEBUG = True


@unittest.skipUnless(CUDA, "needs a GPU")
class HyperInferCudaTests(unittest.TestCase):
    def setUp(self):
        self.pool = _pool(self)

    def tearDown(self):
        BIAS.clear()

    def _run(self, w, cls, rule, debug=False):
        with GC.using(rule, debug_nan=debug):
            return _Run(w, lambda runner, ctx, counter: cls(runner, ctx, kv_prefetch="async", counter=counter, prefetch_executor=self.pool))

    def test_main_thread_and_worker_stream_fill_the_same_cache(self):
        with tempfile.TemporaryDirectory() as td:
            w = _DeviceWorld(td, "cuda", torch.bfloat16)
            impress = _Run(w, lambda runner, ctx, counter: io_.OfficialImpressSelector(
                runner, ctx, counter=counter, prefetch="next_layer", prefetch_executor=self.pool))
            for name, a_cls, b_cls in (("natural", h2.HyperInferSelector, GC.WorkerStreamHyperInferSelector),
                                       ("held", TH2._Held, _WSHeld), ("held after 3", TH2._HeldAfter, _WSHeldAfter)):
                a = self._run(w, a_cls, MAIN)
                for debug in (False, True):
                    b = self._run(w, b_cls, WS, debug)
                    with self.subTest(stop=name, debug_nan=debug):
                        self.assertEqual([r["mode"] for r in a.selector.log], [r["mode"] for r in b.selector.log])
                        self.assertEqual({r["mode"] for r in b.selector.log}, {"consensus", "fallback"})
                        for li in range(w.L):
                            self.assertTrue(torch.equal(a.selector.keep_masks[li], b.selector.keep_masks[li]))
                            for x in (a, impress):
                                self.assertTrue(torch.equal(x.ctx.cache.k[li].view(torch.int16), b.ctx.cache.k[li].view(torch.int16)), li)
                                self.assertTrue(torch.equal(x.ctx.cache.v[li].view(torch.int16), b.ctx.cache.v[li].view(torch.int16)), li)
                        g = b.selector.gpu_copy_stats()
                        self.assertEqual(g["retired"], g["uploads"])
                        if name != "natural":
                            self.assertGreater(g["uploads"], 0)
                            self.assertEqual(_per_kind(a.counter), _per_kind(b.counter))


# =============================================================== LLaVA: Ours
class PackedTests(unittest.TestCase):
    DEVICE, PIN = "cpu", False

    def tearDown(self):
        BIAS.clear()

    def _runner(self, n):
        return SimpleNamespace(layers=[_FakeDecoderLayer() for _ in range(n)], model=SimpleNamespace(device=torch.device(self.DEVICE)))

    def _stream(self, runner, ctx, trace_dir, make, gpu_copy, debug_nan=False):
        GC.prepare(ctx, GC.PACKED, gpu_copy, debug_nan, torch.device(self.DEVICE))
        if gpu_copy == MAIN:
            ctx.reader.buf.zero_()
        counter = IOCounter()
        with GC.using(gpu_copy, debug_nan=debug_nan), PackedReadTrace(trace_dir) as trace:
            sel = make(runner, ctx, counter)
            sel.begin()
            cache = ctx.cache.new_request()
            with sel:
                for layer in runner.layers:
                    layer(hidden_states=torch.zeros(1, 3, 4))
                for layer in runner.layers:                  # a decode step loads nothing
                    layer(hidden_states=torch.zeros(1, 1, 4))
        bias = {li: BIAS[li].clone() for li in sorted(BIAS)}
        BIAS.clear()
        del cache
        calls = [(c["syscall"], c["offset"], c["requested"], c["returned"]) for c in trace.summary()["calls"]]
        return SimpleNamespace(sel=sel, counter=counter, bias=bias, calls=calls, k=[t.clone() for t in ctx.cache.k],
                               v=[t.clone() for t in ctx.cache.v], buf=ctx.reader.buf.clone())

    def _compare(self, a, runs, n_ranges):
        for r in runs:
            self.assertEqual(r.calls, a.calls)                                   # the same preadv calls in the same order
            self.assertEqual((r.counter.bytes, r.counter.preads), (a.counter.bytes, a.counter.preads))
            self.assertEqual(sorted(r.bias), sorted(a.bias))
            for li in a.bias:
                self.assertTrue(torch.equal(r.bias[li], a.bias[li]))
            for li in range(len(a.k)):
                self.assertTrue(torch.equal(r.k[li], a.k[li]), li)
                self.assertTrue(torch.equal(r.v[li], a.v[li]), li)
            self.assertTrue(torch.equal(r.buf, a.buf))
            st, sa = r.sel.stats(), a.sel.stats()
            g = st["gpu_copy"]
            self.assertEqual((g["mode"], g["uploads"], g["retired"], g["event_waits"]), (WS, n_ranges, n_ranges, n_ranges))
            self.assertEqual(g["upload_bytes"], a.counter.bytes)
            self.assertNotIn("gpu_copy", sa)
            for key in ("k_per_layer", "keep_count_per_layer", "selected_original_ids", "store_format", "k_total", "read_calls",
                        "readahead_policy", "planned_packed_read"):
                self.assertEqual(st[key], sa[key], key)
        self.assertEqual(runs[-1].sel.stats()["gpu_copy"]["non_finite_cache_rows_after_request"], [])

    def test_llava_next_packed_store(self):
        runner = self._runner(2)
        make = lambda runner, ctx, counter: packed_serve.PackedStreamSelector(runner, ctx, 0.25, counter, executor=_pool(self))   # noqa: E731
        for alloc in ("U", "T"):
            for n in (1, 64, 129, 349):
                with self.subTest(alloc=alloc, n=n), tempfile.TemporaryDirectory() as td:
                    root = Path(td)
                    _stores(root, n, alloc)
                    ctxs = [PackedImageContext(root / "p", self.DEVICE, pin=self.PIN) for _ in range(3)]
                    a = self._stream(runner, ctxs[0], root / "p", make, MAIN)
                    b = self._stream(runner, ctxs[1], root / "p", make, WS)
                    c = self._stream(runner, ctxs[2], root / "p", make, WS, debug_nan=True)
                    self.assertIsInstance(b.sel, GC.WorkerStreamPackedSelector)
                    self.assertNotIsInstance(a.sel, GC.WorkerStreamPackedSelector)
                    self._compare(a, [b, c], sum(1 for _, _, ln in ctxs[0].reader.stream_plan() if ln))
                    for ctx in ctxs:
                        ctx.close()


@unittest.skipUnless(CUDA, "needs a GPU")
class PackedCudaTests(PackedTests):
    DEVICE, PIN = "cuda", True


class Llava15PackedTests(TL._Stores):
    DEVICE, PIN = "cpu", False
    _stream, _compare = PackedTests._stream, PackedTests._compare

    def _open(self, name):
        ctx = l15.Llava15PackedContext(self.tmp / name, self.DEVICE, pin=self.PIN, expected_budget=self.doc)
        ctx.validate_packed_layout()
        self.addCleanup(ctx.close)
        return ctx

    def test_llava15_packed_store(self):
        runner = _stream_runner()
        runner.model.device = torch.device(self.DEVICE)
        make = lambda runner, ctx, counter: l15.Llava15StreamSelector(runner, ctx, counter, executor=_pool(self))    # noqa: E731
        for name in ("org", "imp"):
            with self.subTest(store=name):
                a = self._stream(runner, self._open(name), self.tmp / name, make, MAIN)
                b = self._stream(runner, self._open(name), self.tmp / name, make, WS)
                c = self._stream(runner, self._open(name), self.tmp / name, make, WS, debug_nan=True)
                self.assertIsInstance(b.sel, GC.WorkerStreamLlava15Selector)
                self._compare(a, [b, c], 32)
                self.assertEqual(len(a.calls), 32)


@unittest.skipUnless(CUDA, "needs a GPU")
class Llava15PackedCudaTests(Llava15PackedTests):
    DEVICE, PIN = "cuda", True


# ==================================================================== Qwen3
def _forward_on(self, cache, rows):
    """``test_qwen3_v2.World.forward`` on the device the model was moved to."""
    n, dev = self.n2, self.dev
    pos = Q.positions(n).to(dev)
    s2 = self.s2.to(dev)
    with torch.inference_mode():
        out = self.model(inputs_embeds=s2, position_ids=pos[:, :, Q.P:], attention_mask=torch.ones(1, rows + n, dtype=torch.long, device=dev),
                         cache_position=torch.arange(rows, rows + n, device=dev), past_key_values=cache, use_cache=True, return_dict=True)
        self.model(inputs_embeds=s2[:, :1], position_ids=torch.full((3, 1, 1), int(pos.max()) + 1, device=dev),
                   attention_mask=torch.ones(1, rows + n + 1, dtype=torch.long, device=dev),
                   cache_position=torch.arange(rows + n, rows + n + 1, device=dev), past_key_values=cache, use_cache=True, return_dict=True)
    return out.last_hidden_state.cpu().clone()


class Qwen3Tests(unittest.TestCase):
    DEVICE = "cpu"

    @classmethod
    def setUpClass(cls):
        cls._td = tempfile.TemporaryDirectory()
        cls.w = Q.World(cls._td.name, 16, 4)
        cls.dev = cls.w.dev = torch.device(cls.DEVICE)
        cls.w.model.to(cls.dev)
        cls.w.forward = types.MethodType(_forward_on, cls.w)

    @classmethod
    def tearDownClass(cls):
        cls._td.cleanup()

    def setUp(self):
        self.pool = _pool(self)

    def tearDown(self):
        S1.BIAS.clear()

    # ------------------------------------------------------------ FullLoad
    def _fullload(self, gpu_copy, debug_nan=False):
        w = self.w
        ctx = S.KVContext(w.dirs[S2.KV_HEAD], self.dev, w.cfg)
        calls = []
        _trace(ctx.reader, calls)
        counter = IOCounter()
        V3.prepare(ctx, GC.FULLLOAD, gpu_copy, debug_nan)
        with V3.using(gpu_copy, debug_nan=debug_nan):
            sel = S1.FullLoadSelector(w.runner, ctx, counter, self.pool, None)
            cache = ctx.cache.new_request()
            with sel:
                out = w.forward(cache, Q.P)
        r = SimpleNamespace(sel=sel, counter=counter, out=out, calls=calls, k=[t.clone() for t in ctx.cache.k], v=[t.clone() for t in ctx.cache.v])
        ctx.close()
        return r

    def test_fullload(self):
        a, b, c = self._fullload(MAIN), self._fullload(WS), self._fullload(WS, debug_nan=True)
        self.assertIsInstance(b.sel, V3.WorkerStreamFullLoadSelector)
        self.assertNotIsInstance(a.sel, V3.WorkerStreamFullLoadSelector)
        main = threading.get_ident()
        for r in (b, c):
            self.assertEqual([x[1:] for x in r.calls], [x[1:] for x in a.calls])
            self.assertTrue(all(x[0] != main for x in r.calls))
            self.assertEqual(_per_kind(r.counter), _per_kind(a.counter))
            self.assertTrue(torch.equal(Q.bits(r.out), Q.bits(a.out)))
            for li in range(Q.LAYERS):
                self.assertTrue(torch.equal(Q.bits(r.k[li]), Q.bits(a.k[li])))
                self.assertTrue(torch.equal(Q.bits(r.v[li]), Q.bits(a.v[li])))
            g = r.sel.stats()["gpu_copy"]
            self.assertEqual((g["uploads"], g["retired"], g["upload_bytes"]), (2 * Q.LAYERS, 2 * Q.LAYERS, a.counter.bytes))
        self.assertEqual(c.sel.stats()["gpu_copy"]["non_finite_cache_rows_after_request"], [])
        self.assertNotIn("gpu_copy", a.sel.stats())
        with V3.using(WS):
            with self.assertRaises(ValueError):                # no worker: nothing to move
                S1.FullLoadSelector(self.w.runner, SimpleNamespace(cache=SimpleNamespace(device=self.dev)), IOCounter(), None, None)

    # ---------------------------------------------------------------- Ours
    def _ours(self, gpu_copy, hook_copy="blocking", poison=False):
        w = self.w
        ctx = S.PackedContext(w.td / "packed", self.dev, w.cfg)
        if poison:
            ctx.buffer.fill_(V2.NAN_BYTE)
        counter = IOCounter()
        V3.prepare(ctx, GC.PACKED, gpu_copy)
        with V3.using(gpu_copy, debug_nan=poison and gpu_copy == WS):
            sel = V2.PackedStreamSelector(w.runner, ctx, counter, self.pool, None, poison=poison, gpu_copy=hook_copy)
            sel.begin()
            cache, rows = sel.new_cache()
            guard = V2.LayerOrderGuard(sel) if poison else None
            if guard is not None:
                guard.__enter__()
            try:
                with sel:
                    out = w.forward(cache, rows)
            finally:
                if guard is not None:
                    guard.__exit__(None, None, None)
        prefix = [(k[:, :, :rows].clone(), v[:, :, :rows].clone()) for k, v in zip(sel.k, sel.v)]
        r = SimpleNamespace(sel=sel, out=out, prefix=prefix, io=counter.summary(), stats=sel.stats(), guard=guard.summary() if guard else None)
        ctx.close()
        return r

    def test_ours(self):
        a = self._ours(MAIN)
        refs = [("hook non_blocking (README 60)", self._ours(MAIN, hook_copy="non_blocking"))]
        ws = [("worker_stream", self._ours(WS)), ("worker_stream, NaN", self._ours(WS, poison=True))]
        self.assertEqual(a.stats["gpu_copy"], "blocking")
        for name, r in refs + ws:
            with self.subTest(arm=name):
                self.assertTrue(torch.equal(Q.bits(r.out), Q.bits(a.out)))
                for (k, v), (rk, rv) in zip(r.prefix, a.prefix):
                    self.assertTrue(torch.equal(Q.bits(k), Q.bits(rk)))
                    self.assertTrue(torch.equal(Q.bits(v), Q.bits(rv)))
                self.assertEqual((r.io["bytes"], r.io["preads"]), (a.io["bytes"], a.io["preads"]))
                self.assertEqual(r.io["preads"], Q.LAYERS)
        for name, r in ws:
            self.assertIsInstance(r.sel, V3.WorkerStreamPackedSelector)
            g = r.stats["gpu_copy_stats"]
            self.assertEqual((r.stats["gpu_copy"], g["uploads"], g["retired"], g["upload_bytes"]), (WS, Q.LAYERS, Q.LAYERS, a.io["bytes"]))
        g = ws[1][1].guard
        self.assertEqual((g["layers_checked"], g["layers_used_before_read"], g["non_finite_layers"]), (Q.LAYERS, [], []))
        self.assertEqual(g["layers_whose_later_layers_still_held_nan"], Q.LAYERS - 1)      # nothing of a layer is in the cache before its hook
        self.assertTrue(ws[1][1].stats["gpu_copy_stats"]["debug_nan"])

    # ---------------------------------------------------------- HyperInfer
    def _hyper(self, gpu_copy, held=False, guard=False, impl="hyperinfer", thr=io_.SIM_THRESHOLD):
        w = self.w
        ctx = S.KVContext(w.dirs[S2.KV_HEAD], self.dev, w.cfg)
        calls = []
        _trace(ctx.reader, calls)
        counter = IOCounter()
        on = impl == "hyperinfer"
        debug = guard and gpu_copy == WS and on
        if on:
            V3.prepare(ctx, GC.HYPERINFER, gpu_copy, debug)
        with V3.using(gpu_copy, debug_nan=debug, held_stop=held):
            impress_cls, hyper_cls = V2.SELECTORS[V2.KV_HEAD]
            if on:
                sel = hyper_cls(w.runner, ctx, kv_prefetch="async", position_maps=h2.position_maps_for(ctx), sim_threshold=thr,
                                counter=counter, prefetch_executor=self.pool)
            else:
                sel = impress_cls(w.runner, ctx, sim_threshold=thr, counter=counter, prefetch="next_layer", prefetch_executor=self.pool)
            cache = ctx.cache.new_request()
            g = None
            if guard:
                GC.h1.poison_visual_rows(ctx.cache, ctx.meta)
                g = S1.UnreadRowGuard(ctx.meta).__enter__()
            try:
                with sel:
                    out = w.forward(cache, Q.P)
            finally:
                if g is not None:
                    g.__exit__(None, None, None)
        S1.BIAS.clear()
        # The worker's counters belong to the device and start again with the next worker_stream request: read them here.
        r = SimpleNamespace(sel=sel, counter=counter, out=out, calls=calls, k=[t.clone() for t in ctx.cache.k], v=[t.clone() for t in ctx.cache.v],
                            guard=S1.guard_summary(g) if g is not None else None,
                            gpu=sel.gpu_copy_stats() if isinstance(sel, GC.HyperWorkerStream) else None)
        ctx.close()
        return r

    def test_hyperinfer(self):
        sims = [row["sim"] for row in self._hyper(MAIN, impl="impress").sel.log]
        for thr in (io_.SIM_THRESHOLD, min(sims) - 1e-9, sorted(sims)[1], max(sims) + 1e-9):
            impress = self._hyper(MAIN, impl="impress", thr=thr)
            for held in (False, True):
                a = self._hyper(MAIN, held=held, thr=thr)
                b = self._hyper(WS, held=held, thr=thr)
                c = self._hyper(WS, held=held, guard=True, thr=thr)
                with self.subTest(thr=thr, held=held):
                    self.assertIsInstance(b.sel, GC.HyperWorkerStream)
                    self.assertIsInstance(b.sel, V2.Qwen3HyperInferSelectorKV)
                    self.assertNotIsInstance(a.sel, GC.HyperWorkerStream)
                    self.assertEqual(isinstance(b.sel, GC.HeldStop), held)
                    self.assertEqual(isinstance(a.sel, GC.HeldStop), held)
                    for r in (a, b):
                        self.assertEqual(S1.selection_digest(r.sel), S1.selection_digest(impress.sel))
                        self.assertTrue(torch.equal(Q.bits(r.out), Q.bits(impress.out)))
                        for li in range(Q.LAYERS):
                            self.assertTrue(torch.equal(Q.bits(r.k[li]), Q.bits(impress.k[li])))
                            self.assertTrue(torch.equal(Q.bits(r.v[li]), Q.bits(impress.v[li])))
                    self.assertEqual(S1.selection_digest(c.sel), S1.selection_digest(impress.sel))
                    self.assertTrue(torch.equal(Q.bits(c.out), Q.bits(impress.out)))
                    self.assertEqual((c.guard["layers_checked"], c.guard["unread_rows_used"], c.guard["non_finite_layers"]), (Q.LAYERS, 0, []))
                    hs, g = b.sel.hyperinfer_stats(), b.gpu
                    self.assertEqual(g["uploads"], len(hs["k_read_ms"]) + len(hs["v_read_ms"]))
                    self.assertEqual((g["upload_bytes"], g["retired"]), (hs["prefetched_bytes"], g["uploads"]))
                    self.assertEqual(_per_kind(b.counter)["probe"], _per_kind(impress.counter)["probe"])
                    if held:
                        self.assertEqual([x[1:] for x in a.calls], [x[1:] for x in b.calls])
                        self.assertEqual(_per_kind(a.counter), _per_kind(b.counter))
                        self.assertEqual(hs["jobs_exhausted"], Q.LAYERS - 1)
                        self.assertGreater(g["uploads"], 0)

    def test_impress_runs_the_same_class_under_both_rules(self):
        a, b = self._hyper(MAIN, impl="impress"), self._hyper(WS, impl="impress")
        self.assertIs(type(a.sel), type(b.sel))
        self.assertIs(type(a.sel), V2.Qwen3ImpressSelectorKV)
        self.assertEqual([x[1:] for x in a.calls], [x[1:] for x in b.calls])
        self.assertEqual(_per_kind(a.counter), _per_kind(b.counter))
        self.assertTrue(torch.equal(Q.bits(a.out), Q.bits(b.out)))


@unittest.skipUnless(CUDA, "needs a GPU")
class Qwen3CudaTests(Qwen3Tests):
    DEVICE = "cuda"


if __name__ == "__main__":
    unittest.main()
