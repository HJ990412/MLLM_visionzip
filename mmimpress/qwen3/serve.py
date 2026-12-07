"""Stored-KV requests for Qwen3-VL: FullLoad, Ours, IMPRESS and HyperInfer.

Common to the three stored methods (the conditions of the LLaVA main runs): the store's page
cache is dropped before the request, outside the timer; the timer starts right before the prompt
is assembled; one background worker does the disk reads (host memory only), started after the
prompt was tokenised; device copies and cache writes stay on the request thread; TTFT ends after
the first output token.  The rows before the image come from ``sys_kv.pt`` (loaded at activation).

  FullLoad    every visual row; the worker reads layer 0, 1, ... (K block, V block) ahead of the
              computation (``mmimpress.readahead.LayerReadAhead``), layer l's pre-hook takes its
              blocks.  No mask.
  Ours        the packed file -- k = ceil(0.25 N) image tokens in original order + vision_end, the
              same k in every layer -- in ONE ``preadv`` (on the worker), a compact cache, no
              hook, no mask, no use of the question.
  IMPRESS /   ``mmimpress.impress_official.OfficialImpressSelector`` and
  HyperInfer  ``mmimpress.hyperinfer_v2.HyperInferSelector`` (README 49) are used as they are --
              selection (whole-row column sums of the probe heads, top 25 %, mean pairwise Jaccard
              >= 0.3 -> vote, else the whole layer without a mask), K/V in separate 64-token
              chunk files, per-layer stored order from turn-1 statistics, next-layer probe key and
              predicted-chunk prefetch, no new read once the layer's GPU work is done.  Two
              things are Qwen3-specific and live here:
                * the hidden states -> probe queries / keys step: Qwen3 normalises q and k per
                  head (RMSNorm) before RoPE, and attention is grouped-query: query head h reads
                  KV head h // 4.  The probe heads are query heads 0, 1, 2 (the public code's
                  ``--sele-head 0 1 2``); all three read KV head 0;
                * the probe sidecar therefore stores the key of KV head 0 only (one head instead
                  of three: 1/3 of the probe key bytes -- in HyperInfer's favour).
              ``kv_prefetch="off"`` is IMPRESS (with its next-layer probe read-ahead).
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
import transformers.models.qwen3_vl.modeling_qwen3_vl as mq

from mmimpress import hyperinfer as h1
from mmimpress import hyperinfer_v2 as h2
from mmimpress import impress_official as io_
from mmimpress.readahead import LayerReadAhead
from mmimpress.store import IOCounter, chunks_for_tokens

from . import store as S

KEEP_RATIO = io_.KEEP_RATIO
SIM_THRESHOLD = io_.SIM_THRESHOLD
PROBE = len(io_.PROBE_HEADS)

# ------------------------------------------------- per-layer additive bias
_ORIG_EAGER = mq.eager_attention_forward
BIAS = {}


def _eager_with_bias(module, query, key, value, attention_mask, **kw):
    b = BIAS.get(getattr(module, "layer_idx", None)) if BIAS else None
    if b is not None:
        b = F.pad(b, (0, key.shape[-2] - b.shape[-1]))      # suffix keys stay unmasked
        attention_mask = b if attention_mask is None else attention_mask + b.to(attention_mask.dtype)
    return _ORIG_EAGER(module, query, key, value, attention_mask, **kw)


mq.eager_attention_forward = _eager_with_bias


def bias_from_keep(keep, meta, device, dtype=torch.bfloat16):
    """keep: (v_num,) bool over stored positions -> additive (1, 1, 1, prefix_len)."""
    b = torch.zeros(1, 1, 1, int(meta["prefix_len"]), device=device, dtype=dtype)
    v0, vn = int(meta["v_token_start"]), int(meta["v_token_num"])
    b[0, 0, 0, v0:v0 + vn] = torch.where(keep.to(device), torch.zeros((), dtype=dtype, device=device),
                                         torch.tensor(torch.finfo(dtype).min, dtype=dtype, device=device))
    return b


class Worker:
    """The single background reader; its thread exists before any request timer."""

    def __init__(self):
        from concurrent.futures import ThreadPoolExecutor
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="qwen3-kv-reader")
        self.executor.submit(lambda: None).result()

    def close(self):
        self.executor.shutdown(wait=True)


# ============================================================ turn-1 capture
class Turn1Stats(io_.Turn1AttentionStats):
    """``impress_official.Turn1AttentionStats`` on the Qwen3 decoder's eager attention.

    The weights the model computed have one row of heads per QUERY head, so ``[:probe]`` are query
    heads 0, 1, 2.  Vision-tower calls carry no ``layer_idx`` and are passed through.
    """

    def __enter__(self):
        if self._prev is not None:
            raise RuntimeError("Turn1Stats is single-use")
        self._prev = mq.eager_attention_forward
        mq.eager_attention_forward = self._forward
        return self

    def __exit__(self, *exc):
        assert mq.eager_attention_forward == self._forward, "eager attention was replaced while the capture was active"
        mq.eager_attention_forward = self._prev


# ================================================================= selectors
class Qwen3ImpressSelector(io_.OfficialImpressSelector):
    """IMPRESS's per-layer identify-then-load (public-code logic) on a Qwen3 decoder layer."""

    # ---- the probe sidecar of the Qwen3 store (KV head 0's key + trailer)
    def _prefetch_read(self, li):
        counter = IOCounter()
        t0 = time.perf_counter()
        block = S.read_probe_block(self.ctx.reader, li, counter)
        return block, counter, time.perf_counter() - t0

    def _probe_block(self, li):
        t0 = time.perf_counter()
        pending, self._pending = self._pending, None
        if pending is not None and pending[0] != li:
            if not pending[1].cancel():
                pending[1].exception()
            pending = None
        if pending is not None:
            future = pending[1]
            ready = future.done()
            block, counter, read_s = future.result()
            blocked = time.perf_counter() - t0
            self.read_blocked_seconds += blocked
            self._fold(counter)
            self.probe_log.append({"layer": li, "source": "prefetch", "read_s": read_s, "blocked_s": blocked,
                                   "wait_s": blocked, "ready_on_arrival": bool(ready)})
            return block
        block = S.read_probe_block(self.ctx.reader, li, self.io)
        blocked = time.perf_counter() - t0
        self.read_blocked_seconds += blocked
        self.probe_log.append({"layer": li, "source": "hook", "read_s": blocked, "blocked_s": blocked, "wait_s": 0.0,
                               "ready_on_arrival": None})
        return block

    # ---- one layer: hidden states -> probe queries/keys is the Qwen3 part; the rest is the parent's
    def _run(self, li, layer, h, kwargs):
        m, ctx = self.ctx.meta, self.ctx
        dev = h.device
        hd = int(m["head_dim"])
        v0, vn = m["v_token_start"], m["v_token_num"]
        nc = m["n_chunks_per_layer"]
        n = h.shape[1]
        P = self.probe
        kv_of = m["kv_head_of_query_head"][:P]              # KV head each probe query head reads
        column = m["probe_key_column_of_probe_head"][:P]     # its column in the probe sidecar

        attn = layer.self_attn
        hn = layer.input_layernorm(h)
        q = attn.q_norm(attn.q_proj(hn).view(1, n, -1, hd)).transpose(1, 2)      # (1, query heads, n, hd)
        kn = attn.k_norm(attn.k_proj(hn).view(1, n, -1, hd)).transpose(1, 2)     # (1, KV heads, n, hd)
        cos, sin = kwargs["position_embeddings"]
        q, kn = mq.apply_rotary_pos_emb(q, kn, cos, sin)
        q, kn = q[0, :P], kn[0, kv_of]                                           # (P, n, hd)

        probe_keys, prefix_rows = self._probe_block(li)
        pk = S.bits_to_bf16(probe_keys).to(dev).permute(1, 0, 2)[column]         # (P, vn, hd)
        sys_k = ctx.cache.k[li][0, kv_of, :v0]
        keys = torch.cat([sys_k, pk, kn], dim=1)
        suffix = io_.suffix_row_importance_from_qk(q, keys, v0 + vn, attn.scaling)[:, v0:]      # (P, vn)
        importance = prefix_rows[:P].to(dev) + suffix
        sep = self.sep.to(dev)
        importance[:, sep] = float("-inf")
        sel = io_.select_tokens(importance, self.k_keep, self.threshold)

        if sel["fallback"]:
            for kind in ("k", "v"):
                block = self._blocking(ctx.reader.read_full, li, kind, self.io)
                ctx.cache.write_full(li, kind, block)
            keep = torch.ones(vn, dtype=torch.bool)
            self.log.append({"layer": li, "mode": "fallback", "sim": sel["similarity"], "chunks": nc, "k_chunks": nc, "v_chunks": nc})
            # nothing is masked: no BIAS entry for this layer
        else:
            chosen = sel["selected"].cpu()
            cids = chunks_for_tokens(chosen.tolist() + self.sep.tolist(), vn, m["chunk_size"])
            for kind in ("k", "v"):
                rows, vals = self._blocking(ctx.reader.read_chunks, li, kind, cids, self.io)
                ctx.cache.write(li, kind, rows, vals)
            keep = torch.zeros(vn, dtype=torch.bool)
            keep[chosen] = True
            keep[self.sep] = True
            self.log.append({"layer": li, "mode": "consensus", "sim": sel["similarity"], "chunks": len(cids),
                             "k_chunks": len(cids), "v_chunks": len(cids)})
            BIAS[li] = bias_from_keep(keep, m, dev)
        self.keep_masks[li] = keep
        self._diag[li] = (prefix_rows[:P], suffix, sel["head_topk"])


class Qwen3HyperInferSelector(h2.HyperInferSelector, Qwen3ImpressSelector):
    """``hyperinfer_v2.HyperInferSelector`` (reactive truncation) over ``Qwen3ImpressSelector``.

    The method resolution order puts ``Qwen3ImpressSelector`` right behind ``HyperInferSelector``,
    so the latter's ``super()._run`` / ``super()._probe_block`` reach the Qwen3 versions.  Only the
    two places that name the LLaVA probe-sidecar reader are repeated here with the Qwen3 one.
    """

    def _submit(self, li):
        nxt = li + 1
        if nxt >= self._base_ctx.meta["num_layers"]:
            return
        job = h2.PrefetchJob(nxt, self.keep_masks[li])
        job.future = self._executor.submit(h2.run_prefetch_job, job, self._base_ctx.reader, self._maps[nxt - 1],
                                           self._base_ctx.meta["chunk_size"], S.read_probe_block)
        self._job = job
        self._submit_at = time.perf_counter()
        self.layers.setdefault(li, {})["submitted_at"] = self._submit_at

    def _probe_block(self, li):
        if self.kv_prefetch == "off":
            return Qwen3ImpressSelector._probe_block(self, li)
        job = self._cur
        rec = self.layers.setdefault(li, {})
        if job is not None and job.layer == li:
            t0 = time.perf_counter()
            ready = job.probe_ready.is_set()
            job.probe_ready.wait()
            wait = time.perf_counter() - t0
            if job.block is None:       # the probe read failed: raise the worker's error here
                job.future.result()
                raise RuntimeError("prefetch job ended without a probe block")
            self.read_blocked_seconds += wait
            rec.update(probe_wait_s=wait, probe_ready_on_arrival=bool(ready))
            self.probe_log.append({"layer": li, "source": "prefetch", "read_s": job.probe_done_at - job.started_at,
                                   "blocked_s": wait, "wait_s": wait, "ready_on_arrival": bool(ready)})
            block = job.block
        else:                           # layer 0: read in the hook
            t0 = time.perf_counter()
            block = S.read_probe_block(self._base_ctx.reader, li, self.io)
            blocked = time.perf_counter() - t0
            self.read_blocked_seconds += blocked
            self.probe_log.append({"layer": li, "source": "hook", "read_s": blocked, "blocked_s": blocked, "wait_s": 0.0,
                                   "ready_on_arrival": None})
            rec.update(probe_sync_s=blocked)
        self._probe_done_at = time.perf_counter()
        return block


class FullLoadSelector:
    """FullLoad: layer l's pre-hook writes that layer's whole K and V block into the cache.

    executor given   the worker reads the layers in order ahead of the computation
    executor None    the hook reads on the request thread
    """

    def __init__(self, runner, ctx, counter, executor=None, max_ahead=None):
        self.runner, self.ctx, self.io = runner, ctx, counter
        self._executor, self.max_ahead = executor, max_ahead
        self._stream = None
        self._handles = []
        self.done = set()
        self.hook_seconds = 0.0
        self.read_blocked_seconds = 0.0

    def _read_item(self, li):
        counter = IOCounter()
        k = self.ctx.reader.read_full(li, "k", counter)
        v = self.ctx.reader.read_full(li, "v", counter)
        return k, v, counter

    def __enter__(self):
        if self._executor is not None:
            self._stream = LayerReadAhead(self._executor, self._read_item, range(int(self.ctx.meta["num_layers"])),
                                          max_ahead=self.max_ahead).start()
        for li, layer in enumerate(self.runner.layers):
            self._handles.append(layer.register_forward_pre_hook(self._hook(li), with_kwargs=True))
        return self

    def __exit__(self, *exc):
        for h in self._handles:
            h.remove()
        self._handles = []
        if self._stream is not None:
            self._stream.close()

    def _hook(self, li):
        def hook(module, args, kwargs):
            if li in self.done:
                return                     # decoding: nothing left to load
            t0 = time.perf_counter()
            if self._stream is not None:
                k, v, counter = self._stream.take(li)
                self.read_blocked_seconds += time.perf_counter() - t0
                for kind, d in counter.per_kind.items():
                    self.io.record(kind, d["bytes"], d["seconds"], preads=d["preads"], units=d["units"])
            else:
                k = self.ctx.reader.read_full(li, "k", self.io)
                v = self.ctx.reader.read_full(li, "v", self.io)
                self.read_blocked_seconds += time.perf_counter() - t0
            self.ctx.cache.write_full(li, "k", k)
            self.ctx.cache.write_full(li, "v", v)
            self.done.add(li)
            self.hook_seconds += time.perf_counter() - t0
        return hook

    def stats(self):
        return {"prefetch": "layer_stream" if self._stream is not None else None, "hook_ms": self.hook_seconds * 1e3,
                "read_wait": {"read_blocked_ms": self.read_blocked_seconds * 1e3,
                              "readahead": self._stream.stats() if self._stream is not None else None}}


# ================================================================ debugging
class UnreadRowGuard(h1.UnreadRowGuard):
    """``hyperinfer.UnreadRowGuard`` on the Qwen3 decoder: a visual row that was not read holds NaN;
    masked columns are zeroed, so a NaN that reaches the softmax means an unread row was used."""

    def __enter__(self):
        self._prev = mq.eager_attention_forward
        mq.eager_attention_forward = self._forward
        return self

    def __exit__(self, *exc):
        assert mq.eager_attention_forward == self._forward, "eager attention was replaced while the guard was active"
        mq.eager_attention_forward = self._prev

    def _forward(self, module, query, key, value, attention_mask, **kw):
        li = getattr(module, "layer_idx", None)
        if li is None:                                       # vision tower
            return self._prev(module, query, key, value, attention_mask, **kw)
        v0, p0 = self.v0, self.v0 + self.vn
        bias = BIAS.get(li)
        if bias is not None:
            masked = bias[0, 0, 0, v0:p0] != 0
        else:
            masked = torch.zeros(self.vn, dtype=torch.bool, device=key.device)
        if li not in self.used:
            ok = torch.isfinite(key[0, :, v0:p0]).all(dim=2).all(dim=0) & torch.isfinite(value[0, :, v0:p0]).all(dim=2).all(dim=0)
            self.used[li], self.read[li] = (~masked).cpu(), ok.cpu()
        if bool(masked.any()):
            m = masked.view(1, 1, self.vn, 1)
            key, value = key.clone(), value.clone()
            key[:, :, v0:p0] = torch.where(m, torch.zeros((), dtype=key.dtype, device=key.device), key[:, :, v0:p0])
            value[:, :, v0:p0] = torch.where(m, torch.zeros((), dtype=value.dtype, device=value.device), value[:, :, v0:p0])
        out = self._prev(module, query, key, value, attention_mask, **kw)
        fin = bool(torch.isfinite(out[0]).all())
        self.finite[li] = fin and self.finite.get(li, True)
        self.calls += 1
        return out


# ================================================================== requests
def _begin(runner, ctx, factory, cold):
    """Outside the timer: bias table, cold page cache.  Then the timer and the prompt."""
    BIAS.clear()
    calls0 = runner.vision_calls
    dropped = ctx.drop_all() if cold else 0
    torch.cuda.synchronize(runner.device)
    t0 = time.perf_counter()
    question, history = factory()
    suffix, text, ids = runner.suffix_inputs(ctx.meta, question, history)
    return {"t0": t0, "t_prompt": time.perf_counter(), "suffix": suffix, "text": text, "ids": ids, "calls0": calls0,
            "dropped_files": dropped}


def _finish(runner, ctx, st, toks, timing, counter, extra):
    io = counter.summary()
    out = {"answer": runner.answer(toks), "first_token_id": toks[0], "generated_token_ids": toks,
           "request_started_at_s": st["t0"], "first_token_at_s": timing["first_token_at"],
           "request_finished_at_s": timing["finished_at"],
           "ttft_ms": (timing["first_token_at"] - st["t0"]) * 1e3, "request_e2e_ms": (timing["finished_at"] - st["t0"]) * 1e3,
           "timing_ms": {"prompt_and_tokenize": (st["t_prompt"] - st["t0"]) * 1e3, "prefill": timing["prefill_ms"],
                         "decode": timing["decode_ms"]},
           "vision_forward_count": runner.vision_calls - st["calls0"], "prompt": st["text"], "prompt_ids_collapsed": st["ids"],
           "suffix_input_ids": st["suffix"].tolist(), "input_token_count": int(ctx.meta["prefix_len"]) + int(st["suffix"].numel()),
           "N_image": int(ctx.meta["n_spatial"]), "io": io, "ssd_read_bytes": int(io["bytes"]), "read_calls": int(io["preads"]),
           "conditioned_files": st["dropped_files"], "store_kind": ctx.kind}
    out.update(extra)
    return out


@torch.inference_mode()
def request_fullload(runner, ctx, factory, *, worker=None, cold=True, max_ahead=None):
    """FullLoad.  ``worker`` given: asynchronous layer-order read-ahead; None: synchronous."""
    st = _begin(runner, ctx, factory, cold)
    counter = IOCounter()
    sel = FullLoadSelector(runner, ctx, counter, worker.executor if worker is not None else None, max_ahead)
    cache = ctx.cache.new_request()
    with sel:
        toks, timing = runner.decode_cached(cache, st["suffix"], int(ctx.meta["suffix_position_start"]), int(ctx.meta["prefix_len"]))
    del cache
    stats = sel.stats()
    return _finish(runner, ctx, st, toks, timing, counter,
                   {"method_family": "fullload", "async_read": worker is not None, "prefetch": stats["prefetch"],
                    "hook_ms": stats["hook_ms"], "read_wait": stats["read_wait"],
                    "read_blocked_ms": stats["read_wait"]["read_blocked_ms"], "kept_image_tokens": int(ctx.meta["n_spatial"]),
                    "cache_rows": int(ctx.meta["prefix_len"])})


@torch.inference_mode()
def request_ours(runner, ctx, factory, *, worker=None, cold=True, return_cache=None):
    """Ours.  One ``preadv`` of the packed file (on ``worker`` when given), compact cache, no hook."""
    st = _begin(runner, ctx, factory, cold)
    counter = IOCounter()
    r0 = time.perf_counter()
    if worker is not None:
        future = worker.executor.submit(ctx.read_all, counter)
        read_s = future.result()
    else:
        read_s = ctx.read_all(counter)
    blocked = time.perf_counter() - r0
    a0 = time.perf_counter()
    cache, rows = ctx.assemble()
    assemble_s = time.perf_counter() - a0
    if return_cache is not None:          # gates only: the assembled tensors, before the suffix is appended
        return_cache.append([(layer.keys.clone(), layer.values.clone()) for layer in cache.layers])
    toks, timing = runner.decode_cached(cache, st["suffix"], int(ctx.meta["suffix_position_start"]), rows)
    del cache
    m = ctx.meta
    return _finish(runner, ctx, st, toks, timing, counter,
                   {"method_family": "ours", "async_read": worker is not None, "read_blocked_ms": blocked * 1e3,
                    "packed_read_ms": read_s * 1e3, "assemble_call_ms": assemble_s * 1e3, "k_per_layer": list(m["k_per_layer"]),
                    "k_keep": int(m["k_keep"]), "kept_image_tokens": int(m["k_keep"]), "cache_rows": rows,
                    "selected_original_ids": list(m["selected_original_indices"]), "row_order": m["row_order"],
                    "query_score_calls": 0, "uses_question": False})


LAYER_COLUMNS = ("fallback", "window_ms", "sync_wait_ms", "probe_wait_ms", "inflight_wait_ms", "probe_sync_ms", "select_ms",
                 "sync_read_ms", "gpu_load_ms", "predicted_chunks", "k_done", "v_done", "needed_chunks", "k_hit", "v_hit",
                 "k_missing", "v_missing", "reads_done_in_window", "reads_done_after_stop", "late_starts", "worker_probe_ms",
                 "prefetched_tokens", "used_tokens", "hit_tokens", "ended", "jaccard_next")
IMPLEMENTATIONS = ("hyperinfer", "impress")


def selection_digest(selector):
    """Per layer: mode + SHA-1 (12 hex) of the kept stored positions -- for request-to-request comparison."""
    import hashlib
    modes = {r["layer"]: r["mode"] for r in selector.log}
    return [modes[li][0] + hashlib.sha1(selector.keep_masks[li].numpy().tobytes()).hexdigest()[:12]
            for li in sorted(selector.keep_masks)]


def guard_summary(guard):
    """Unread-row check of one request: every visual row an attention call could use was read."""
    layers = sorted(guard.used)
    unread_used = {li: int((guard.used[li] & ~guard.read[li]).sum()) for li in layers}
    return {"layers_checked": len(layers), "attention_calls": int(guard.calls),
            "used_rows": int(sum(int(guard.used[li].sum()) for li in layers)),
            "read_rows": int(sum(int(guard.read[li].sum()) for li in layers)),
            "unread_rows_left_nan": int(sum(int((~guard.read[li]).sum()) for li in layers)),
            "unread_rows_used": int(sum(unread_used.values())),
            "layers_with_unread_used": [li for li in layers if unread_used[li]],
            "non_finite_layers": [li for li in layers if not guard.finite.get(li, False)]}


@torch.inference_mode()
def request_hyperinfer(runner, ctx, factory, *, worker, kv_prefetch="async", ratio=KEEP_RATIO, probe=PROBE,
                       sim_threshold=SIM_THRESHOLD, cold=True, debug_unread_nan=False, selector_out=None, guard_out=None,
                       impl="hyperinfer"):
    """HyperInfer (``kv_prefetch="async"``) or IMPRESS on an official-layout store.

    impl="impress"      ``Qwen3ImpressSelector`` alone (next-layer probe read-ahead): the IMPRESS arm
    impl="hyperinfer"   ``Qwen3HyperInferSelector``; with ``kv_prefetch="off"`` it must behave as IMPRESS

    Timer boundaries are those of ``hyperinfer_v2.request_hyperinfer``: the page-cache drop, the
    worker and the store's position tables exist before the timer; the selector, the request's
    prefix cache and everything after are inside it.
    """
    if impl not in IMPLEMENTATIONS or (impl == "impress" and kv_prefetch != "off"):
        raise ValueError((impl, kv_prefetch))
    maps = h2.position_maps_for(ctx) if kv_prefetch != "off" else None
    guard = UnreadRowGuard(ctx.meta) if debug_unread_nan else None
    st = _begin(runner, ctx, factory, cold)
    counter = IOCounter()
    if impl == "impress":
        sel = Qwen3ImpressSelector(runner, ctx, ratio=ratio, probe=probe, sim_threshold=sim_threshold, counter=counter,
                                   prefetch="next_layer", prefetch_executor=worker.executor)
    else:
        sel = Qwen3HyperInferSelector(runner, ctx, kv_prefetch=kv_prefetch, position_maps=maps, ratio=ratio, probe=probe,
                                      sim_threshold=sim_threshold, counter=counter, prefetch_executor=worker.executor)
    if selector_out is not None:
        selector_out.append(sel)
    cache = ctx.cache.new_request()
    if guard is not None:
        h1.poison_visual_rows(ctx.cache, ctx.meta)
        guard.__enter__()
    try:
        with sel:
            toks, timing = runner.decode_cached(cache, st["suffix"], int(ctx.meta["suffix_position_start"]),
                                                int(ctx.meta["prefix_len"]))
    finally:
        if guard is not None:
            guard.__exit__(None, None, None)
        BIAS.clear()
    del cache
    if guard is not None and guard_out is not None:
        guard_out.append(guard)
    stats = sel.stats()
    nc = int(ctx.meta["n_chunks_per_layer"])
    extra = {"method_family": "impress_official", "async_read": True, "kv_prefetch": kv_prefetch, "selector_impl": impl,
             "selection_digest": selection_digest(sel), "unread_guard": guard_summary(guard) if guard is not None else None,
             "official_params": {"ratio": ratio, "probe": probe, "sim_threshold": sim_threshold},
             "read_blocked_ms": sel.read_blocked_seconds * 1e3, "n_score_rows": int(st["suffix"].numel()),
             "layer_sim": [r["sim"] for r in sel.log], "layer_fallback": [r["mode"] == "fallback" for r in sel.log],
             "layer_k_chunks": [r["k_chunks"] for r in sel.log], "chunks_per_layer": nc,
             "kept_image_tokens_per_layer": [int(sel.keep_masks[li].sum()) - sel.n_sep for li in sorted(sel.keep_masks)],
             "probe_sources": [r["source"] for r in sel.probe_log], **stats}
    if kv_prefetch != "off":
        hs = sel.hyperinfer_stats()
        extra["hyperinfer"] = {k: v for k, v in hs.items() if k not in ("layers", "k_read_ms", "v_read_ms", "probe_read_ms")}
        extra["hyperinfer_layers"] = {k: hs["layers"][k] for k in LAYER_COLUMNS}
        extra["hyperinfer_read_ms"] = {"k_mean": _mean(hs["k_read_ms"]), "v_mean": _mean(hs["v_read_ms"]),
                                       "probe_mean": _mean(hs["probe_read_ms"]), "k_reads": len(hs["k_read_ms"]),
                                       "v_reads": len(hs["v_read_ms"])}
    return _finish(runner, ctx, st, toks, timing, counter, extra)


def _mean(xs):
    return float(sum(xs) / len(xs)) if xs else None
