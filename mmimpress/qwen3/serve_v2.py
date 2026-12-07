"""Options added to the Qwen3-VL stored-KV requests after the first MT-GQA run (README 57-59).

``mmimpress/qwen3/serve.py`` is not changed.  Every function here takes the new behaviour as an
option whose default is the old behaviour, and with the default it calls ``serve.py``.

HyperInfer / IMPRESS: ``probe_unit``
  "query_head"  README 59: probe heads = query heads 0, 1, 2 (they all read KV head 0).
  "kv_head"     the HyperInfer paper's rule for grouped-query attention (IV-A, "Importance
                metric"): the scores of the query heads that share a KV head are summed, and the
                top tokens are taken per KV head.  Probe heads = KV heads 0, 1, 2; the score of KV
                head g is the sum over query heads 4g .. 4g+3 of the attention column sums (rows:
                prefix + suffix, causal softmax -- the same definition as before, per query head).
                Per KV head the top k = ceil(0.25 N); mean pairwise Jaccard of the three sets
                >= the threshold -> vote, else the whole layer without a mask; the result is
                applied to all KV heads (one mask for the layer, K/V rows of every head are
                read).  Everything else -- order, chunks, K/V files, prefetch, the stop -- is the
                code of README 49/59 (the same classes; only the importance step differs).

Ours: ``readahead``
  "none"          README 59: the packed file in one ``preadv``, then the computation.
  "layer_stream"  the LLaVA Ours' way (``mmimpress/packed_serve.py``, ``mmimpress/llava15/serve.py``):
                  one worker reads the packed file as one byte range per layer, in layer order;
                  layer l's pre-hook waits for its range, copies it to the GPU and the layer
                  computes while the worker goes on with the later layers.  Same file, same bytes,
                  same tokens; reads start after the timer started (after the prompt was
                  tokenised, like the other stored arms of this port).
"""
from __future__ import annotations

import contextlib
import time

import torch
import transformers.models.qwen3_vl.modeling_qwen3_vl as mq

from mmimpress import hyperinfer as h1
from mmimpress import hyperinfer_v2 as h2
from mmimpress import impress_official as io_
from mmimpress.readahead import LayerReadAhead
from mmimpress.store import IOCounter, chunks_for_tokens

from . import serve as S1
from . import store as S
from . import store_v2 as S2

QUERY_HEAD, KV_HEAD, PROBE_UNITS = S2.QUERY_HEAD, S2.KV_HEAD, S2.PROBE_UNITS
READAHEAD = ("none", "layer_stream")
GPU_COPY = ("non_blocking", "blocking")
NAN_BYTE = 0xFF                                  # 0xFFFF read as bfloat16 is a NaN


# ============================================================ turn-1 capture
class Turn1StatsKV(S1.Turn1Stats):
    """``serve.Turn1Stats`` with the prefix-row statistics per KV head.

    prefix_rows[g] = sum over the query heads that read KV head g (g = 0, 1, 2) of the prefix rows'
    column sums.  ``order_scores`` (every head, every row) is unchanged.
    """

    def _forward(self, module, query, key, value, attention_mask, **kw):
        out = self._prev(module, query, key, value, attention_mask, **kw)
        li = getattr(module, "layer_idx", None)
        if li is None or li in self._prefix:
            return out
        weights = out[1]
        cuda = weights.is_cuda
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        v0, p0 = self.v_start, self.v_start + self.v_num
        group = int(module.num_key_value_groups)
        assert weights.dim() == 4 and weights.shape[0] == 1 and weights.shape[-2] == weights.shape[-1] >= p0, tuple(weights.shape)
        assert weights.shape[1] == group * key.shape[1] and key.shape[1] >= self.probe, (tuple(weights.shape), tuple(key.shape))
        per_query = weights[0, :self.probe * group, :p0, v0:p0].sum(dim=1, dtype=torch.float32)       # (probe * group, v_num)
        self._prefix[li] = per_query.view(self.probe, group, -1).sum(dim=1)
        self._order[li] = weights[0, :, :, v0:p0].sum(dim=(0, 1), dtype=torch.float32)
        self.rows = int(weights.shape[-1])
        if cuda:
            torch.cuda.synchronize()
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        return out


@contextlib.contextmanager
def _turn1_stats_class(cls):
    """``Qwen3Runner.pixel_request(capture="official")`` builds ``serve.Turn1Stats``; for its duration
    that name is the given class (the runner looks it up at each call)."""
    prev = S1.Turn1Stats
    S1.Turn1Stats = cls
    try:
        yield
    finally:
        S1.Turn1Stats = prev


def pixel_request(runner, image_path, factory, capture=None, probe_unit=QUERY_HEAD):
    """``runner.pixel_request``; with ``capture="official"`` the turn-1 statistics are those of ``probe_unit``."""
    if probe_unit not in PROBE_UNITS:
        raise ValueError(f"probe_unit must be one of {PROBE_UNITS}, got {probe_unit!r}")
    if capture != "official" or probe_unit == QUERY_HEAD:
        return runner.pixel_request(image_path, factory, capture=capture)
    with _turn1_stats_class(Turn1StatsKV):
        res = runner.pixel_request(image_path, factory, capture=capture)
    res["capture"]["probe_unit"] = KV_HEAD
    return res


# ================================================================= selectors
class Qwen3ImpressSelectorKV(S1.Qwen3ImpressSelector):
    """IMPRESS's per-layer identify-then-load with the importance per KV head (the paper's GQA rule)."""

    def _run(self, li, layer, h, kwargs):
        m, ctx = self.ctx.meta, self.ctx
        if S2.probe_unit_of(m) != KV_HEAD:
            raise ValueError("this store was not written for probe_unit='kv_head'")
        dev = h.device
        hd = int(m["head_dim"])
        v0, vn = m["v_token_start"], m["v_token_num"]
        nc = m["n_chunks_per_layer"]
        n = h.shape[1]
        P = self.probe
        kvh = [int(g) for g in m["probe_kv_heads"][:P]]                    # probe KV heads
        column = m["probe_key_column_of_probe_head"][:P]                    # their columns in the sidecar
        group = int(m["query_heads"]) // int(m["num_heads"])
        qh = [g * group + j for g in kvh for j in range(group)]             # the query heads that read them, KV head by KV head

        attn = layer.self_attn
        hn = layer.input_layernorm(h)
        q = attn.q_norm(attn.q_proj(hn).view(1, n, -1, hd)).transpose(1, 2)      # (1, query heads, n, hd)
        kn = attn.k_norm(attn.k_proj(hn).view(1, n, -1, hd)).transpose(1, 2)     # (1, KV heads, n, hd)
        cos, sin = kwargs["position_embeddings"]
        q, kn = mq.apply_rotary_pos_emb(q, kn, cos, sin)
        q, kn = q[0, qh], kn[0, kvh]                                             # (P * group, n, hd), (P, n, hd)

        probe_keys, prefix_rows = self._probe_block(li)
        pk = S.bits_to_bf16(probe_keys).to(dev).permute(1, 0, 2)[column]         # (P, vn, hd)
        sys_k = ctx.cache.k[li][0, kvh, :v0]
        keys = torch.cat([sys_k, pk, kn], dim=1)                                 # (P, v0 + vn + n, hd)
        per_query = io_.suffix_row_importance_from_qk(q, keys.repeat_interleave(group, dim=0), v0 + vn, attn.scaling)[:, v0:]
        suffix = per_query.view(P, group, vn).sum(dim=1)                         # summed over the query heads of each KV head
        importance = prefix_rows[:P].to(dev) + suffix
        sep = self.sep.to(dev)
        importance[:, sep] = float("-inf")
        sel = io_.select_tokens(importance, self.k_keep, self.threshold)

        # ---- loading: the same as serve.Qwen3ImpressSelector._run (one keep mask for every KV head)
        if sel["fallback"]:
            for kind in ("k", "v"):
                block = self._blocking(ctx.reader.read_full, li, kind, self.io)
                ctx.cache.write_full(li, kind, block)
            keep = torch.ones(vn, dtype=torch.bool)
            self.log.append({"layer": li, "mode": "fallback", "sim": sel["similarity"], "chunks": nc, "k_chunks": nc, "v_chunks": nc})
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
            S1.BIAS[li] = S1.bias_from_keep(keep, m, dev)
        self.keep_masks[li] = keep
        self._diag[li] = (prefix_rows[:P], suffix, sel["head_topk"])


class Qwen3HyperInferSelectorKV(S1.Qwen3HyperInferSelector, Qwen3ImpressSelectorKV):
    """``serve.Qwen3HyperInferSelector`` over the KV-head importance.

    Method resolution order: Qwen3HyperInferSelector, hyperinfer_v2.HyperInferSelector,
    Qwen3ImpressSelectorKV, Qwen3ImpressSelector, OfficialImpressSelector -- the prefetch / stop code
    is untouched and its ``super()._run`` reaches the KV-head ``_run`` above.
    """


SELECTORS = {QUERY_HEAD: (S1.Qwen3ImpressSelector, S1.Qwen3HyperInferSelector),
             KV_HEAD: (Qwen3ImpressSelectorKV, Qwen3HyperInferSelectorKV)}


@torch.inference_mode()
def request_hyperinfer(runner, ctx, factory, *, worker, probe_unit=QUERY_HEAD, kv_prefetch="async", ratio=S1.KEEP_RATIO,
                       probe=S1.PROBE, sim_threshold=S1.SIM_THRESHOLD, cold=True, debug_unread_nan=False, selector_out=None,
                       guard_out=None, impl="hyperinfer"):
    """``serve.request_hyperinfer`` with ``probe_unit``.  The store must have been written for the same unit."""
    if probe_unit not in PROBE_UNITS:
        raise ValueError(f"probe_unit must be one of {PROBE_UNITS}, got {probe_unit!r}")
    if S2.probe_unit_of(ctx.meta) != probe_unit:
        raise ValueError(f"store probe unit {S2.probe_unit_of(ctx.meta)!r} != requested {probe_unit!r}")
    if probe_unit == QUERY_HEAD:
        out = S1.request_hyperinfer(runner, ctx, factory, worker=worker, kv_prefetch=kv_prefetch, ratio=ratio, probe=probe,
                                    sim_threshold=sim_threshold, cold=cold, debug_unread_nan=debug_unread_nan,
                                    selector_out=selector_out, guard_out=guard_out, impl=impl)
        out["probe_unit"] = QUERY_HEAD
        return out
    # ---- the body of serve.request_hyperinfer with the KV-head selector classes
    if impl not in S1.IMPLEMENTATIONS or (impl == "impress" and kv_prefetch != "off"):
        raise ValueError((impl, kv_prefetch))
    impress_cls, hyper_cls = SELECTORS[probe_unit]
    maps = h2.position_maps_for(ctx) if kv_prefetch != "off" else None
    guard = S1.UnreadRowGuard(ctx.meta) if debug_unread_nan else None
    st = S1._begin(runner, ctx, factory, cold)
    counter = IOCounter()
    if impl == "impress":
        sel = impress_cls(runner, ctx, ratio=ratio, probe=probe, sim_threshold=sim_threshold, counter=counter,
                          prefetch="next_layer", prefetch_executor=worker.executor)
    else:
        sel = hyper_cls(runner, ctx, kv_prefetch=kv_prefetch, position_maps=maps, ratio=ratio, probe=probe,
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
        S1.BIAS.clear()
    del cache
    if guard is not None and guard_out is not None:
        guard_out.append(guard)
    stats = sel.stats()
    nc = int(ctx.meta["n_chunks_per_layer"])
    extra = {"method_family": "impress_official", "async_read": True, "kv_prefetch": kv_prefetch, "selector_impl": impl,
             "probe_unit": probe_unit, "selection_digest": S1.selection_digest(sel),
             "unread_guard": S1.guard_summary(guard) if guard is not None else None,
             "official_params": {"ratio": ratio, "probe": probe, "sim_threshold": sim_threshold},
             "read_blocked_ms": sel.read_blocked_seconds * 1e3, "n_score_rows": int(st["suffix"].numel()),
             "layer_sim": [r["sim"] for r in sel.log], "layer_fallback": [r["mode"] == "fallback" for r in sel.log],
             "layer_k_chunks": [r["k_chunks"] for r in sel.log], "chunks_per_layer": nc,
             "kept_image_tokens_per_layer": [int(sel.keep_masks[li].sum()) - sel.n_sep for li in sorted(sel.keep_masks)],
             "probe_sources": [r["source"] for r in sel.probe_log], **stats}
    if kv_prefetch != "off":
        hs = sel.hyperinfer_stats()
        extra["hyperinfer"] = {k: v for k, v in hs.items() if k not in ("layers", "k_read_ms", "v_read_ms", "probe_read_ms")}
        extra["hyperinfer_layers"] = {k: hs["layers"][k] for k in S1.LAYER_COLUMNS}
        extra["hyperinfer_read_ms"] = {"k_mean": S1._mean(hs["k_read_ms"]), "v_mean": S1._mean(hs["v_read_ms"]),
                                       "probe_mean": S1._mean(hs["probe_read_ms"]), "k_reads": len(hs["k_read_ms"]),
                                       "v_reads": len(hs["v_read_ms"])}
    return S1._finish(runner, ctx, st, toks, timing, counter, extra)


# ===================================================== Ours, layer by layer
class PackedStreamSelector:
    """Ours with the packed file read one layer range at a time.

    executor given   one worker reads the ranges in layer order ahead of the computation
                     (``mmimpress.readahead.LayerReadAhead``); ``begin()`` starts it
    executor None    layer l's hook reads its own range on the request thread

    Layer l's pre-hook takes its range, copies it from the page-locked host buffer to the GPU and
    writes it into that layer's cache tensors; nothing of a layer is on the GPU before its hook.
    ``poison`` (gates): the host buffer and every visual GPU row hold NaN until they are read /
    written, so a layer that used rows which had not arrived would show.

    gpu_copy
      "non_blocking"  the layer's range goes from the page-locked buffer to the GPU with an
                      asynchronous copy: it is queued behind the earlier layers' kernels and the
                      request thread goes on (the range was read before the copy is queued and no
                      later read touches that part of the buffer).
      "blocking"      ``Tensor.to(device)`` as the LLaVA Ours' hook does it; the call returns when
                      the copy is done, i.e. after the GPU finished the layers before it.
    """

    def __init__(self, runner, ctx, counter, executor=None, max_ahead=None, poison=False, gpu_copy="non_blocking"):
        if gpu_copy not in GPU_COPY:
            raise ValueError(f"gpu_copy must be one of {GPU_COPY}, got {gpu_copy!r}")
        self.runner, self.ctx, self.io = runner, ctx, counter
        self._executor, self.max_ahead, self.poison = executor, max_ahead, bool(poison)
        self.gpu_copy = gpu_copy
        self._non_blocking = gpu_copy == "non_blocking"
        if self._non_blocking and ctx.device.type == "cuda" and not ctx.buffer.is_pinned():
            raise ValueError("gpu_copy='non_blocking' needs the page-locked host buffer")
        m = ctx.meta
        self.ranges = S2.packed_layer_ranges(m)
        self.L, _, self.H, self.R, self.hd = (int(x) for x in m["packed_shape"])
        if [li for li, _, _ in self.ranges] != list(range(len(runner.layers))):
            raise ValueError("the packed file does not hold every decoder layer")
        self.v0 = int(m["v_token_start"])
        self._stream = None
        self._handles = []
        self.done = set()
        self.k = self.v = None
        self.hook_seconds = self.read_blocked_seconds = self.copy_seconds = self.worker_read_seconds = 0.0
        self.read_bytes = self.read_calls = 0

    # ------------------------------------------------------------- reading
    def _read_item(self, li):
        _, offset, length = self.ranges[li]
        counter = IOCounter()
        n, dt = S2.read_packed_range(self.ctx, offset, length, counter)
        return n, dt, counter

    def begin(self):
        """Start the worker's reads.  Call after the request timer started."""
        if self._executor is not None and self._stream is None:
            self._stream = LayerReadAhead(self._executor, self._read_item, range(self.L), max_ahead=self.max_ahead).start()

    def new_cache(self):
        """The compact GPU cache [rows before the image | k image tokens | vision_end]; visual rows are
        written layer by layer in the hooks.  Returns (cache, rows)."""
        dev, ctx = self.ctx.device, self.ctx
        rows = self.v0 + self.R
        K = torch.empty((self.L, 1, self.H, rows, self.hd), device=dev, dtype=torch.bfloat16)
        V = torch.empty((self.L, 1, self.H, rows, self.hd), device=dev, dtype=torch.bfloat16)
        if self.poison:
            K[:, :, :, self.v0:] = float("nan")
            V[:, :, :, self.v0:] = float("nan")
        K[:, 0, :, :self.v0] = ctx.sys_k
        V[:, 0, :, :self.v0] = ctx.sys_v
        self.k = [K[li] for li in range(self.L)]
        self.v = [V[li] for li in range(self.L)]
        return S.cache_from_tensors(ctx.config, self.k, self.v), rows

    def __enter__(self):
        self.begin()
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
                n, dt, counter = self._stream.take(li)
            else:
                n, dt, counter = self._read_item(li)
            t1 = time.perf_counter()
            self.read_blocked_seconds += t1 - t0
            for kind, d in counter.per_kind.items():
                self.io.record(kind, d["bytes"], d["seconds"], preads=d["preads"], units=d["units"])
            self.read_bytes += n
            self.read_calls += 1
            self.worker_read_seconds += dt
            _, offset, length = self.ranges[li]
            block = self.ctx.buffer[offset:offset + length].to(self.ctx.device, non_blocking=self._non_blocking)
            block = block.view(torch.bfloat16).view(2, self.H, self.R, self.hd)
            self.k[li][0, :, self.v0:] = block[0]
            self.v[li][0, :, self.v0:] = block[1]
            self.done.add(li)
            now = time.perf_counter()
            self.copy_seconds += now - t1
            self.hook_seconds += now - t0
        return hook

    def stats(self):
        m = self.ctx.meta
        if self.read_bytes != int(m["packed_total_bytes"]) or self.done != set(range(self.L)):
            raise AssertionError("the layer-ordered read did not cover the packed file")
        ra = self._stream.stats() if self._stream is not None else None
        read_ms, blocked_ms = self.worker_read_seconds * 1e3, self.read_blocked_seconds * 1e3
        return {"readahead": "layer_stream", "gpu_copy": self.gpu_copy, "async_read": self._stream is not None,
                "hook_ms": self.hook_seconds * 1e3,
                "read_blocked_ms": blocked_ms, "packed_read_ms": read_ms, "gpu_copy_ms": self.copy_seconds * 1e3,
                # share of the read time that did not hold the request thread (0 for the one-read path)
                "read_overlap_ratio": max(0.0, 1.0 - blocked_ms / read_ms) if read_ms > 0 else None,
                "layers_ready_on_arrival": ra["ready_on_arrival"] if ra else 0, "read_wait": {"read_blocked_ms": blocked_ms, "readahead": ra},
                "planned_packed_read": {"ranges": self.L, "bytes_per_range": self.ranges[0][2],
                                        "structural": "<|vision_end|> is the last row of every layer's K and V block; "
                                                      "the rows before the image come from sys_kv.pt (activation)"}}


class LayerOrderGuard:
    """Gates: with ``PackedStreamSelector(poison=True)``, check at every decoder layer's first attention
    call that the visual K/V rows of THAT layer are finite (they were read and written), that the
    attention output is finite, and that the visual rows of the layers after it still hold NaN on the GPU."""

    def __init__(self, selector):
        self.sel = selector
        self.read, self.finite, self.later_nan = {}, {}, {}
        self.calls = 0
        self._prev = None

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
        s = self.sel
        v0, p0 = s.v0, s.v0 + s.R
        if li not in self.read:
            self.read[li] = bool(torch.isfinite(key[0, :, v0:p0]).all()) and bool(torch.isfinite(value[0, :, v0:p0]).all())
            later = [bool(torch.isnan(s.k[j][0, :, v0:]).all()) and bool(torch.isnan(s.v[j][0, :, v0:]).all())
                     for j in range(li + 1, s.L)]
            self.later_nan[li] = all(later) if later else None
        out = self._prev(module, query, key, value, attention_mask, **kw)
        self.finite[li] = bool(torch.isfinite(out[0]).all()) and self.finite.get(li, True)
        self.calls += 1
        return out

    def summary(self):
        layers = sorted(self.read)
        return {"layers_checked": len(layers), "attention_calls": int(self.calls),
                "layers_used_before_read": [li for li in layers if not self.read[li]],
                "non_finite_layers": [li for li in layers if not self.finite.get(li, False)],
                "layers_whose_later_layers_still_held_nan": sum(self.later_nan[li] is True for li in layers),
                "layers_with_later_layers": sum(self.later_nan[li] is not None for li in layers)}


@torch.inference_mode()
def request_ours(runner, ctx, factory, *, worker=None, cold=True, readahead="none", max_ahead=None, debug_unread_nan=False,
                 return_cache=None, gpu_copy="non_blocking"):
    """Ours.  ``readahead="none"``: ``serve.request_ours`` (one ``preadv``).  ``"layer_stream"``: one range
    per layer, read in layer order by ``worker`` (None: by the request thread inside each layer's hook);
    ``gpu_copy`` as in ``PackedStreamSelector``."""
    if readahead not in READAHEAD:
        raise ValueError(f"readahead must be one of {READAHEAD}, got {readahead!r}")
    if readahead == "none":
        if debug_unread_nan or max_ahead is not None:
            raise ValueError("debug_unread_nan / max_ahead belong to readahead='layer_stream'")
        out = S1.request_ours(runner, ctx, factory, worker=worker, cold=cold, return_cache=return_cache)
        read_ms, blocked = out["packed_read_ms"], out["read_blocked_ms"]
        out.update(readahead="none", hook_ms=0.0, gpu_copy_ms=out["assemble_call_ms"], layers_ready_on_arrival=0,
                   read_overlap_ratio=max(0.0, 1.0 - blocked / read_ms) if read_ms > 0 else None)
        return out
    if debug_unread_nan:                    # outside the timer: nothing of an earlier request is left in the host buffer
        ctx.buffer.fill_(NAN_BYTE)
    st = S1._begin(runner, ctx, factory, cold)
    counter = IOCounter()
    sel = PackedStreamSelector(runner, ctx, counter, worker.executor if worker is not None else None, max_ahead,
                               poison=debug_unread_nan, gpu_copy=gpu_copy)
    sel.begin()                             # the worker's reads start here: timer running, prompt tokenised
    cache, rows = sel.new_cache()
    guard = LayerOrderGuard(sel) if debug_unread_nan else None
    if guard is not None:
        guard.__enter__()
    try:
        with sel:
            toks, timing = runner.decode_cached(cache, st["suffix"], int(ctx.meta["suffix_position_start"]), rows)
    finally:
        if guard is not None:
            guard.__exit__(None, None, None)
    if return_cache is not None:            # gates only: the prefix rows as the layers used them
        return_cache.append([(k[:, :, :rows].clone(), v[:, :, :rows].clone()) for k, v in zip(sel.k, sel.v)])
    del cache
    m = ctx.meta
    extra = {"method_family": "ours", "k_per_layer": list(m["k_per_layer"]), "k_keep": int(m["k_keep"]),
             "kept_image_tokens": int(m["k_keep"]), "cache_rows": rows, "selected_original_ids": list(m["selected_original_indices"]),
             "row_order": m["row_order"], "query_score_calls": 0, "uses_question": False,
             "unread_guard": guard.summary() if guard is not None else None, **sel.stats()}
    return S1._finish(runner, ctx, st, toks, timing, counter, extra)


__all__ = ["QUERY_HEAD", "KV_HEAD", "PROBE_UNITS", "READAHEAD", "GPU_COPY", "Turn1StatsKV", "pixel_request", "Qwen3ImpressSelectorKV",
           "Qwen3HyperInferSelectorKV", "SELECTORS", "request_hyperinfer", "PackedStreamSelector", "LayerOrderGuard", "request_ours"]
