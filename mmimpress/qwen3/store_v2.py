"""Options added to the Qwen3-VL stores after the first MT-GQA run (README 57-59).

``mmimpress/qwen3/store.py`` is not changed; with the default arguments the functions here call it
and give exactly its result.

  write_official_store(..., probe_unit="query_head" | "kv_head")
      "query_head"  the layout of README 59: probe heads = query heads 0, 1, 2; the probe sidecar
                    holds the key of the KV head(s) those query heads read (KV head 0 only).
      "kv_head"     the HyperInfer paper's rule for grouped-query attention (IV-A, "Importance
                    metric": "token scores from query heads sharing the same KV head are summed
                    before selecting that KV head's top-ranked KVs"): probe heads = KV heads
                    0, 1, 2.  The sidecar holds the keys of KV heads 0, 1, 2 (768 B per token and
                    layer for Qwen3-VL-8B) and the float32 trailer holds, per KV head, the
                    prefix-row column sums summed over the query heads that read it (3, v_num).
                    K/V files, chunking and the per-layer stored order are the same as before.

  packed_layer_ranges / read_packed_range
      the packed file of Ours as one byte range per layer ([K block | V block] of that layer,
      ``<|vision_end|>`` included as the block's last row), for the layer-ordered read
      (``serve_v2.request_ours(readahead="layer_stream")``).  The file itself is unchanged.
"""
from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import torch

from mmimpress import impress_official as io_

from . import store as S

QUERY_HEAD, KV_HEAD = "query_head", "kv_head"
PROBE_UNITS = (QUERY_HEAD, KV_HEAD)
PROBE_KV_HEADS = (0, 1, 2)                     # the first three KV heads (our choice; the paper does not say which)
OFFICIAL_KV = "official_kv"                    # name of the store kind in the evaluation scripts (meta: store_kind "official")


def probe_query_heads(query_heads: int, kv_heads: int, probe=PROBE_KV_HEADS) -> list[list[int]]:
    """Per probe KV head g: the query heads that read it (``repeat_kv``: g * group ... g * group + group - 1)."""
    if query_heads % kv_heads:
        raise ValueError("query heads must be a multiple of KV heads")
    group = query_heads // kv_heads
    if max(probe) >= kv_heads:
        raise ValueError(f"the model has {kv_heads} KV heads; probe KV heads {list(probe)} do not exist")
    return [[g * group + j for j in range(group)] for g in probe]


def probe_unit_of(meta) -> str:
    """The probe unit an official-layout store was written for (stores of README 59 carry no field)."""
    return meta.get("probe_unit", QUERY_HEAD)


def write_official_store(out_dir, layers, v_start, n_image, prefix_ids, prefix_rows, order_scores, *, query_heads,
                         probe_unit=QUERY_HEAD, extra=None, timing_out=None):
    """``store.write_official_store`` with the probe unit as an option.

    prefix_rows   (L, 3, v_num) float32.  "query_head": query heads 0, 1, 2 (``serve.Turn1Stats``);
                  "kv_head": KV heads 0, 1, 2, each the sum over its query heads (``serve_v2.Turn1StatsKV``).
    """
    if probe_unit not in PROBE_UNITS:
        raise ValueError(f"probe_unit must be one of {PROBE_UNITS}, got {probe_unit!r}")
    if probe_unit == QUERY_HEAD:
        return S.write_official_store(out_dir, layers, v_start, n_image, prefix_ids, prefix_rows, order_scores,
                                      query_heads=query_heads, extra=extra, timing_out=timing_out)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    timing = {}
    meta = S._base_meta(layers, v_start, n_image, prefix_ids, query_heads, extra)
    L, vn, H = meta["num_layers"], meta["v_token_num"], meta["num_heads"]
    stored_heads = list(PROBE_KV_HEADS)
    groups = probe_query_heads(query_heads, H)
    probe = len(stored_heads)
    prefix_rows = torch.as_tensor(prefix_rows, dtype=torch.float32).cpu()
    order_scores = torch.as_tensor(order_scores, dtype=torch.float32).cpu()
    if tuple(prefix_rows.shape) != (L, probe, vn) or tuple(order_scores.shape) != (L, vn):
        raise ValueError(f"expected ({L}, {probe}, {vn}) and ({L}, {vn}), got {tuple(prefix_rows.shape)} and {tuple(order_scores.shape)}")
    if not (torch.isfinite(prefix_rows).all() and torch.isfinite(order_scores).all()):
        raise ValueError("turn-1 attention statistics are not finite")
    separators = meta["newline_idx"]
    S._write_sys(out_dir, layers, v_start, timing)
    orders, total, probe_bytes = [], 0, 0
    order_ms = 0.0
    for li, (k, v) in enumerate(layers):
        t0 = time.perf_counter()
        perm = io_.layer_order(order_scores[li], separators)
        order_ms += (time.perf_counter() - t0) * 1e3
        if sorted(perm) != list(range(vn)):
            raise ValueError("layer order is not a permutation")
        index = torch.tensor(perm, dtype=torch.long, device=k.device)
        ldir = out_dir / f"layer_{li:02d}"
        ldir.mkdir()
        kb = S._visual_block(k, v_start, meta["prefix_len"]).index_select(0, index)
        vb = S._visual_block(v, v_start, meta["prefix_len"]).index_select(0, index)
        for name, block in (("k", kb), ("v", vb)):
            payload = S.bf16_to_numpy(block).tobytes()
            S._write(ldir / f"{name}.bin", payload, timing)
            total += len(payload)
        trailer = np.ascontiguousarray(prefix_rows[li].numpy()[:, np.asarray(perm)].astype("<f4"))
        payload = S.bf16_to_numpy(kb[:, stored_heads]).tobytes() + trailer.tobytes()
        S._write(ldir / "probe_k.bin", payload, timing)
        probe_bytes += len(payload)
        orders.append([int(x) for x in perm])
    meta.update(store_kind=S.OFFICIAL, probe_unit=KV_HEAD, probe_heads=probe, probe_kv_heads=stored_heads,
                probe_query_heads_of_probe_head=groups, probe_key_kv_heads=stored_heads,
                probe_key_column_of_probe_head=list(range(probe)),
                order=orders, order_is_per_layer=True, newline_stored=[list(range(len(separators))) for _ in range(L)],
                reordered=True, physical_layout=io_.LAYOUT, storage_policy="full",
                probe_sidecar_trailer={"content": io_.TRAILER, "dtype": "<f4", "shape": [probe, vn],
                                       "offset_bytes": vn * probe * meta["head_dim"] * 2, "bytes": probe * vn * 4,
                                       "order": "stored", "rows": "text before the image + image + vision_end positions",
                                       "unit": "per probe KV head: sum over the query heads that read it"},
                bytes_visual_kv=total, bytes_probe_sidecar=probe_bytes, order_ms=order_ms)
    io_.validate_official_store(meta)
    S._finish(out_dir, meta, timing)
    if timing_out is not None:
        timing_out.update(timing)
    return meta


# ------------------------------------------------------------ packed, by layer
def packed_layer_ranges(meta) -> list[tuple[int, int, int]]:
    """[(layer, byte offset, byte length)]: layer l's [K (H, k + 1, hd) | V (H, k + 1, hd)] in ``kv_packed.bin``.

    Row k of every head block is ``<|vision_end|>``, so each layer's range brings that token's K/V
    of the layer; the rows before the image are in ``sys_kv.pt`` (loaded at activation).
    """
    L, two, H, R, hd = (int(x) for x in meta["packed_shape"])
    n = two * H * R * hd * 2
    if L * n != int(meta["packed_total_bytes"]):
        raise ValueError("packed shape and file length disagree")
    return [(li, li * n, n) for li in range(L)]


def read_packed_range(ctx, offset, length, counter=None):
    """One ``preadv`` of [offset, offset + length) into the same place of the context's host buffer.

    Returns (bytes, seconds).  Counted under kind ``packed`` like ``PackedContext.read_all``.
    """
    t0 = time.perf_counter()
    got = os.preadv(ctx.fd, [ctx._view[offset:offset + length]], offset)
    dt = time.perf_counter() - t0
    if got != length:
        raise IOError(f"short packed read: {got} != {length} at {offset}")
    if counter is not None:
        counter.record("packed", got, dt, preads=1, units=0)
    return got, dt


__all__ = ["QUERY_HEAD", "KV_HEAD", "PROBE_UNITS", "PROBE_KV_HEADS", "OFFICIAL_KV", "probe_query_heads", "probe_unit_of",
           "write_official_store", "packed_layer_ranges", "read_packed_range"]
