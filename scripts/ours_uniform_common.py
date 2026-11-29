"""Ours with a uniform 25 % row budget in every decoder layer: the pieces every run of this series shares.

Ours = image-only VisionZip importance, k_l = ceil(0.25 * N) rows in every layer, rows stored in the
original token order (``row_order="original"``), packed store, asynchronous read.  The layer
allocation of the earlier Ours (PyramidKV-style: ``PYR-beta-raw`` for LLaVA-NeXT, ``PYR-b20`` for
LLaVA-1.5) is not used.  Everything else is the earlier Ours.

No existing file is edited.  The imported harness modules (scripts/209 and scripts/222 for LLaVA-NeXT,
scripts/206 for LLaVA-1.5) read the Ours vector from module constants; ``apply`` replaces those
constants, in the calling process only, by the uniform document and registers the three Ours arms
(synchronous read, asynchronous read, second execution) under names that say "U".  The request,
capture, writer and activation calls are the harness's own.

The uniform documents are the existing ones (not created here):

  LLaVA-NeXT  results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json      (alloc_id "U")
  LLaVA-1.5   results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json     (alloc_id "U25")

Also here: the store checks of the gates (k_l, packed rows against the FullLoad store of the same
image, bit for bit), the comparison of two stores of one image built from different questions, and
the paired statistics of the reports (image-cluster bootstrap).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

NUM_LAYERS = 32
RATIO = 0.25
RATIO_SHA = "54ea273e1a38b1e8b02b96237381f982344cd28ca8466162876e161cdb8ff3ba"      # sha256 of the 32 ratios (both documents)
VECTOR = {"next": "U", "l15": "U25"}
VECTOR_SOURCE = {"next": ROOT / "results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json",
                 "l15": ROOT / "results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json"}
VECTOR_FILE_SHA = {"next": "d6ea0c408baf2a8f5b73181579e7c4b70d090c69c7c1a3e8f010104ac22196e3",
                   "l15": "1fc2f0bedbe2f55df4339e1ed367f79babd799a52728e54579d695cf59cc5b35"}
# the Ours arms of the earlier runs (PyramidKV-style allocation); reference rows only
PYR_VECTOR = {"next": "PYR-beta-raw", "l15": "PYR-b20"}
PYR_OURS = {"next": "ours_origorder_kv25_PYR-beta-raw_packed_async", "l15": "llava15_kv_PYR-b20_origorder_packed_async"}
_BASE = {"next": "ours_origorder_kv25_U_packed", "l15": "llava15_kv_U25_origorder_packed"}
OURS_SYNC = dict(_BASE)                                             # synchronous read (gates only)
OURS = {m: b + "_async" for m, b in _BASE.items()}                  # Ours
OURS_REPEAT = {m: b + "_async_repeat" for m, b in _BASE.items()}    # Ours executed a second time (gates only)
ORIG_KIND = {m: f"packedorig_{v}" for m, v in VECTOR.items()}       # store kind: packed, original row order, uniform
MODEL_KEYS = {"next": "next", "l15": "l15", "llava15": "l15"}
SHOW = 20
RESAMPLES, SEED, BATCH = 10000, 1234, 250
# metadata keys that record the capturing request (ids, timings), not what is stored or where
PROVENANCE_KEYS = {"source_dialog_id", "source_turn_id", "source_method_id", "source_execution_id", "source_logical_request_id",
                   "turn1_capture", "packed_writer_timing_ms"}
PAYLOAD_DIGEST_KEY = "packed_sha256"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def uniform_count(n_content):
    """k_l of every layer: ceil(0.25 * N), in integers."""
    return (int(n_content) + 3) // 4


def load_vector(model):
    """The existing uniform document of a model, checked against the constants above."""
    model = MODEL_KEYS[model]
    path = VECTOR_SOURCE[model]
    assert sha(path) == VECTOR_FILE_SHA[model], f"the uniform document of {model} changed"
    doc = json.loads(path.read_text())
    assert doc["alloc_id"] == VECTOR[model] and doc["num_layers"] == NUM_LAYERS and doc["total_ratio"] == RATIO
    assert doc["layer_keep_ratios"] == [RATIO] * NUM_LAYERS and doc["layer_budget_sha256"] == RATIO_SHA
    return doc


# ------------------------------------------------------------------ the swap
def _arm(kind, asynchronous, display):
    return {"family": "ours", "kind": kind, "async": asynchronous, "display": display}


def apply(model, harness):
    """Make the uniform document the Ours vector of an imported harness module (this process only).

    ``harness``: scripts/222 or scripts/209 (LLaVA-NeXT; scripts/222 holds scripts/209 as ``N``) or
    scripts/206 (LLaVA-1.5).  Returns the names of this model's Ours arms and store kind.
    Nothing is written; the PyramidKV-style arms stay in the arm table and are never run.
    """
    model = MODEL_KEYS[model]
    doc = load_vector(model)
    names = {"vector": VECTOR[model], "sync": OURS_SYNC[model], "ours": OURS[model], "repeat": OURS_REPEAT[model], "kind": ORIG_KIND[model]}
    modules = [harness] + ([harness.N] if hasattr(harness, "N") else [])
    src = modules[-1]                      # the module that defines the arm table and the writer / activation calls
    arms = src.ARMS
    assert all(m.ARMS is arms for m in modules)
    old_kind = src.ORIG_KIND
    assert old_kind == f"packedorig_{PYR_VECTOR[model]}" and arms[PYR_OURS[model]]["kind"] == old_kind, "not the harness this swap was written for"
    arms[names["sync"]] = _arm(names["kind"], False, "Ours, 동기 읽기")
    arms[names["ours"]] = _arm(names["kind"], True, "Ours")
    arms[names["repeat"]] = _arm(names["kind"], True, "Ours, 두 번째 실행")
    for name in (names["ours"], names["repeat"]):
        src.READAHEAD[name] = src.READAHEAD[PYR_OURS[model]]
    for mod in modules:
        assert mod.READAHEAD is src.READAHEAD
        mod.VECTOR, mod.VECTOR_SOURCE = names["vector"], VECTOR_SOURCE[model]
        mod.VECTOR_FILE_SHA, mod.VECTOR_RATIO_SHA = VECTOR_FILE_SHA[model], RATIO_SHA
        mod.ORIG_KIND = names["kind"]
        if model == "next":
            mod.ORIG, mod.ORIG_ASYNC, mod.ORIG_REPEAT = names["sync"], names["ours"], names["repeat"]
        else:
            mod.OURS, mod.OURS_ASYNC, mod.OURS_REPEAT = names["sync"], names["ours"], names["repeat"]
    if model == "l15":
        from mmimpress.llava15.store import keep_counts
        counts = keep_counts(doc, src.N_VISUAL)
        assert counts == [uniform_count(src.N_VISUAL)] * NUM_LAYERS
        packed = sum(2 * k * src.S.ROW_BYTES for k in counts)
        assert packed == src.PACKED_BYTES, "the uniform store is not the size of the earlier Ours store"      # same total row budget
        src.VECTOR_FRACTION = (1, 4)
        src.PACKED_KINDS[names["kind"]] = src.PACKED_KINDS[old_kind]
        src.STORE_FORMATS[names["kind"]] = src.STORE_FORMATS[old_kind]
    return names


def budget_entry(model, path):
    """The ``layer_budgets[<vector>]`` entry of a run configuration, from the run's copy of the uniform document."""
    model = MODEL_KEYS[model]
    assert sha(path) == VECTOR_FILE_SHA[model]
    if model == "next":
        from mmimpress.layer_budget import load_budget_document
        doc = load_budget_document(path)
        entry = {"path": str(Path(path).relative_to(ROOT)), "layer_budget_sha256": doc["layer_budget_sha256"], "layer_keep_ratios": doc["layer_keep_ratios"],
                 "r_min": doc["r_min"], "r_max": doc["r_max"], "alloc_id": doc["alloc_id"], "policy": doc["policy"], "schema": doc["schema"],
                 "num_layers": doc["num_layers"], "total_ratio": doc["total_ratio"], "source": doc["source"]}
    else:
        from mmimpress.llava15.store import load_budget
        entry = dict(load_budget(path), path=str(Path(path).relative_to(ROOT)))
    assert entry["alloc_id"] == VECTOR[model] and entry["layer_budget_sha256"] == RATIO_SHA and entry["layer_keep_ratios"] == [RATIO] * NUM_LAYERS
    return entry


# -------------------------------------------------------------- store checks
def counts_check(meta):
    """Gate: every layer keeps ceil(0.25 * N) rows; the total is 32 * ceil(0.25 * N)."""
    n = int(meta["n_spatial"])
    k = uniform_count(n)
    counts = [int(c) for c in meta["layer_keep_counts"]]
    ok = (k == math.ceil(RATIO * n) and counts == [k] * NUM_LAYERS and sum(counts) == NUM_LAYERS * k
          and [int(c) for c in meta["payload_rows_per_layer"]] == counts and int(meta["stored_content_count_total"]) == NUM_LAYERS * k
          and meta["layer_budget_sha256"] == RATIO_SHA and meta["layer_keep_ratios"] == [RATIO] * NUM_LAYERS
          and meta.get("row_order") == "original")
    return {"N": n, "k": k, "rows_total": int(sum(counts)), "distinct_counts": sorted(set(counts)), "layer_budget_id": meta.get("layer_budget_id"),
            "packed_total_bytes": int(meta["packed_total_bytes"]), "status": "PASS" if ok else "FAIL"}


def packed_rows_equal_raster(packed_dir, raster_dir):
    """Gate: every K row and V row of the packed (Ours) store is bit-identical to the row of the same
    token in the FullLoad (raster) store of the same image; the same for the separator rows.

    Both stores are read back from disk.  The raster store holds, per layer, ``k.bin`` / ``v.bin`` =
    (v_token_num, heads, head_dim) FP16 in the original token order."""
    from mmimpress.packed_store import PACKED_NAME, layer_original_indices
    packed_dir, raster_dir = Path(packed_dir), Path(raster_dir)
    mp = json.loads((packed_dir / "meta.json").read_text())
    mr = json.loads((raster_dir / "meta.json").read_text())
    geometry = all(mp[k] == mr[k] for k in ("v_token_start", "v_token_num", "num_layers", "num_heads", "head_dim", "dtype", "newline_idx", "n_spatial",
                                             "prefix_input_ids", "image_input_sha256"))
    raster_is_raster = mr.get("reordered") is False and mr.get("physical_layout", "raster") == "raster"
    row_bytes = int(mp["packed_row_bytes"])
    assert row_bytes == int(mr["num_heads"]) * int(mr["head_dim"]) * 2
    v_num, L = int(mr["v_token_num"]), int(mr["num_layers"])
    per_layer = layer_original_indices(mp)
    counts = [int(c) for c in mp["layer_keep_counts"]]
    newline = [int(i) for i in mp["newline_idx"]]
    n_sep = len(newline)
    blob = np.fromfile(packed_dir / PACKED_NAME, dtype=np.uint8)
    size_ok = int(blob.size) == int(mp["packed_total_bytes"])
    rows = different = sep_rows = sep_different = 0
    indices_ok = True
    if geometry and raster_is_raster and size_ok:
        sep = blob[int(mp["packed_sep_offset"]):].reshape(2, L, n_sep, row_bytes) if n_sep else None
        for li in range(L):
            idx = np.asarray(per_layer[li], dtype=np.int64)
            indices_ok = indices_ok and len(idx) == counts[li] and (len(idx) == 0 or (int(idx.min()) >= 0 and int(idx.max()) < v_num)) \
                and not set(per_layer[li]) & set(newline) and list(idx) == sorted(set(per_layer[li]))
            for ki, kind in enumerate(("k", "v")):
                full = np.fromfile(raster_dir / f"layer_{li:02d}" / f"{kind}.bin", dtype=np.uint8)
                assert full.size == v_num * row_bytes, (li, kind, full.size)
                full = full.reshape(v_num, row_bytes)
                off = int(mp["packed_layout"][li][f"{kind}_offset"])
                mine = blob[off:off + counts[li] * row_bytes].reshape(counts[li], row_bytes)
                rows += counts[li]; different += int((mine != full[idx]).any(axis=1).sum())
                if n_sep:
                    sep_rows += n_sep; sep_different += int((sep[ki, li] != full[np.asarray(newline)]).any(axis=1).sum())
                del full
    ok = geometry and raster_is_raster and size_ok and indices_ok and rows == 2 * sum(counts) and different == 0 and sep_different == 0 \
        and sep_rows == 2 * L * n_sep
    return {"status": "PASS" if ok else "FAIL", "geometry_and_prefix_ids_equal": bool(geometry), "fullload_store_is_raster": bool(raster_is_raster),
            "packed_file_size_ok": bool(size_ok), "index_tables_valid": bool(indices_ok), "kv_rows_compared": int(rows), "kv_rows_different": int(different),
            "separator_rows_compared": int(sep_rows), "separator_rows_different": int(sep_different), "layers": L,
            "packed_sha256": mp["packed_sha256"], "packed_source_method": mp.get("source_method_id"), "raster_source_method": mr.get("source_method_id")}


def store_layout(meta):
    """What is stored and where (no K/V value): per-layer index tables, row counts, byte table."""
    from mmimpress.packed_store import layer_original_indices
    return {"layer_indices": layer_original_indices(meta), "stored_original_indices": meta["stored_original_indices"],
            "stored_min_keep_count": meta["stored_min_keep_count"], "layer_keep_counts": meta["layer_keep_counts"],
            "packed_layout": meta["packed_layout"], "packed_sep_offset": meta["packed_sep_offset"], "packed_sep_bytes": meta["packed_sep_bytes"],
            "packed_total_bytes": meta["packed_total_bytes"], "packed_row_bytes": meta["packed_row_bytes"], "newline_idx": meta["newline_idx"]}


def layouts_equal(metas, files):
    """Question independence of several stores of one image (built from different questions).

    Judged: index tables, row counts, byte table, file set, and every metadata field except the record
    of the capturing request and the payload digest.  The K/V payload bytes are not judged (the K/V a
    turn-1 forward captures depends on the token length of its prompt; decision of 2026-11-20)."""
    ref = metas[0]
    layout = [store_layout(m) for m in metas]
    tables = all(x == layout[0] for x in layout)
    differing = sorted({k for m in metas for k in set(m) | set(ref) if m.get(k) != ref.get(k)})
    meta_equal = set(differing) <= PROVENANCE_KEYS | {PAYLOAD_DIGEST_KEY}
    files_equal = all(f == files[0] for f in files) and "visionzip_layout.pt" not in files[0]
    flags = all(m.get("layout_uses_dataset_question") is False and m.get("llm_used_for_layout_scoring") is False
                and m.get("calibration_questions") == 0 for m in metas)
    return {"index_tables_row_counts_byte_table_equal": bool(tables), "metadata_equal_outside_request_records_and_payload_digest": bool(meta_equal),
            "metadata_keys_that_differ": differing, "file_sets_equal_no_importance_artifact": bool(files_equal),
            "no_question_llm_calibration_flags": bool(flags), "status": "PASS" if tables and meta_equal and files_equal and flags else "FAIL"}


# ---------------------------------------------------------------- statistics
def cluster_resamples(n_clusters, resamples=RESAMPLES, seed=SEED, batch=BATCH):
    rng = np.random.default_rng(seed)
    left = resamples
    while left > 0:
        k = min(batch, left)
        yield rng.integers(0, n_clusters, size=(k, n_clusters))
        left -= k


def paired_diff(per):
    """per: (clusters, 3) = (sum a, sum b, count) over the same requests.  Difference of means a - b, cluster bootstrap 95 % CI."""
    per = np.asarray(per, dtype=np.float64)
    boot = []
    for idx in cluster_resamples(len(per)):
        s = per[idx]
        boot.append((s[..., 0].sum(1) - s[..., 1].sum(1)) / s[..., 2].sum(1))
    boot = np.concatenate(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float((per[:, 0].sum() - per[:, 1].sum()) / per[:, 2].sum()), "ci_low": float(lo), "ci_high": float(hi),
            "clusters": int(len(per)), "requests": int(per[:, 2].sum()), "resamples": RESAMPLES, "seed": SEED}


def paired_ratio(per):
    """per: (clusters, >=2) = (sum a, sum b, ...) over the same requests.  Ratio of means a / b, cluster bootstrap 95 % CI."""
    per = np.asarray(per, dtype=np.float64)
    boot = []
    for idx in cluster_resamples(len(per)):
        s = per[idx]
        boot.append(s[..., 0].sum(1) / s[..., 1].sum(1))
    boot = np.concatenate(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"ratio": float(per[:, 0].sum() / per[:, 1].sum()), "ci_low": float(lo), "ci_high": float(hi),
            "clusters": int(len(per)), "resamples": RESAMPLES, "seed": SEED}


def per_cluster(cells_a, cells_b, key, turns=(2, 3)):
    """cells: {(dialog, turn): {"cluster": .., key: ..}} of two methods -> per-cluster (sum a, sum b, count) over the common requests."""
    acc = {}
    for k, a in cells_a.items():
        if k[1] not in turns or k not in cells_b:
            continue
        x = acc.setdefault(a["cluster"], [0.0, 0.0, 0])
        x[0] += a[key]; x[1] += cells_b[k][key]; x[2] += 1
    return np.array([acc[i] for i in sorted(acc)], dtype=np.float64).reshape(-1, 3)


def summary(cells, score_key="score", turns=(2, 3)):
    fu = [c for k, c in cells.items() if k[1] in turns]
    ttft = np.array([c["ttft"] for c in fu], dtype=np.float64)
    out = {"requests": len(fu), "quality": float(100 * np.mean([c[score_key] for c in fu])),
           "ttft_mean_ms": float(ttft.mean()), "ttft_p50_ms": float(np.median(ttft)), "ttft_p95_ms": float(np.percentile(ttft, 95)),
           "ssd_mb_per_followup": float(np.mean([c["bytes"] for c in fu]) / 1e6), "read_calls_per_followup": float(np.mean([c["calls"] for c in fu]))}
    return out
