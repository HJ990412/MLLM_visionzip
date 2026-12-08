#!/usr/bin/env python3
"""Shared by scripts/278 (gates) and scripts/279 (report) of the gpu_copy comparison
(docs/gpu_copy_contract.md): where a run keeps its rows, one record format for the three models, the
image-level bootstrap, and the numbers the contract fixes before the measurement.

Nothing here loads a model or touches the GPU.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ("next", "l15", "qwen3")
LABEL = {"next": "LLaVA-NeXT-7B", "l15": "LLaVA-1.5-7B", "qwen3": "Qwen3-VL-8B"}
RUN_PREFIX = {"next": "gpu_copy_mtgqa_next_", "l15": "gpu_copy_mtgqa_l15_", "qwen3": "gpu_copy_mtgqa_qwen3_"}
LLAVA_DIR = {"next": "llava_next", "l15": "llava15"}
MAIN, WS = "main_thread", "worker_stream"
FAMILIES = ("fullload", "hyperinfer", "ours")
METHOD_LABEL = {"fullload": "FullLoad", "hyperinfer": "HyperInfer", "ours": "Ours", "impress": "IMPRESS"}
RATIOS = (("ours", "fullload"), ("ours", "hyperinfer"), ("hyperinfer", "fullload"))       # numerator / denominator
RESAMPLES, SEED = 10000, 1234

# ---- fixed by the contract before the measurement
# gate c: |worker_stream - main_thread| / main_thread of the two IMPRESS arms, follow-up TTFT (mean, p50, p95)
IMPRESS_TTFT_LIMIT = {"gate": {"mean": 0.045, "p50": 0.045, "p95": 0.10}, "dev": {"mean": 0.025, "p50": 0.025, "p95": 0.09}}
LABEL_LIMIT = 0.05              # "유지": every ratio change within +-5 % and the order of the three methods unchanged
SHOW = 20


def model_of(run):
    name = Path(run).name
    for m in MODELS:
        if name.startswith(RUN_PREFIX[m]):
            return m
    raise ValueError(f"not a gpu_copy run: {name}")


def sha(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_gz(path):
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_config(run):
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = sha(run / "config.json")
    return config


def roles_of(run, config=None):
    """family -> {"main_thread": arm, "worker_stream": arm, "repeat": arm, "nan": arm, ...} of this run."""
    config = config or load_config(run)
    model = model_of(run)
    return config["methods"]["roles"] if model == "qwen3" else config["models"][model]["roles"]


def specs_of(run, config=None):
    config = config or load_config(run)
    model = model_of(run)
    return config["methods"]["arms"] if model == "qwen3" else config["models"][model]["gpu_copy_arms"]


def phase_complete(run, phase):
    run = Path(run)
    model = model_of(run)
    if model == "qwen3":
        return (run / f"{phase}_complete.json").exists()
    p = run / LLAVA_DIR[model] / f"{phase}_execution_complete.json"
    return p.exists() and json.loads(p.read_text()).get("status") == "PASS"


# ------------------------------------------------------------------ records
HYPER_KEYS = ("prefetched_bytes", "wasted_bytes", "sync_bytes", "hit_tokens", "used_tokens_after_layer0", "prefetched_tokens",
              "probe_wait_ms", "inflight_wait_ms", "sync_wait_ms", "sync_read_ms", "gpu_load_ms", "select_ms", "probe_sync_ms",
              "jobs", "jobs_exhausted", "jobs_stopped", "reads_done_after_stop", "late_starts", "predicted_chunks")


def _hyper(h, layers):
    if not h or h.get("kv_prefetch") == "off":
        return None
    out = {k: h.get(k) for k in HYPER_KEYS}
    out["prefetched_reads"] = int(sum(layers["k_done"]) + sum(layers["v_done"]))
    out["fallback_layers"] = int(sum(bool(x) for x in layers["fallback"]))
    out["layers"] = len(layers["fallback"])
    return out


def _llava(r):
    res = r["result"]
    hit = r["turn_id"] > 1
    io = (res.get("io") or {}).get("per_kind", {}) if hit else {}
    h = res.get("hyperinfer")
    g = res.get("unread_row_guard")
    guard = None
    if g is not None:
        guard = {"clean": bool(g["all_outputs_finite"] and g["used_equals_selection"] and g["used_rows_all_read"]), "raw": g}
    trace = res.get("os_read_trace") if hit else None
    return {"image": r["image_id"], "dialog": r["dialog_id"], "turn": int(r["turn_id"]), "method": r["method_id"],
            "tokens": list(r["generated_token_ids"]), "em": float(r["score"]), "ttft": float(r["ttft_ms"]),
            "bytes": int(r["ssd_read_bytes"]), "calls": int(r["ssd_preads"]),
            "kinds": {k: [int(v["bytes"]), int(v["preads"])] for k, v in io.items()},
            "digest": res.get("selection_digest"), "hyper": _hyper(h, h["layers"]) if h and "layers" in h else None,
            "hook_ms": res.get("hook_ms"), "blocked_ms": r.get("read_blocked_ms"),
            "gpu_copy": res.get("gpu_copy"), "gpu": res.get("gpu_copy_stats"), "arm": res.get("gpu_copy_arm"),
            "prepare_ms": res.get("gpu_copy_prepare_ms"), "peak_alloc": res.get("peak_gpu_allocated_bytes"),
            "peak_reserved": res.get("peak_gpu_reserved_bytes"),
            "trace": [[c[0], c[1], int(c[2]), int(c[3]), int(c[4]), int(c[6])] for c in trace] if trace is not None else None,
            "guard": guard, "position": r.get("method_order_position"), "at": r.get("completed_at_unix"),
            "prefill_ms": res.get("prefill_ms")}


def _qwen3(r):
    hit = r["turn"] > 1
    io = r.get("io_per_kind") or {} if hit else {}
    g = r.get("unread_guard")
    guard = None
    if g is not None:
        if "unread_rows_used" in g:        # HyperInfer
            guard = {"clean": g["unread_rows_used"] == 0 and not g["non_finite_layers"], "raw": g}
        else:                              # Ours, layer order
            guard = {"clean": not g["layers_used_before_read"] and not g["non_finite_layers"], "raw": g}
    return {"image": r["image_id"], "dialog": r["dialog_id"], "turn": int(r["turn"]), "method": r["method"],
            "tokens": list(r["generated_token_ids"]), "em": float(r["em"]), "ttft": float(r["ttft_ms"]),
            "bytes": int(r.get("ssd_read_bytes", 0)) if hit else 0, "calls": int(r.get("read_calls", 0)) if hit else 0,
            "kinds": {k: [int(v["bytes"]), int(v["preads"])] for k, v in io.items()},
            "digest": r.get("selection_digest"),
            "hyper": _hyper(r.get("hyperinfer"), r["hyperinfer_layers"]) if r.get("hyperinfer_layers") else None,
            "hook_ms": r.get("hook_ms"), "blocked_ms": r.get("read_blocked_ms"),
            "gpu_copy": r.get("gpu_copy"), "gpu": r.get("gpu_copy_stats"), "arm": r.get("gpu_copy_arm"),
            "prepare_ms": r.get("gpu_copy_prepare_ms"), "peak_alloc": r.get("peak_gpu_allocated_bytes"),
            "peak_reserved": r.get("peak_gpu_reserved_bytes"), "trace": None, "guard": guard, "position": r.get("position"),
            "at": r.get("completed_at_unix"), "prefill_ms": (r.get("timing_ms") or {}).get("prefill"),
            "hook_copy": r.get("hook_copy")}


def load_phase(run, phase):
    """-> (records keyed (method, dialog, turn), commits keyed image).  Committed images only."""
    run = Path(run)
    model = model_of(run)
    recs, commits = {}, {}
    if model == "qwen3":
        for cp in sorted((run / phase / "images").glob("*/COMMITTED.json")):
            commits[cp.parent.name] = json.loads(cp.read_text())
            for r in read_gz(cp.parent / "raw.jsonl.gz"):
                x = _qwen3(r)
                recs[(x["method"], x["dialog"], x["turn"])] = x
    else:
        for cp in sorted((run / LLAVA_DIR[model] / phase / "images").glob("*/COMMITTED.json")):
            commit = json.loads(cp.read_text())
            commits[cp.parent.name] = commit
            for r in read_gz(cp.parent / commit["attempt_id"] / "raw.jsonl.gz"):
                x = _llava(r)
                recs[(x["method"], x["dialog"], x["turn"])] = x
    return recs, commits


def followups(recs, method):
    """Follow-up (turn 2, 3) records of an arm, in a fixed order."""
    return [recs[k] for k in sorted(k for k in recs if k[0] == method and k[2] > 1)]


# ----------------------------------------------------------------- numbers
def pct(values, q):
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def summary(values):
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()), "p50": pct(v, 50), "p95": pct(v, 95)}


def image_sums(recs, method, key="ttft"):
    """image -> (sum of the follow-up values, number of follow-up requests)."""
    out = {}
    for r in followups(recs, method):
        s = out.setdefault(r["image"], [0.0, 0])
        s[0] += float(r[key])
        s[1] += 1
    return out


def _draws(n_images):
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n_images, size=(RESAMPLES, n_images))


def _ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def boot_diff(recs, a, b, key="ttft"):
    """mean(b) - mean(a) over follow-up requests, images resampled (the same images for both arms)."""
    A, B = image_sums(recs, a, key), image_sums(recs, b, key)
    images = sorted(A)
    assert images == sorted(B) and all(A[i][1] == B[i][1] for i in images)
    sa = np.array([A[i][0] for i in images]); sb = np.array([B[i][0] for i in images]); n = np.array([A[i][1] for i in images], dtype=np.float64)
    point = float((sb.sum() - sa.sum()) / n.sum())
    out = {"a": a, "b": b, "images": len(images), "requests": int(n.sum()), "mean_a": float(sa.sum() / n.sum()),
           "mean_b": float(sb.sum() / n.sum()), "diff": point, "relative": float(sb.sum() / sa.sum() - 1.0), "ci95": None, "relative_ci95": None}
    if len(images) >= 2:
        idx = _draws(len(images))
        d = (sb[idx].sum(1) - sa[idx].sum(1)) / n[idx].sum(1)
        out["ci95"] = _ci(d)
        out["relative_ci95"] = _ci(sb[idx].sum(1) / sa[idx].sum(1) - 1.0)
    return out


def boot_ratio(recs, num, den, key="ttft"):
    """mean(num) / mean(den) over follow-up requests, images resampled."""
    A, B = image_sums(recs, num, key), image_sums(recs, den, key)
    images = sorted(A)
    assert images == sorted(B)
    sa = np.array([A[i][0] for i in images]); sb = np.array([B[i][0] for i in images])
    na = np.array([A[i][1] for i in images], dtype=np.float64); nb = np.array([B[i][1] for i in images], dtype=np.float64)
    out = {"num": num, "den": den, "ratio": float((sa.sum() / na.sum()) / (sb.sum() / nb.sum())), "ci95": None}
    if len(images) >= 2:
        idx = _draws(len(images))
        out["ci95"] = _ci((sa[idx].sum(1) / na[idx].sum(1)) / (sb[idx].sum(1) / nb[idx].sum(1)))
    return out


def boot_ratio_change(recs, num_main, den_main, num_ws, den_ws, key="ttft"):
    """(mean(num_ws) / mean(den_ws)) / (mean(num_main) / mean(den_main)) - 1, images resampled."""
    S = [image_sums(recs, m, key) for m in (num_main, den_main, num_ws, den_ws)]
    images = sorted(S[0])
    assert all(sorted(s) == images for s in S)
    v = [np.array([s[i][0] for i in images]) for s in S]
    n = [np.array([s[i][1] for i in images], dtype=np.float64) for s in S]
    mean = [x.sum() / c.sum() for x, c in zip(v, n)]
    main, ws = mean[0] / mean[1], mean[2] / mean[3]
    out = {"main_thread": float(main), "worker_stream": float(ws), "change": float(ws / main - 1.0), "ci95": None}
    if len(images) >= 2:
        idx = _draws(len(images))
        m = [x[idx].sum(1) / c[idx].sum(1) for x, c in zip(v, n)]
        out["ci95"] = _ci((m[2] / m[3]) / (m[0] / m[1]) - 1.0)
    return out


def order_of(means):
    """Method names from the smallest mean follow-up TTFT to the largest."""
    return [k for k, _ in sorted(means.items(), key=lambda kv: kv[1])]


def label(recs, roles):
    """The contract's label for one model: "유지" if every ratio change is within +-5 % and the order of the three
    methods' mean follow-up TTFT is the same under both rules, else "변함".  Not a verdict."""
    means = {rule: {f: summary([r["ttft"] for r in followups(recs, roles[f][rule])])["mean"] for f in FAMILIES} for rule in (MAIN, WS)}
    ratios = []
    for num, den in RATIOS:
        c = boot_ratio_change(recs, roles[num][MAIN], roles[den][MAIN], roles[num][WS], roles[den][WS])
        ratios.append(dict(c, name=f"{METHOD_LABEL[num]}/{METHOD_LABEL[den]}", within=abs(c["change"]) <= LABEL_LIMIT))
    orders = {rule: order_of(means[rule]) for rule in (MAIN, WS)}
    same = orders[MAIN] == orders[WS]
    return {"means": means, "ratios": ratios, "order": orders, "order_same": same, "limit": LABEL_LIMIT,
            "label": "유지" if same and all(r["within"] for r in ratios) else "변함"}
