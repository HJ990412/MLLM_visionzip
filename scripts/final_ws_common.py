#!/usr/bin/env python3
"""Shared by the gate checks and the reports of the re-measurement in the final configuration
(``gpu_copy="worker_stream"``, every dtype conversion on the GPU; contracts docs/final_ws_*_contract.md):
one record format, the readers of the committed rows of this run and of the earlier main runs, and the
cluster bootstrap (image for MT-GQA / MT-VQA, conversation for ConvBench).

Nothing here loads a model or touches the GPU.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("ReComp", "FullLoad", "HyperInfer", "Ours")          # table order of the reports
MEASURED = ("FullLoad", "HyperInfer", "Ours")                   # measured in this work; ReComp is the earlier record
FAMILY_OF = {"FullLoad": "fullload", "HyperInfer": "hyperinfer", "Ours": "ours", "ReComp": "recompute"}
QUALITY_PAIRS = (("Ours", "HyperInfer"), ("Ours", "FullLoad"), ("Ours", "ReComp"), ("HyperInfer", "FullLoad"))      # a - b
RATIO_PAIRS = (("Ours", "FullLoad"), ("Ours", "HyperInfer"), ("Ours", "ReComp"), ("HyperInfer", "FullLoad"))        # a / b
RESAMPLES, SEED, BATCH = 10000, 1234, 200
SHOW = 20
MAIN_THREAD, WORKER_STREAM = "main_thread", "worker_stream"
PY_RUN = "/home/dblab/anaconda3/envs/mllm_ft/bin/python"
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


def utc_day(ts):
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def days(stamps):
    a, b = utc_day(min(stamps)), utc_day(max(stamps))
    return a if a == b else f"{a} – {b[5:]}"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, doc, replace=True):
    path = Path(path)
    if path.exists() and not replace:
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    return doc


def read_json(path, default=None):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else default


def read_rows(path):
    """A journal of rows: raw.jsonl.gz (committed images are archived) or raw.jsonl."""
    path = Path(path)
    gz = path if path.suffix == ".gz" else path.with_name(path.name + ".gz")
    if gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


# ------------------------------------------------------------------ records
HYPER_KEYS = ("prefetched_bytes", "wasted_bytes", "sync_bytes", "hit_tokens", "used_tokens_after_layer0", "prefetched_tokens",
              "probe_wait_ms", "inflight_wait_ms", "sync_wait_ms", "sync_read_ms", "gpu_load_ms", "select_ms", "probe_sync_ms",
              "jobs", "jobs_exhausted", "jobs_stopped", "reads_done_after_stop", "late_starts", "predicted_chunks")


def hyper_of(h):
    if not h or h.get("kv_prefetch") == "off" or "layers" not in h:
        return None
    layers = h["layers"]
    out = {k: h.get(k) for k in HYPER_KEYS}
    out["prefetched_reads"] = int(sum(layers["k_done"]) + sum(layers["v_done"]))
    out["fallback_layers"] = int(sum(bool(x) for x in layers["fallback"]))
    out["layers"] = len(layers["fallback"])
    return out


def guard_of(g):
    if g is None:
        return None
    return {"clean": bool(g["all_outputs_finite"] and g["used_equals_selection"] and g["used_rows_all_read"]), "raw": g}


def record(r, cluster=None):
    """One request of the image-major harnesses (MT-GQA, MT-VQA) in the format the checks and reports use."""
    res = r["result"]
    hit = bool(res.get("io"))
    io = (res.get("io") or {}).get("per_kind", {})
    kinds = {k: [int(v["bytes"]), int(v["preads"])] for k, v in io.items()}
    h = hyper_of(res.get("hyperinfer"))
    kv = kinds.get("k", [0, 0])[0] + kinds.get("v", [0, 0])[0]
    return {"cluster": cluster or r["image_id"], "image": r["image_id"], "dialog": r["dialog_id"], "turn": int(r["turn_id"]), "method": r["method_id"],
            "tokens": list(r["generated_token_ids"]), "score": float(r["score"]), "ttft": float(r["ttft_ms"]), "prediction": r.get("prediction"),
            "bytes": int(r["ssd_read_bytes"]), "calls": int(r["ssd_preads"]), "kinds": kinds, "stored": hit,
            "probe_io": kinds.get("probe", [0, 0]), "needed_kv_bytes": kv - (h["wasted_bytes"] if h else 0),
            "digest": (res.get("selection_digest") or {}).get("all_layers"), "hyper": h,
            "fallback_rate": res.get("fallback_rate"), "mean_jaccard": res.get("mean_jaccard"),
            "hook_ms": res.get("hook_ms"), "prefill_ms": res.get("prefill_ms"), "blocked_ms": r.get("read_blocked_ms"),
            "gpu_copy": res.get("gpu_copy"), "gpu": res.get("gpu_copy_stats"), "arm": res.get("gpu_copy_arm"),
            "prepare_ms": res.get("gpu_copy_prepare_ms"), "peak_alloc": res.get("peak_gpu_allocated_bytes"),
            "guard": guard_of(res.get("unread_row_guard")), "position": r.get("method_order_position"), "at": r.get("completed_at_unix"),
            "N": r.get("N_content")}


def committed(base, phase, images=None, methods=None, convert=record):
    """({(method, dialog, turn): record}, {image: commit}) of the committed images of a phase of an image-major run."""
    recs, commits = {}, {}
    for cp in sorted((Path(base) / phase / "images").glob("*/COMMITTED.json")):
        if images is not None and cp.parent.name not in images:
            continue
        commit = json.loads(cp.read_text())
        commits[cp.parent.name] = commit
        rows = read_rows(cp.parent / commit["attempt_id"] / "raw.jsonl")
        assert len(rows) == commit["requests"], cp
        for r in rows:
            if methods is None or r["method_id"] in methods:
                x = convert(r)
                recs[(x["method"], x["dialog"], x["turn"])] = x
    return recs, commits


def of_method(recs, method):
    """{(dialog, turn): record} of one arm."""
    return {(d, t): r for (m, d, t), r in recs.items() if m == method}


def restarts(sub, phase):
    """How often a phase was started, and the recorded interruptions."""
    sub = Path(sub)
    starts = sorted(p.name for p in sub.glob(f"{phase}_start_*.json"))
    stops = []
    for p in sorted(sub.glob(f"interruption_{phase}_*.json")):
        d = json.loads(p.read_text())
        stops.append({"file": p.name, "error": d.get("error", "")[:300], "at_utc": utc(d["at_unix"]) if d.get("at_unix") else None})
    return {"process_starts": len(starts), "restarts": max(0, len(starts) - 1), "interruptions": stops}


# ----------------------------------------------------------------- numbers
def summary(values):
    v = np.asarray(values, dtype=np.float64)
    return {"n": int(v.size), "mean": float(v.mean()), "p50": float(np.percentile(v, 50)), "p95": float(np.percentile(v, 95))}


def followups(cells):
    """Follow-up (turn >= 2) records of {(dialog, turn): record}, in a fixed order."""
    return [cells[k] for k in sorted(cells) if k[1] > 1]


def arm_summary(cells, scale=100.0):
    fu = followups(cells)
    t = summary([c["ttft"] for c in fu])
    out = {"requests": len(fu), "quality": float(scale * np.mean([c["score"] for c in fu])),
           "ttft_mean_ms": t["mean"], "ttft_p50_ms": t["p50"], "ttft_p95_ms": t["p95"],
           "ssd_mb_per_followup": float(np.mean([c["bytes"] for c in fu]) / 1e6), "read_calls_per_followup": float(np.mean([c["calls"] for c in fu])),
           "quality_by_turn": {str(t_): float(scale * np.mean([c["score"] for k, c in cells.items() if k[1] == t_]))
                               for t_ in sorted({k[1] for k in cells})},
           "turn1_ttft_mean_ms": float(np.mean([c["ttft"] for k, c in cells.items() if k[1] == 1])) if any(k[1] == 1 for k in cells) else None}
    stamps = [c["at"] for c in cells.values() if c.get("at")]
    out["measured_utc"] = days(stamps) if stamps else None
    return out


def _sums(cells, key, keys):
    """cluster -> [sum of the values, count] over the given (dialog, turn) keys."""
    out = {}
    for k in keys:
        c = cells[k]
        s = out.setdefault(c["cluster"], [0.0, 0])
        s[0] += float(c[key])
        s[1] += 1
    return out


def _resample(n, fn):
    """fn(index matrix) -> samples, over RESAMPLES cluster resamples drawn in batches (one generator, fixed seed)."""
    rng = np.random.default_rng(SEED)
    parts, left = [], RESAMPLES
    while left:
        b = min(BATCH, left)
        parts.append(fn(rng.integers(0, n, size=(b, n))))
        left -= b
    return np.concatenate(parts)


def _ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def paired(a, b, key="ttft", scale=1.0, keys=None):
    """mean(a) - mean(b) and mean(a) / mean(b) over the follow-up requests both arms have, clusters resampled."""
    if keys is None:
        keys = sorted(k for k in a if k[1] > 1 and k in b)
    A, B = _sums(a, key, keys), _sums(b, key, keys)
    clusters = sorted(A)
    assert clusters == sorted(B) and all(A[c][1] == B[c][1] for c in clusters)
    sa = np.array([A[c][0] for c in clusters]) * scale
    sb = np.array([B[c][0] for c in clusters]) * scale
    n = np.array([A[c][1] for c in clusters], dtype=np.float64)
    out = {"clusters": len(clusters), "requests": int(n.sum()), "mean_a": float(sa.sum() / n.sum()), "mean_b": float(sb.sum() / n.sum()),
           "diff": float((sa.sum() - sb.sum()) / n.sum()), "diff_ci95": None,
           "ratio": float(sa.sum() / sb.sum()) if sb.sum() else None, "ratio_ci95": None}
    if len(clusters) >= 2:
        out["diff_ci95"] = _ci(_resample(len(clusters), lambda i: (sa[i].sum(1) - sb[i].sum(1)) / n[i].sum(1)))
        if sb.sum():
            out["ratio_ci95"] = _ci(_resample(len(clusters), lambda i: sa[i].sum(1) / sb[i].sum(1)))
    return out


def compare(a, b, fields=("tokens",), turns=(1, 2, 3), followup_fields=()):
    """Requests of arm a against the same requests of arm b ({(dialog, turn): record}).  ``followup_fields`` are
    compared on turns >= 2 only."""
    keys = sorted(k for k in a if k[1] in turns)
    bad, missing = [], 0
    for k in keys:
        if k not in b:
            missing += 1
            continue
        ra, rb = a[k], b[k]
        diff = [f for f in fields if ra.get(f) != rb.get(f)]
        if k[1] > 1:
            diff += [f for f in followup_fields if ra.get(f) != rb.get(f)]
        if diff:
            bad.append({"dialog_id": k[0], "turn": k[1], "differs": diff})
    return {"fields": list(fields) + [f + " (follow-up)" for f in followup_fields], "requests": len(keys), "missing_in_b": missing,
            "mismatch_count": len(bad), "mismatches": bad[:SHOW], "status": "PASS" if keys and not bad and not missing else "FAIL"}


def token_mismatches(a, b):
    """Counts of requests whose generated tokens differ from the earlier record, by turn."""
    by_turn, total, n = {}, 0, 0
    examples = []
    for k in sorted(a):
        if k not in b:
            continue
        n += 1
        if a[k]["tokens"] != b[k]["tokens"]:
            total += 1
            by_turn[str(k[1])] = by_turn.get(str(k[1]), 0) + 1
            if len(examples) < SHOW:
                examples.append({"dialog_id": k[0], "turn": k[1], "this_run": a[k].get("prediction"), "earlier": b[k].get("prediction")})
    return {"requests": n, "mismatches": total, "by_turn": by_turn, "examples": examples,
            "score_changed": int(sum(1 for k in a if k in b and a[k]["score"] != b[k]["score"]))}


def hyper_summary(cells):
    """HyperInfer numbers of the report, over the follow-up requests."""
    fu = [c for c in followups(cells) if c.get("hyper")]
    if not fu:
        return None
    used = sum(c["hyper"]["used_tokens_after_layer0"] for c in fu)
    mean = lambda f: float(np.mean([f(c) for c in fu]))      # noqa: E731
    return {"requests": len(fu),
            "fallback_rate": float(sum(c["hyper"]["fallback_layers"] for c in fu) / sum(c["hyper"]["layers"] for c in fu)),
            "mean_jaccard": float(np.mean([c["mean_jaccard"] for c in fu if c.get("mean_jaccard") is not None])),
            "prefetch_fill": float(sum(c["hyper"]["hit_tokens"] for c in fu) / used) if used else None,
            "hook_ms": mean(lambda c: c["hook_ms"]),
            "prefetched_mb": mean(lambda c: c["hyper"]["prefetched_bytes"]) / 1e6, "wasted_mb": mean(lambda c: c["hyper"]["wasted_bytes"]) / 1e6,
            "sync_mb": mean(lambda c: c["hyper"]["sync_bytes"]) / 1e6, "probe_mb": mean(lambda c: c["probe_io"][0]) / 1e6,
            "select_ms": mean(lambda c: c["hyper"]["select_ms"]), "sync_read_ms": mean(lambda c: c["hyper"]["sync_read_ms"]),
            "gpu_load_ms": mean(lambda c: c["hyper"]["gpu_load_ms"]), "sync_wait_ms": mean(lambda c: c["hyper"]["sync_wait_ms"])}


# ------------------------------------------------------------- formatting
def f(x, n=1, sign=False):
    if x is None:
        return "—"
    return f"{x:+,.{n}f}" if sign else f"{x:,.{n}f}"


def ci(point, interval, n=2, sign=True):
    if interval is None:
        return f(point, n, sign)
    return f"{f(point, n, sign)} [{f(interval[0], n, sign)}, {f(interval[1], n, sign)}]"
