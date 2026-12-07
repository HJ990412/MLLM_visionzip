#!/usr/bin/env python3
"""Qwen3-VL-8B-Instruct x MT-GQA: ReComp, FullLoad, HyperInfer, Ours (docs/qwen3_mtgqa_contract.md).

  freeze --run runs/qwen3_mtgqa_<UTC>          manifest, config (source hashes, contract SHA-256)
  phase  --run <run> --phase gate|dev|main [--resume]

Lifecycle of one image (the one of the LLaVA MT-GQA main runs):

  * dialogues of the image in dataset order; inside a dialogue, turn 1 for every arm, then turn 2,
    then turn 3; the arm order rotates with the dialogue's global ordinal;
  * every arm computes turn 1 from pixels.  In the image's first dialogue the first arm of each
    store kind captures the prefix K/V of its own turn-1 forward and writes that store (after the
    request, outside TTFT); the store is read back and compared bit for bit with the forward's K/V;
  * turns 2-3: ReComp from pixels again; the stored arms read their store from a cold page cache
    (dropped before the request, outside the timer) with the arm's own generated history;
  * a small fsync'ed journal line is written before and after every request (as in the LLaVA
    runs), then the image is audited, committed atomically and its stores are deleted.

An interrupted image is redone from its first request; committed images are never redone.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import torch  # noqa: E402


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


STATUS = load_script("_qwen3_status", "llava_next_main_status.py")

SCHEMA = "qwen3-mtgqa-v1"
RUN_PREFIX = "qwen3_mtgqa_"
CONTRACT = ROOT / "docs/qwen3_mtgqa_contract.md"
DATASET = ROOT / "data/mt_gqa/dialogues.json"
SPLIT_SOURCE = ROOT / "runs/mt_gqa_main_v2_20261124T051939Z/manifest.json"       # gate 4 / DEV 40 / main 398 of the LLaVA runs
DRIVER = "scripts/run_qwen3_mtgqa.sh"

RECOMP, FULL, HYPER, OURS = "recomp", "fullload", "hyperinfer", "ours"
IMPRESS, HYPER_OFF, HYPER_NAN, HYPER_REPEAT = "impress", "hyperinfer_off", "hyperinfer_nan", "hyperinfer_repeat"
HYPER_KEEP100, FULL_OFFICIAL, OURS_SYNC, OURS_REPEAT = "hyperinfer_keep100", "fullload_on_impress_store", "ours_sync", "ours_repeat"
MAIN_METHODS = [RECOMP, FULL, HYPER, OURS]
GATE_ONLY = [IMPRESS, HYPER_OFF, HYPER_NAN, HYPER_REPEAT, HYPER_KEEP100, FULL_OFFICIAL, OURS_SYNC, OURS_REPEAT]
PHASE_METHODS = {"gate": MAIN_METHODS + GATE_ONLY, "dev": MAIN_METHODS + GATE_ONLY, "main": MAIN_METHODS}
PHASES = ("gate", "dev", "main")
RASTER, OFFICIAL, PACKED = "raster", "official", "packed"
STORE_OF = {FULL: RASTER, OURS: PACKED, OURS_SYNC: PACKED, OURS_REPEAT: PACKED, HYPER: OFFICIAL, IMPRESS: OFFICIAL,
            HYPER_OFF: OFFICIAL, HYPER_NAN: OFFICIAL, HYPER_REPEAT: OFFICIAL, HYPER_KEEP100: OFFICIAL, FULL_OFFICIAL: OFFICIAL}
LABEL = {RECOMP: "ReComp", FULL: "FullLoad", HYPER: "HyperInfer", OURS: "Ours", IMPRESS: "IMPRESS"}
SOURCES = ["mmimpress/qwen3/__init__.py", "mmimpress/qwen3/runner.py", "mmimpress/qwen3/store.py", "mmimpress/qwen3/serve.py",
           "mmimpress/qwen3/vision.py", "mmimpress/impress_official.py", "mmimpress/hyperinfer.py", "mmimpress/hyperinfer_v2.py",
           "mmimpress/store.py", "mmimpress/readahead.py", "scripts/267_eval_qwen3_mt_gqa.py", "scripts/268_validate_qwen3_mt_gqa.py",
           "scripts/269_report_qwen3_mt_gqa.py", "scripts/llava_next_main_status.py", DRIVER, "tests/test_qwen3_port.py",
           "scripts/266_qwen3_stage0.py", "docs/qwen3_mtgqa_baseline_failures.json", "docs/hyperinfer_port_contract.md"]
MIN_FREE_BYTES = 20 << 30


# ------------------------------------------------------------------ small IO
def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def safe(v):
    if isinstance(v, dict):
        return {str(k): safe(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [safe(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        v = float(v)
    if isinstance(v, float) and not np.isfinite(v):
        return None
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, Path):
        return str(v)
    return v


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_json(path, value, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and not replace:
        raise FileExistsError(path)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(safe(value), f, ensure_ascii=False, allow_nan=False, indent=1)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    sync_dir(path.parent)


def append(path, row):
    """One fsync'ed JSON line."""
    with Path(path).open("a") as f:
        f.write(json.dumps(safe(row), ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
        f.flush()
        os.fsync(f.fileno())


def read_jsonl(path):
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as f:
        return [json.loads(s) for s in f if s.strip()]


def utc(ts=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() if ts is None else ts))


# -------------------------------------------------------------------- scoring
def norm(v):
    return " ".join(w for w in re.sub(r"[^\w\s]", " ", str(v).lower()).split() if w not in {"a", "an", "the"})


def exact_match(prediction, answers):
    return float(any(norm(prediction) == norm(a) for a in answers))


def method_order(methods, ordinal):
    k = ordinal % len(methods)
    return methods[k:] + methods[:k]


# ------------------------------------------------------------------- freeze
def build_manifest():
    data = json.loads(DATASET.read_text())
    split = json.loads(SPLIT_SOURCE.read_text())
    if sha(DATASET) != split["index_sha256"]:
        raise RuntimeError("data/mt_gqa/dialogues.json differs from the file the LLaVA runs used")
    dialogues = data["dialogues"]
    ordinal = {d["dialog_id"]: i for i, d in enumerate(dialogues)}
    by_image = {}
    for d in dialogues:
        by_image.setdefault(d["image_id"], []).append(d["dialog_id"])
    phase_images = {p: list(split["phase_images"][p]) for p in PHASES}
    phase_dialogs = {p: [did for img in phase_images[p] for did in by_image[img]] for p in PHASES}
    for p in PHASES:
        if sorted(phase_dialogs[p]) != sorted(split["phase_dialogue_ids"][p]):
            raise RuntimeError(f"{p}: dialogue set differs from the LLaVA split")
    identity = {}
    for img in phase_images["main"]:
        ref = split["image_identity"][img]
        got = sha(ROOT / ref["image_path"])
        if got != ref["sha256"]:
            raise RuntimeError(f"image {img} changed on disk")
        identity[img] = {"image_path": ref["image_path"], "sha256": got}
    return {"schema_version": SCHEMA, "dataset": data["benchmark_type"], "index_sha256": split["index_sha256"],
            "workload_sha256": split["workload_sha256"], "split_source": str(SPLIT_SOURCE.relative_to(ROOT)),
            "split_source_sha256": sha(SPLIT_SOURCE), "phase_images": phase_images, "phase_dialogue_ids": phase_dialogs,
            "dialogue_ordinal": ordinal, "image_identity": identity,
            "expected_requests": {p: len(phase_dialogs[p]) * 3 * len(PHASE_METHODS[p]) for p in PHASES}}


def freeze(run):
    from mmimpress.qwen3 import runner as R
    from mmimpress.qwen3 import store as S
    from mmimpress import impress_official as io_
    run = Path(run)
    if not run.name.startswith(RUN_PREFIX):
        raise SystemExit(f"run directory must be runs/{RUN_PREFIX}<UTC>")
    if run.exists() and any(run.iterdir()):
        raise SystemExit("run directory already exists")
    run.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    atomic_json(run / "manifest.json", manifest)
    shutil.copyfile(CONTRACT, run / "CONTRACT.md")
    stage0 = sorted((ROOT / "results").glob("qwen3_stage0_*/stage0.json"))
    config = {"schema_version": SCHEMA, "run": run.name, "frozen_at_utc": utc(), "contract": str(CONTRACT.relative_to(ROOT)),
              "contract_sha256": sha(CONTRACT), "manifest_sha256": sha(run / "manifest.json"),
              "source_sha256": {p: sha(ROOT / p) for p in SOURCES},
              "model": {"model_id": R.MODEL_ID, "checkpoint_revision": R.CHECKPOINT_REVISION, "quantization": "NF4 double-quant, compute bfloat16",
                        "attention": "eager", "min_pixels": R.MIN_PIXELS, "max_pixels": R.MAX_PIXELS, "seed": R.SEED,
                        "max_new_tokens": R.MAX_NEW_TOKENS, "decoding": "greedy", "batch": 1,
                        "system_prompt": R.SYSTEM_PROMPT, "answer_instruction": R.ANSWER_INSTRUCTION},
              "methods": {"main": MAIN_METHODS, "gate_only": GATE_ONLY, "store_of": STORE_OF, "labels": LABEL},
              "phases": {p: {"methods": PHASE_METHODS[p], "images": len(manifest["phase_images"][p]),
                             "dialogues": len(manifest["phase_dialogue_ids"][p]), "expected_requests": manifest["expected_requests"][p]}
                         for p in PHASES},
              "selection": {"ours": {"keep_ratio": S.KEEP_RATIO, "k": "ceil(0.25 * N), every layer", "row_order": "original",
                                     "importance": "image-only VisionZip on the Qwen3-VL ViT"},
                            "hyperinfer": {"probe_query_heads": list(S.PROBE_QUERY_HEADS), "keep_ratio": io_.KEEP_RATIO,
                                           "sim_threshold": io_.SIM_THRESHOLD, "chunk_tokens": S.CHUNK_TOKENS,
                                           "public_commit": io_.OFFICIAL_COMMIT}},
              "conditions": {"page_cache": "posix_fadvise(DONTNEED) on every store file before each stored request, outside the timer",
                             "reader": "one background worker thread (host memory only)", "timer": "right before the prompt is assembled -> first output token",
                             "journal": "one fsync'ed line before and after every request"},
              "stage0": str(stage0[-1].relative_to(ROOT)) if stage0 else None,
              "stage0_sha256": sha(stage0[-1]) if stage0 else None}
    atomic_json(run / "config.json", config)
    print(json.dumps({"run": str(run), "contract_sha256": config["contract_sha256"], "config_sha256": sha(run / "config.json"),
                      "expected_requests": manifest["expected_requests"]}, indent=1))


def verify_freeze(run):
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = sha(run / "config.json")
    bad = [p for p, h in config["source_sha256"].items() if sha(ROOT / p) != h]
    if sha(CONTRACT) != config["contract_sha256"] or sha(run / "CONTRACT.md") != config["contract_sha256"]:
        bad.append(str(CONTRACT))
    if sha(run / "manifest.json") != config["manifest_sha256"]:
        bad.append("manifest.json")
    if bad:
        raise RuntimeError("FROZEN_FILES_CHANGED: " + repr(bad))
    return config, json.loads((run / "manifest.json").read_text())


# ------------------------------------------------------------------ runtime
def assert_gpu_exclusive():
    p = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_gpu_memory", "--format=csv,noheader,nounits"],
                       check=True, capture_output=True, text=True)
    other = [s for s in p.stdout.splitlines() if s.strip() and int(s.split(",")[0]) != os.getpid()]
    if other:
        raise RuntimeError("GPU_TIMING_CONTAMINATION: " + repr(other))


class Runtime:
    def __init__(self, run, config, manifest):
        from mmimpress.qwen3 import serve
        from mmimpress.qwen3.runner import Qwen3Runner
        self.run, self.config, self.manifest = run, config, manifest
        self.runner = Qwen3Runner().load()
        self.worker = serve.Worker()
        self.fingerprint = self.runner.fingerprint()
        data = json.loads(DATASET.read_text())["dialogues"]
        self.dialogs = {d["dialog_id"]: d for d in data}
        self.by_image = {}
        for d in data:
            self.by_image.setdefault(d["image_id"], []).append(d)


def bits_equal(a, b):
    return a.shape == b.shape and bool(torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)))


def persist_store(rt, kind, cap, store_dir, image_id):
    """Write the store of ``kind`` from a turn-1 capture, read it back and compare with the forward's K/V."""
    from mmimpress.qwen3 import store as S
    runner = rt.runner
    g = cap["geometry"]
    extra = {"suffix_position_start": g["suffix_position_start"], "image_grid_thw": g["image_grid_thw"],
             "llm_grid_hw": g["llm_grid_hw"], "image_id": image_id, "captured_rows": cap["rows"],
             "captured_suffix_ids_sha256": cap["suffix_ids_sha256"]}
    timing = {}
    t0 = time.perf_counter()
    if kind == RASTER:
        meta = S.write_raster_store(store_dir, cap["layers"], cap["v_start"], cap["n_image"], cap["prefix_ids"],
                                    query_heads=runner.query_heads, extra=extra, timing_out=timing)
    elif kind == OFFICIAL:
        meta = S.write_official_store(store_dir, cap["layers"], cap["v_start"], cap["n_image"], cap["prefix_ids"], cap["prefix_rows"],
                                      cap["order_scores"], query_heads=runner.query_heads, extra=extra, timing_out=timing)
    else:
        meta = S.write_packed_store(store_dir, cap["layers"], cap["v_start"], cap["n_image"], cap["prefix_ids"], cap["scores"],
                                    query_heads=runner.query_heads, extra=extra, timing_out=timing)
    build_ms = (time.perf_counter() - t0) * 1e3
    files = sorted(p for p in Path(store_dir).rglob("*") if p.is_file())
    info = {"kind": kind, "build_ms": build_ms, "write_ms": timing.get("write_ms"), "bytes": sum(p.stat().st_size for p in files),
            "files": len(files), "bytes_visual_kv": meta["bytes_visual_kv"], "bytes_probe_sidecar": meta.get("bytes_probe_sidecar", 0),
            "N_image": cap["n_image"], "capture_clone_ms": cap["clone_ms"],
            "capture_extra_ms": cap.get("score_ms", cap.get("stats_ms"))}
    # ---- read back from disk and compare with this forward's K/V, bit for bit
    v0, n, p = cap["v_start"], cap["n_image"], cap["v_start"] + cap["n_image"] + 1
    ok = True
    if kind == PACKED:
        ctx = S.PackedContext(store_dir, runner.device, runner.model.config)
        ctx.read_all()
        cache, rows = ctx.assemble()
        keep = list(range(v0)) + [v0 + i for i in meta["selected_original_indices"]] + [v0 + n]
        idx = torch.tensor(keep, device=runner.device)
        for li, layer in enumerate(cache.layers):
            ok &= bits_equal(layer.keys, cap["layers"][li][0].index_select(2, idx)) and bits_equal(layer.values, cap["layers"][li][1].index_select(2, idx))
        ctx.close()
        info.update(k_keep=meta["k_keep"], k_expected=S.keep_count(n), k_per_layer_uniform=len(set(meta["k_per_layer"])) == 1,
                    selected_sha256=canonical_hash(meta["selected_original_indices"]), importance_sha256=meta["importance_sha256"],
                    packed_sha256=meta["packed_sha256"], cache_rows=rows)
    else:
        ctx = S.KVContext(store_dir, runner.device, runner.model.config)
        ctx.cache.new_request()
        for li in range(meta["num_layers"]):
            for name in ("k", "v"):
                ctx.cache.write_full(li, name, ctx.reader.read_full(li, name))
        for li in range(meta["num_layers"]):
            ref_k, ref_v = cap["layers"][li]
            if kind == OFFICIAL:                         # stored order -> original order
                order = torch.tensor(meta["order"][li], device=runner.device)
                inv = torch.empty_like(order)
                inv[order] = torch.arange(order.numel(), device=runner.device)
                got_k = torch.cat([ctx.cache.k[li][:, :, :v0], ctx.cache.k[li][:, :, v0:].index_select(2, inv)], dim=2)
                got_v = torch.cat([ctx.cache.v[li][:, :, :v0], ctx.cache.v[li][:, :, v0:].index_select(2, inv)], dim=2)
                keys, rows_ = S.read_probe_block(ctx.reader, li)
                ok &= bits_equal(S.bits_to_bf16(keys)[:, 0].to(runner.device), ref_k[0, 0, v0:p].index_select(0, order))
                ok &= bool(torch.equal(rows_, cap["prefix_rows"][li][:, order.cpu()]))
            else:
                got_k, got_v = ctx.cache.k[li], ctx.cache.v[li]
            ok &= bits_equal(got_k, ref_k) and bits_equal(got_v, ref_v)
        ctx.close()
    info["readback_bit_equal_to_forward"] = bool(ok)
    return meta, info


def packed_rows_equal_raster(packed_dir, raster_dir, pmeta, rmeta):
    """Ours' stored K/V rows == the FullLoad store's rows of the same tokens (files compared)."""
    L, _, H, R, hd = pmeta["packed_shape"]
    packed = np.fromfile(Path(packed_dir) / "kv_packed.bin", dtype=np.uint16).reshape(L, 2, H, R, hd)
    sel = list(pmeta["selected_original_indices"]) + [int(pmeta["n_spatial"])]
    vn = int(rmeta["v_token_num"])
    ok = pmeta["prefix_input_ids"] == rmeta["prefix_input_ids"]
    for li in range(L):
        for ki, name in enumerate(("k", "v")):
            block = np.fromfile(Path(raster_dir) / f"layer_{li:02d}" / f"{name}.bin", dtype=np.uint16).reshape(vn, H, hd)
            ok = ok and bool(np.array_equal(packed[li, ki], block[sel].transpose(1, 0, 2)))
    return bool(ok)


def stored_request(rt, method, ctx, factory):
    from mmimpress.qwen3 import serve
    runner, worker = rt.runner, rt.worker
    if method in (FULL, FULL_OFFICIAL):
        return serve.request_fullload(runner, ctx, factory, worker=worker)
    if method in (OURS, OURS_REPEAT):
        return serve.request_ours(runner, ctx, factory, worker=worker)
    if method == OURS_SYNC:
        return serve.request_ours(runner, ctx, factory, worker=None)
    if method == IMPRESS:
        return serve.request_hyperinfer(runner, ctx, factory, worker=worker, kv_prefetch="off", impl="impress")
    if method == HYPER_OFF:
        return serve.request_hyperinfer(runner, ctx, factory, worker=worker, kv_prefetch="off")
    if method in (HYPER, HYPER_REPEAT):
        return serve.request_hyperinfer(runner, ctx, factory, worker=worker, kv_prefetch="async")
    if method == HYPER_NAN:
        return serve.request_hyperinfer(runner, ctx, factory, worker=worker, kv_prefetch="async", debug_unread_nan=True)
    if method == HYPER_KEEP100:
        return serve.request_hyperinfer(runner, ctx, factory, worker=worker, kv_prefetch="async", ratio=1.0)
    raise ValueError(method)


KEEP_FIELDS = ("ttft_ms", "request_e2e_ms", "timing_ms", "vision_forward_count", "input_token_count", "N_image", "ssd_read_bytes",
               "read_calls", "read_blocked_ms", "hook_ms", "packed_read_ms", "assemble_call_ms", "k_keep", "cache_rows", "async_read",
               "kv_prefetch", "selector_impl", "official_params", "n_score_rows", "layer_sim", "layer_fallback", "layer_k_chunks",
               "chunks_per_layer", "kept_image_tokens_per_layer", "selection_digest", "unread_guard", "mean_jaccard", "fallback_rate",
               "fallback_layers", "probe_read_ms", "prefetch_wait_ms", "hyperinfer", "hyperinfer_layers", "hyperinfer_read_ms",
               "conditioned_files", "store_kind", "request_started_at_s", "first_token_at_s", "request_finished_at_s")


def make_row(rt, phase, dialog, turn, method, ordinal, order, res, history, capture, index):
    q = dialog["turns"][turn - 1]
    row = {"schema": SCHEMA, "run": rt.run.name, "phase": phase, "image_id": dialog["image_id"], "dialog_id": dialog["dialog_id"],
           "ordinal": ordinal, "turn": turn, "method": method, "method_order": order, "position": order.index(method),
           "question_id": q["question_id"], "question": q["question"], "answers": q["answers"], "prediction": res["answer"],
           "em": exact_match(res["answer"], q["answers"]), "generated_token_ids": res["generated_token_ids"],
           "history": [[a, b] for a, b in history], "prompt_sha256": hashlib.sha256(res["prompt"].encode()).hexdigest(),
           "prompt_ids_sha256": hashlib.sha256(str(res["prompt_ids_collapsed"]).encode()).hexdigest(),
           "from_pixels": turn == 1 or method == RECOMP, "capture": capture, "request_index": index,
           "completed_at_unix": time.time(), "process_id": os.getpid()}
    for k in KEEP_FIELDS:
        if k in res:
            row[k] = res[k]
    io = res.get("io")
    if io is not None:
        row["io_per_kind"] = {k: {"bytes": int(v["bytes"]), "preads": int(v["preads"]), "ms": float(v["seconds"]) * 1e3}
                              for k, v in io["per_kind"].items()}
        row["io_ms"] = float(io["ms"])
    return row


def audit_image(rows, dialogs, methods):
    """Completeness and consistency of one image's rows.  Returns (failures, facts)."""
    fail = []
    seen = {}
    for r in rows:
        key = (r["dialog_id"], r["turn"], r["method"])
        if key in seen:
            fail.append(["duplicate", key])
        seen[key] = r
    t1_same = True
    for d in dialogs:
        for turn in (1, 2, 3):
            for m in methods:
                r = seen.get((d["dialog_id"], turn, m))
                if r is None:
                    fail.append(["missing", [d["dialog_id"], turn, m]])
                    continue
                want = [[d["turns"][i]["question"], seen[(d["dialog_id"], i + 1, m)]["prediction"]] for i in range(turn - 1)
                        if (d["dialog_id"], i + 1, m) in seen]
                if r["history"] != want:
                    fail.append(["history", [d["dialog_id"], turn, m]])
                pixels = turn == 1 or m == RECOMP
                if r["vision_forward_count"] != (1 if pixels else 0):
                    fail.append(["vision_forward_count", [d["dialog_id"], turn, m]])
                if not pixels and (r.get("ssd_read_bytes", 0) <= 0 or r.get("conditioned_files", 0) <= 0):
                    fail.append(["stored_request_without_cold_read", [d["dialog_id"], turn, m]])
                if not r["generated_token_ids"]:
                    fail.append(["no_token", [d["dialog_id"], turn, m]])
        toks = {tuple(seen[(d["dialog_id"], 1, m)]["generated_token_ids"]) for m in methods if (d["dialog_id"], 1, m) in seen}
        t1_same &= len(toks) == 1
    if len(rows) != len(dialogs) * 3 * len(methods):
        fail.append(["row_count", len(rows)])
    return fail, {"t1_tokens_identical_across_arms": bool(t1_same)}


def warmup(rt, image_path, scratch):
    """Unrecorded: one request of every path on a throw-away store, so that the first measured
    image of a process is not the first use of any code path."""
    from mmimpress.qwen3 import store as S
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    runner = rt.runner
    for _ in range(2):
        runner.pixel_request(image_path, lambda: ("What is in the image?", []))
    try:
        for kind in (RASTER, OFFICIAL, PACKED):
            res = runner.pixel_request(image_path, lambda: ("What is in the image?", []), capture=kind)
            persist_store(rt, kind, res["capture"], scratch / kind, "warmup")
            del res
        ctxs = {k: S.open_context(scratch / k, runner.device, runner.model.config) for k in (RASTER, OFFICIAL, PACKED)}
        factory = lambda: ("What color is it?", [("What is in the image?", "object")])      # noqa: E731
        for _ in range(2):
            for method in (FULL, OURS, IMPRESS, HYPER):
                stored_request(rt, method, ctxs[STORE_OF[method]], factory)
        for c in ctxs.values():
            c.close()
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    torch.cuda.synchronize()


def run_image(rt, phase, image_id, tick):
    from mmimpress.qwen3 import store as S
    run, manifest = rt.run, rt.manifest
    methods = PHASE_METHODS[phase]
    dialogs = rt.by_image[image_id]
    art = run / phase / "images" / image_id
    scratch = run / "scratch" / phase / image_id
    if (art / "COMMITTED.json").exists():
        raise FileExistsError("image already committed")
    if art.exists():                                    # an interrupted attempt: kept as evidence, not part of any result
        n = len(list(art.parent.glob(image_id + ".interrupted_*"))) + 1
        os.replace(art, art.parent / f"{image_id}.interrupted_{n:02d}")
    if scratch.exists():
        shutil.rmtree(scratch)
    art.mkdir(parents=True)
    scratch.mkdir(parents=True)
    if shutil.disk_usage(run).free < MIN_FREE_BYTES:
        raise RuntimeError("BLOCKED_STORAGE: less than 20 GiB free")
    image_path = ROOT / manifest["image_identity"][image_id]["image_path"]
    if sha(image_path) != manifest["image_identity"][image_id]["sha256"]:
        raise RuntimeError(f"image {image_id} changed on disk")
    assert_gpu_exclusive()
    kinds = sorted({STORE_OF[m] for m in methods if m in STORE_OF})
    metas, store_info, contexts = {}, {}, {}
    rows, index, started = [], 0, time.time()
    facts = {"ours_rows_equal_fullload_store": None, "ours_question_independent": None}
    recheck = None
    try:
        for di, dialog in enumerate(dialogs):
            ordinal = manifest["dialogue_ordinal"][dialog["dialog_id"]]
            order = method_order(methods, ordinal)
            history = {m: [] for m in methods}
            for turn in (1, 2, 3):
                question = dialog["turns"][turn - 1]["question"]
                for method in order:
                    kind = STORE_OF.get(method)
                    hist = list(history[method])
                    factory = lambda q=question, h=hist: (q, list(h))      # noqa: E731
                    append(art / "journal.jsonl", {"event": "STARTED", "dialog_id": dialog["dialog_id"], "turn": turn, "method": method,
                                                   "request_index": index, "at_unix": time.time()})
                    capture = None
                    if turn == 1 or method == RECOMP:
                        if di == 0 and turn == 1 and kind is not None and kind not in metas:
                            capture = kind
                        again = phase != "main" and method == OURS and di == 1 and turn == 1
                        res = rt.runner.pixel_request(image_path, factory, capture=capture or (PACKED if again else None))
                        cap = res.pop("capture")
                        if capture is not None:
                            metas[kind], store_info[kind] = persist_store(rt, kind, cap, scratch / kind, image_id)
                            store_info[kind]["captured_by"] = {"dialog_id": dialog["dialog_id"], "method": method, "request_index": index}
                        elif again:                              # gate / DEV: the selection of another dialogue's turn 1
                            sel = S.select_original_order(cap["scores"])
                            recheck = {"dialog_id": dialog["dialog_id"],
                                       "same_selection": sel == metas[PACKED]["selected_original_indices"],
                                       "same_importance_bits": hashlib.sha256(cap["scores"].numpy().astype("<f4").tobytes()).hexdigest()
                                       == metas[PACKED]["importance_sha256"],
                                       "question_differs": question != dialogs[0]["turns"][0]["question"]}
                            capture = "recheck"
                        del cap
                    else:
                        if kind not in contexts:
                            contexts[kind] = S.open_context(scratch / kind, rt.runner.device, rt.runner.model.config)
                        res = stored_request(rt, method, contexts[kind], factory)
                    row = make_row(rt, phase, dialog, turn, method, ordinal, order, res, hist, capture, index)
                    append(art / "raw.jsonl", row)
                    rows.append(row)
                    history[method].append((question, res["answer"]))
                    index += 1
                    del res
                if di == 0 and turn == 1:
                    if set(metas) != set(kinds):
                        raise AssertionError("a store kind was not captured in the first dialogue")
                    for kind in kinds:
                        if metas[kind]["prefix_input_ids"] != metas[kinds[0]]["prefix_input_ids"]:
                            raise AssertionError("stores of one image have different prefixes")
                    if PACKED in metas and RASTER in metas:
                        facts["ours_rows_equal_fullload_store"] = packed_rows_equal_raster(scratch / PACKED, scratch / RASTER,
                                                                                         metas[PACKED], metas[RASTER])
            tick(len(rows))
        assert_gpu_exclusive()
        for ctx in contexts.values():
            ctx.close()
        contexts.clear()
        facts["ours_question_independent"] = recheck
        fail, audit = audit_image(rows, dialogs, methods)
        if fail:
            raise RuntimeError("IMAGE_AUDIT_FAIL: " + repr(fail[:10]))
        if read_jsonl(art / "raw.jsonl") != [json.loads(json.dumps(safe(r), allow_nan=False)) for r in rows]:
            raise RuntimeError("IMAGE_AUDIT_FAIL: journal differs from the rows in memory")
        raw_sha = sha(art / "raw.jsonl")
        with open(art / "raw.jsonl", "rb") as src, gzip.open(art / "raw.jsonl.gz.tmp", "wb", compresslevel=6) as dst:
            shutil.copyfileobj(src, dst)
        with gzip.open(art / "raw.jsonl.gz.tmp", "rb") as f:
            h = hashlib.sha256()
            for block in iter(lambda: f.read(8 << 20), b""):
                h.update(block)
        if h.hexdigest() != raw_sha:
            raise RuntimeError("archive check failed")
        with open(art / "raw.jsonl.gz.tmp", "rb") as f:
            os.fsync(f.fileno())
        os.replace(art / "raw.jsonl.gz.tmp", art / "raw.jsonl.gz")
        commit = {"status": "COMMITTED", "image_id": image_id, "phase": phase, "requests": len(rows), "dialogues": len(dialogs),
                  "raw_sha256": raw_sha, "raw_gz_sha256": sha(art / "raw.jsonl.gz"), "config_sha256": rt.config["_file_sha256"],
                  "N_image": int(metas[kinds[0]]["n_spatial"]), "stores": store_info, **audit, **facts,
                  "image_seconds": time.time() - started, "committed_at_unix": time.time(), "process_id": os.getpid()}
        atomic_json(art / "COMMITTED.json", commit)
        (art / "raw.jsonl").unlink()
        (art / "journal.jsonl").unlink()
    except BaseException as exc:
        atomic_json(art / "failure.json", {"error": repr(exc), "traceback": traceback.format_exc(), "rows": len(rows), "at_utc": utc()},
                    replace=True)
        raise
    finally:
        for ctx in contexts.values():
            ctx.close()
        shutil.rmtree(scratch, ignore_errors=True)
    return len(rows)


def committed(run, phase):
    out = {}
    for p in sorted((run / phase / "images").glob("*/COMMITTED.json")):
        out[p.parent.name] = json.loads(p.read_text())
    return out


def run_phase(run, phase, resume):
    run = Path(run).resolve()
    config, manifest = verify_freeze(run)
    done_marker = run / f"{phase}_complete.json"
    if done_marker.exists():
        print(f"{phase}: already complete")
        return
    images = manifest["phase_images"][phase]
    have = committed(run, phase)
    if (run / phase).exists() and any((run / phase).iterdir()) and not resume:
        raise SystemExit(f"{phase} has data; pass --resume")
    expected = manifest["expected_requests"][phase]
    done_requests = sum(c["requests"] for c in have.values())
    assert_gpu_exclusive()
    rt = Runtime(run, config, manifest)
    rt.config = config
    atomic_json(run / phase / f"start_{utc().replace(':', '').replace('-', '')}.json",
                {"phase": phase, "resume": bool(resume), "committed_images": len(have), "fingerprint": rt.fingerprint,
                 "process_id": os.getpid(), "boot_id": STATUS.boot_id(), "at_utc": utc()})
    STATUS.ssd_sample(run, f"{phase}_start")
    todo = [i for i in images if i not in have]
    if todo:
        warmup(rt, ROOT / manifest["image_identity"][todo[0]]["image_path"], run / "scratch" / "_warmup")
    t_start, n_start = time.time(), done_requests
    state = {"image": None, "base": done_requests}

    def tick(n_image_rows):
        now = time.time()
        n = state["base"] + n_image_rows
        rate = (now - t_start) / max(1, n - n_start)
        counter = STATUS.ssd_counter(run, phase)
        temp = STATUS.ssd_temperature()
        STATUS.update(run, stage=f"{phase}_phase", phase=phase, phase_completed_requests=n, phase_expected_requests=expected,
                      phase_images_committed=len(have), phase_images=len(images), current_image=state["image"],
                      seconds_per_request_this_process=rate, phase_eta_utc=utc(now + rate * (expected - n)),
                      ssd_written_bytes=counter.get("written_bytes"), ssd_written_gb=round(counter.get("written_bytes", 0) / 1e9, 3),
                      ssd_written_note="device-wide kernel counter since the run's first sample (all processes); not NAND writes",
                      ssd_temperature_c=temp["composite_c"], free_gib=round(shutil.disk_usage(run).free / 2 ** 30, 1),
                      process_id=os.getpid(), last_error=None)

    for image_id in todo:
        state["image"] = image_id
        n = run_image(rt, phase, image_id, tick)
        state["base"] += n
        have[image_id] = json.loads((run / phase / "images" / image_id / "COMMITTED.json").read_text())
        tick(0)
        STATUS.ssd_sample(run, f"{phase}_image", image_id=image_id, requests=state["base"])
    total = sum(c["requests"] for c in have.values())
    if len(have) != len(images) or total != expected:
        raise RuntimeError(f"{phase}: {len(have)}/{len(images)} images, {total}/{expected} requests")
    rt.worker.close()
    atomic_json(done_marker, {"phase": phase, "images": len(have), "requests": total, "config_sha256": config["_file_sha256"],
                              "finished_at_utc": utc(), "seconds_per_request_this_process": (time.time() - t_start) / max(1, total - n_start),
                              "requests_this_process": total - n_start})
    STATUS.ssd_sample(run, f"{phase}_end")
    tick(0)
    print(f"{phase}: complete, {total} requests")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--run", required=True)
    p = sub.add_parser("phase")
    p.add_argument("--run", required=True)
    p.add_argument("--phase", required=True, choices=PHASES)
    p.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    if a.cmd == "freeze":
        freeze(ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run))
    else:
        run_phase(ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run), a.phase, a.resume)


if __name__ == "__main__":
    main()
