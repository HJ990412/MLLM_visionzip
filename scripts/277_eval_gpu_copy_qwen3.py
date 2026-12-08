#!/usr/bin/env python3
"""Qwen3-VL-8B x MT-GQA: who copies the read-ahead K/V to the GPU (contract docs/gpu_copy_contract.md).

``gpu_copy="main_thread"`` (the existing behaviour) against ``gpu_copy="worker_stream"`` (the read-ahead
worker copies what it read from a page-locked buffer to the GPU on its own CUDA stream and records an
event; the request thread waits for the event right before it writes the data into the cache) -- for
FullLoad, HyperInfer and Ours, in the same session, gate (4 images) and DEV (40 images) only.  There is
no main phase.

  freeze --run runs/gpu_copy_mtgqa_qwen3_<UTC>
  phase  --run <run> --phase gate|dev [--resume]

Where the code comes from

* scripts/273 (README 61; not modified) is loaded as a private module.  Its lifecycle of an image (turn 1
  of every arm from pixels, the first arm of a store kind captures and writes that store, page cache
  dropped before every stored request, one fsync'ed journal line before and after every request,
  image-atomic commit, stores deleted after the commit), its warm-up (every arm of the phase twice on a
  throw-away store, unrecorded), manifest, row format and scoring are used as they are; its arm, store
  and source tables and its ``stored_request`` are replaced, in this process only, by the ones below.
* The requests are ``mmimpress/qwen3/serve_v3.py``: with ``gpu_copy="main_thread"`` they are the calls
  of scripts/273 (FullLoad, HyperInfer with the KV-head probe 0/1/2, IMPRESS, Ours with the layer-ordered
  read-ahead and the hook's blocking copy).

Arms (18)
  timing        fullload, hyperinfer, ours                      gpu_copy="main_thread" (the arms of scripts/273)
                fullload_ws, hyperinfer_ws, ours_ws             gpu_copy="worker_stream"
  reference     ours_hook_nonblocking                           README 60's Ours (the hook's non-blocking copy)
  gate (c)      impress, impress_ws                             IMPRESS: the same code under both values
  gate (d)      hyperinfer_repeat (main_thread), hyperinfer_ws_repeat, fullload_ws_repeat, ours_ws_repeat
  gate (b)      fullload_ws_nan, hyperinfer_ws_nan, ours_ws_nan  every upload NaN-filled before its copy
  gate (a)      hyperinfer_held, hyperinfer_ws_held             the stop of every prefetch job is held until the worker
                                                                has read every predicted chunk (not timing arms)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import sys
import time
from collections import OrderedDict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

from mmimpress import gpu_copy as GC  # noqa: E402


def load_script(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


Q = load_script("_gpu_copy_qwen3_v3", "273_eval_qwen3_mt_gqa_v3.py")
E = Q.E
STATUS = E.STATUS
sha, atomic_json, utc = E.sha, E.atomic_json, E.utc

SCHEMA = "gpu-copy-mtgqa-qwen3-v1"
RUN_PREFIX = "gpu_copy_mtgqa_qwen3_"
CONTRACT = ROOT / "docs/gpu_copy_contract.md"
PORT_TABLE = ROOT / "docs/hyperinfer_port_contract.md"
DRIVER = "scripts/run_gpu_copy.sh"
PUBLIC_COMMIT = "91df7a2fc12581c6780a6485c5b50e7fd9ef9d0e"
REF_RUN, REF2_RUN = Q.REF_RUN, Q.REF2_RUN
PHASES = E.PHASES                         # ("gate", "dev", "main"): the tables of the imported harness; "main" has no arm and is never run
RUN_PHASES = ("gate", "dev")
MAIN, WS = GC.MAIN_THREAD, GC.WORKER_STREAM
RASTER, PACKED, OFFICIAL_KV = Q.RASTER, Q.PACKED, Q.OFFICIAL_KV
FULL, HYPER, OURS, IMPRESS, HYPER_REPEAT = Q.FULL, Q.HYPER, Q.OURS, Q.IMPRESS, Q.HYPER_REPEAT
FULL_WS, FULL_WS_REPEAT, FULL_WS_NAN = "fullload_ws", "fullload_ws_repeat", "fullload_ws_nan"
HYPER_WS, HYPER_WS_REPEAT, HYPER_WS_NAN = "hyperinfer_ws", "hyperinfer_ws_repeat", "hyperinfer_ws_nan"
HYPER_HELD, HYPER_WS_HELD = "hyperinfer_held", "hyperinfer_ws_held"
OURS_WS, OURS_WS_REPEAT, OURS_WS_NAN, OURS_HOOK_NB = "ours_ws", "ours_ws_repeat", "ours_ws_nan", "ours_hook_nonblocking"
IMPRESS_WS = "impress_ws"
KIND_OF = {"fullload": RASTER, "hyperinfer": OFFICIAL_KV, "impress": OFFICIAL_KV, "ours": PACKED}


def _spec(family, rule, display, role, nan=False, held=False, repeat_of=None, hook_copy=None):
    return {"family": family, "gpu_copy": rule, "nan": bool(nan), "held": bool(held), "repeat_of": repeat_of, "hook_copy": hook_copy,
            "display": display, "role": role}


ARMS = OrderedDict([
    (FULL, _spec("fullload", MAIN, "FullLoad, main_thread", "timing")),
    (FULL_WS, _spec("fullload", WS, "FullLoad, worker_stream", "timing")),
    (HYPER, _spec("hyperinfer", MAIN, "HyperInfer, main_thread", "timing")),
    (HYPER_WS, _spec("hyperinfer", WS, "HyperInfer, worker_stream", "timing")),
    (OURS, _spec("ours", MAIN, "Ours, main_thread", "timing", hook_copy="blocking")),
    (OURS_WS, _spec("ours", WS, "Ours, worker_stream", "timing")),
    (OURS_HOOK_NB, _spec("ours", MAIN, "Ours, 60절 방식 (hook의 non_blocking 복사)", "reference", hook_copy="non_blocking")),
    (IMPRESS, _spec("impress", MAIN, "IMPRESS, main_thread", "gate")),
    (IMPRESS_WS, _spec("impress", WS, "IMPRESS, worker_stream (같은 코드)", "gate")),
    (HYPER_REPEAT, _spec("hyperinfer", MAIN, "HyperInfer, main_thread, 두 번째 실행", "gate", repeat_of=HYPER)),
    (HYPER_WS_REPEAT, _spec("hyperinfer", WS, "HyperInfer, worker_stream, 두 번째 실행", "gate", repeat_of=HYPER_WS)),
    (FULL_WS_REPEAT, _spec("fullload", WS, "FullLoad, worker_stream, 두 번째 실행", "gate", repeat_of=FULL_WS)),
    (OURS_WS_REPEAT, _spec("ours", WS, "Ours, worker_stream, 두 번째 실행", "gate", repeat_of=OURS_WS)),
    (FULL_WS_NAN, _spec("fullload", WS, "FullLoad, worker_stream, 복사 전 NaN", "gate", nan=True)),
    (HYPER_WS_NAN, _spec("hyperinfer", WS, "HyperInfer, worker_stream, 복사 전 NaN", "gate", nan=True)),
    (OURS_WS_NAN, _spec("ours", WS, "Ours, worker_stream, 복사 전 NaN", "gate", nan=True)),
    (HYPER_HELD, _spec("hyperinfer", MAIN, "HyperInfer, main_thread, 멈춤을 worker 끝까지 미룸", "gate", held=True)),
    (HYPER_WS_HELD, _spec("hyperinfer", WS, "HyperInfer, worker_stream, 멈춤을 worker 끝까지 미룸", "gate", held=True)),
])
ROLES = {"fullload": {MAIN: FULL, WS: FULL_WS, "repeat": FULL_WS_REPEAT, "nan": FULL_WS_NAN},
         "hyperinfer": {MAIN: HYPER, WS: HYPER_WS, "repeat": HYPER_WS_REPEAT, "nan": HYPER_WS_NAN, "main_repeat": HYPER_REPEAT,
                        "held": {MAIN: HYPER_HELD, WS: HYPER_WS_HELD}},
         "ours": {MAIN: OURS, WS: OURS_WS, "repeat": OURS_WS_REPEAT, "nan": OURS_WS_NAN, "hook_nonblocking": OURS_HOOK_NB},
         "impress": {MAIN: IMPRESS, WS: IMPRESS_WS}}
PHASE_METHODS = {"gate": list(ARMS), "dev": list(ARMS), "main": []}
STORE_OF = {name: KIND_OF[s["family"]] for name, s in ARMS.items()}
EXPECTED_REQUESTS = {"gate": 49 * 3 * len(ARMS), "dev": 378 * 3 * len(ARMS), "main": 0}
SECONDS_PER_REQUEST_PRIOR = 0.17
SOURCES = [p for p in Q.SOURCES if p != Q.DRIVER] + [
    "mmimpress/gpu_copy.py", "mmimpress/qwen3/serve_v3.py", "scripts/276_eval_gpu_copy_llava.py", "scripts/277_eval_gpu_copy_qwen3.py",
    "scripts/278_validate_gpu_copy.py", "scripts/gpu_copy_common.py", DRIVER, "tests/test_gpu_copy.py"]
EXTRA_FIELDS = Q.EXTRA_FIELDS + ("gpu_copy_stats", "hook_copy", "held_stop", "gpu_copy_arm", "gpu_copy_prepare_ms",
                                 "peak_gpu_allocated_bytes", "peak_gpu_reserved_bytes")

# ---- this run's tables in the private copy of scripts/273 (this process only)
Q.SCHEMA, Q.RUN_PREFIX, Q.CONTRACT, Q.DRIVER = SCHEMA, RUN_PREFIX, CONTRACT, DRIVER
Q.PHASE_METHODS, Q.STORE_OF, Q.MAIN_METHODS, Q.SOURCES, Q.EXTRA_FIELDS = PHASE_METHODS, STORE_OF, [], SOURCES, EXTRA_FIELDS


# ------------------------------------------------------------------ requests
def stored_request(rt, method, ctx, factory):
    """``stored_request`` of scripts/273 for this run's arms.  Everything before the request call is outside the timer
    (the timer of a request starts inside the request function, right before the prompt is assembled)."""
    from mmimpress.qwen3 import serve_v2 as V2
    from mmimpress.qwen3 import serve_v3 as V3
    s = ARMS[method]
    runner, worker = rt.runner, rt.worker
    rule, family = s["gpu_copy"], s["family"]
    # The page-locked host arena of a store context is taken at the first stored request on that context whatever the
    # arm's rule is, so that taking it never separates the two rules.
    p0 = time.perf_counter()
    if family == "fullload":
        V3.prepare(ctx, GC.FULLLOAD, WS, s["nan"])
    elif family == "hyperinfer":
        V3.prepare(ctx, GC.HYPERINFER, WS, s["nan"])
    else:
        GC.copier_for(runner.device)
    prepare_ms = (time.perf_counter() - p0) * 1e3
    torch.cuda.reset_peak_memory_stats()
    if family == "fullload":
        res = V3.request_fullload(runner, ctx, factory, worker=worker, gpu_copy=rule, debug_nan=s["nan"])
    elif family == "ours":
        res = V3.request_ours(runner, ctx, factory, worker=worker, gpu_copy=rule, hook_copy=s["hook_copy"] or "blocking",
                              debug_unread_nan=s["nan"])
    elif family == "impress":
        res = V3.request_hyperinfer(runner, ctx, factory, worker=worker, gpu_copy=rule, kv_prefetch="off", impl="impress",
                                    probe_unit=V2.KV_HEAD)
    else:
        kwargs = {"debug_unread_nan": True} if s["nan"] else {}
        res = V3.request_hyperinfer(runner, ctx, factory, worker=worker, gpu_copy=rule, held_stop=s["held"], kv_prefetch="async",
                                    probe_unit=V2.KV_HEAD, **kwargs)
    res["peak_gpu_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    res["peak_gpu_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    stats = res.get("gpu_copy_stats")
    if isinstance(res.get("gpu_copy"), dict):          # a selector's own summary under this key
        stats, res["gpu_copy"] = res["gpu_copy"], rule
    res["gpu_copy"] = rule
    res["gpu_copy_stats"] = stats if isinstance(stats, dict) else {"mode": MAIN}
    res["gpu_copy_arm"] = {"held_stop": s["held"], "debug_nan": s["nan"], "hook_copy": s["hook_copy"], "family": family}
    res["gpu_copy_prepare_ms"] = prepare_ms
    return res


Q.stored_request = stored_request


class Runtime(E.Runtime):
    """scripts/267's runtime; once per process, outside every timer: the worker's CUDA stream and the size
    classes of page-locked host memory."""

    def __init__(self, run, config, manifest):
        super().__init__(run, config, manifest)
        GC.copier_for(self.runner.device)
        self.host_classes = GC.warm_host_allocator()


E.Runtime = Runtime


# ------------------------------------------------------------------- freeze
def freeze(run):
    import subprocess
    from mmimpress import impress_official as io_
    from mmimpress.qwen3 import runner as R
    from mmimpress.qwen3 import store as S
    from mmimpress.qwen3 import store_v2 as S2
    run = Path(run)
    if not run.name.startswith(RUN_PREFIX):
        raise SystemExit(f"run directory must be runs/{RUN_PREFIX}<UTC>")
    if run.exists() and any(run.iterdir()):
        raise SystemExit("run directory already exists")
    if not (REF_RUN / "main_complete.json").exists() or not (REF2_RUN / "main_complete.json").exists():
        raise SystemExit("a reference run is not complete")
    head = subprocess.check_output(["git", "-C", os.environ.get("IMPRESS_OFFICIAL_REPO", "/home/dblab/hj/_external_ref/HyperInfer"),
                                    "rev-parse", "HEAD"], text=True).strip()
    if head != PUBLIC_COMMIT:
        raise SystemExit(f"public checkout is at {head}")
    run.mkdir(parents=True, exist_ok=True)
    manifest = Q.build_manifest()
    limit = int(os.environ.get("GPU_COPY_DEV_LIMIT", "0")) if "_dev_" in run.name else 0
    if limit:                                   # development rehearsals only
        data = json.loads(E.DATASET.read_text())["dialogues"]
        for p in RUN_PHASES:
            keep = manifest["phase_images"][p][:limit]
            manifest["phase_images"][p] = keep
            manifest["phase_dialogue_ids"][p] = [d["dialog_id"] for img in keep for d in data if d["image_id"] == img]
        manifest["expected_requests"] = {p: len(manifest["phase_dialogue_ids"][p]) * 3 * len(PHASE_METHODS[p]) for p in PHASES}
        manifest["rehearsal_image_limit"] = limit
    elif manifest["expected_requests"] != EXPECTED_REQUESTS:
        raise SystemExit(f"expected requests {manifest['expected_requests']}")
    atomic_json(run / "manifest.json", manifest)
    shutil.copyfile(CONTRACT, run / "CONTRACT.md")
    shutil.copyfile(PORT_TABLE, run / "PORT_TABLE.md")
    ref_config = json.loads((REF_RUN / "config.json").read_text())
    config = {"schema_version": SCHEMA, "run": run.name, "frozen_at_utc": utc(), "contract": str(CONTRACT.relative_to(ROOT)),
              "contract_sha256": sha(CONTRACT), "port_table_sha256": sha(PORT_TABLE), "manifest_sha256": sha(run / "manifest.json"),
              "source_sha256": {p: sha(ROOT / p) for p in SOURCES},
              "model": {"model_id": R.MODEL_ID, "checkpoint_revision": R.CHECKPOINT_REVISION, "quantization": "NF4 double-quant, compute bfloat16",
                        "attention": "eager", "min_pixels": R.MIN_PIXELS, "max_pixels": R.MAX_PIXELS, "seed": R.SEED,
                        "max_new_tokens": R.MAX_NEW_TOKENS, "decoding": "greedy", "batch": 1,
                        "system_prompt": R.SYSTEM_PROMPT, "answer_instruction": R.ANSWER_INSTRUCTION},
              "model_equals_reference_run": None,
              "methods": {"arms": {a: dict(s) for a, s in ARMS.items()}, "roles": ROLES, "store_of": STORE_OF, "main": []},
              "phases": {p: {"methods": PHASE_METHODS[p], "images": len(manifest["phase_images"][p]),
                             "dialogues": len(manifest["phase_dialogue_ids"][p]), "expected_requests": manifest["expected_requests"][p]}
                         for p in PHASES},
              "run_phases": list(RUN_PHASES),
              "gpu_copy": {"values": list(GC.GPU_COPY), "module": "mmimpress/gpu_copy.py", "module_sha256": sha(ROOT / "mmimpress/gpu_copy.py"),
                           "qwen3_module": "mmimpress/qwen3/serve_v3.py", "public_commit": PUBLIC_COMMIT, "max_ahead": None,
                           "worker_stream": "read-ahead worker: disk read -> page-locked host buffer -> GPU tensor (non_blocking=True, the worker's "
                                            "own CUDA stream) -> CUDA event; request thread: waits for the event right before the cache write",
                           "applies_to": {"fullload": "every layer's K block and V block", "ours": "every layer's byte range of the packed file",
                                          "hyperinfer": "the prefetched K / V chunks; the probe block and the request thread's own reads are unchanged",
                                          "impress": "nothing (no K/V prefetch)"}},
              "selection": {"ours": {"keep_ratio": S.KEEP_RATIO, "k": "ceil(0.25 * N), every layer", "row_order": "original",
                                     "importance": "image-only VisionZip on the Qwen3-VL ViT", "readahead": "layer_stream",
                                     "main_thread": "the hook's blocking copy (README 61; the call of the LLaVA Ours hook)",
                                     "reference_arm": "ours_hook_nonblocking: the hook's non-blocking copy (README 60)"},
                            "hyperinfer": {"probe_unit": S2.KV_HEAD, "probe_kv_heads": list(S2.PROBE_KV_HEADS),
                                           "keep_ratio": io_.KEEP_RATIO, "sim_threshold": io_.SIM_THRESHOLD,
                                           "chunk_tokens": S.CHUNK_TOKENS, "public_commit": io_.OFFICIAL_COMMIT}},
              "conditions": ref_config["conditions"],
              "bootstrap": {"resamples": 10000, "seed": 1234, "unit": "image", "ci": 0.95},
              "reference_run": {"run": str(REF_RUN.relative_to(ROOT)), "config_sha256": sha(REF_RUN / "config.json"),
                                "contract_sha256": ref_config["contract_sha256"], "main_complete_sha256": sha(REF_RUN / "main_complete.json"),
                                "use": "turn-1 tokens and packed-store hashes of the same images (recorded with every image commit)"},
              "reference_rows_run": {"run": str(REF2_RUN.relative_to(ROOT)), "config_sha256": sha(REF2_RUN / "config.json"),
                                     "main_complete_sha256": sha(REF2_RUN / "main_complete.json"),
                                     "use": "README 60: the conditions the task names for Qwen3 (HyperInfer with KV heads 0/1/2; Ours with "
                                            "the hook's non-blocking copy = this run's reference arm)"},
              "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__}}
    config["model_equals_reference_run"] = config["model"] == ref_config["model"]
    if not config["model_equals_reference_run"]:
        raise SystemExit("model settings differ from the reference run")
    atomic_json(run / "config.json", config)
    free = shutil.disk_usage(run).free
    total = sum(manifest["expected_requests"].values())
    prerun = {"written_before_any_measurement_utc": utc(), "run": run.name, "expected_requests": manifest["expected_requests"],
              "expected_requests_total": total, "expected_hours": total * SECONDS_PER_REQUEST_PRIOR / 3600 + 0.2,
              "free_gib": free / 2 ** 30, "ssd_temperature_at_freeze": STATUS.ssd_temperature()}
    results = ROOT / "results" / run.name
    results.mkdir(parents=True, exist_ok=True)
    atomic_json(results / "prerun.json", prerun, replace=True)
    print(json.dumps({"run": str(run), "contract_sha256": config["contract_sha256"], "config_sha256": sha(run / "config.json"),
                      "expected_requests": manifest["expected_requests"], "expected_hours": prerun["expected_hours"]}, indent=1))


def verify_freeze(run):
    config, manifest = Q.verify_freeze(run)
    if sha(PORT_TABLE) != config["port_table_sha256"] or config["schema_version"] != SCHEMA:
        raise RuntimeError("FROZEN_FILES_CHANGED: port table or schema")
    if config["phases"]["dev"]["methods"] != PHASE_METHODS["dev"] or config["methods"]["arms"] != {a: dict(s) for a, s in ARMS.items()}:
        raise RuntimeError("FROZEN_ARMS_MISMATCH")
    return config, manifest


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--run", required=True)
    p = sub.add_parser("phase")
    p.add_argument("--run", required=True)
    p.add_argument("--phase", required=True, choices=RUN_PHASES)
    p.add_argument("--resume", action="store_true")
    a = ap.parse_args()
    run = ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)
    if a.cmd == "freeze":
        return freeze(run)
    verify_freeze(Path(run).resolve())
    Q.run_phase(run, a.phase, a.resume)


if __name__ == "__main__":
    main()
