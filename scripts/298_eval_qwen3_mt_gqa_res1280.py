#!/usr/bin/env python3
"""Qwen3-VL-8B x MT-GQA, final configuration, the 1,280-token resolution setting S-1280
(docs/qwen3_mtgqa_res1280_contract.md).

This file is scripts/284_eval_qwen3_mt_gqa_res.py with the setting table replaced by the single setting S-1280
(and the names of the contract, stage 0, driver and frozen sources); the request path, the arms, the lifecycle of an
image and the row format are unchanged.  Nothing is compared with earlier records (no earlier run has this setting),
so the S-low-only code paths below are not taken.

  freeze --run runs/qwen3_mtgqa_res_s1280_<UTC>
  phase  --run <run> --phase gate|dev|main [--resume]

Setting (the run name carries the setting)
  s1280   S-1280: min = max pixels 1,310,720 = 1,280 x 32 x 32 (stage 0, scripts/297: mean 1,311.1 visual tokens per image)

Methods (the same four in gate, DEV and main; one process, the arm order rotates with the dialogue)
  recomp      every turn from pixels
  fullload    layer-ordered asynchronous read, the worker copies to the GPU (gpu_copy="worker_stream")
  hyperinfer  the paper's GQA rule (probe_unit="kv_head", KV heads 0/1/2); prefetched K/V copied by the
              worker, the probe key and the missing K/V read, copied and waited for by the request thread
  ours        uniform 25 % (k = ceil(0.25 N)), original token order, packed file read as one range per
              layer by the worker, which also copies each range to the GPU (worker_stream)
Gate / DEV only: impress, hyperinfer_off / _keep100 / _nan / _repeat, fullload_on_impress_store,
fullload_nan, ours_sync / _repeat / _nan.

Where the code comes from.  The requests are ``mmimpress/qwen3/serve_v3.py`` (README 62) as they are;
the stores, the turn-1 capture and the row format are those of scripts/273 and scripts/267 (loaded as
private modules, not modified).  The lifecycle of an image is the one of scripts/267: turn 1 of every
arm from pixels, the first arm of a store kind captures and writes that store, the store's page cache is
dropped before every stored request (outside the timer), one fsync'ed journal line before and after
every request, image-atomic commit, stores deleted after the commit.  New here: the processor's pixel
range is a setting of the run, and (S-low) every request's tokens are compared with the earlier runs'
records of the same image, dialogue and turn (ReComp / FullLoad: README 59; HyperInfer / Ours: README 60).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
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


X = load_script("_qwen3_res_v3", "273_eval_qwen3_mt_gqa_v3.py")
E = X.E
STATUS = E.STATUS
sha, atomic_json, append, read_jsonl, utc, safe = E.sha, E.atomic_json, E.append, E.read_jsonl, E.utc, E.safe

SCHEMA = "qwen3-mtgqa-res1280-v1"
RUN_PREFIX = "qwen3_mtgqa_res_"
CONTRACT = ROOT / "docs/qwen3_mtgqa_res1280_contract.md"
STAGE0 = ROOT / "results/qwen3_res1280_stage0_20261219T025447Z/stage0.json"
DRIVER = "scripts/run_qwen3_mtgqa_res1280.sh"
REF_RUN, REF2_RUN = X.REF_RUN, X.REF2_RUN                     # README 59 (ReComp, FullLoad) / README 60 (HyperInfer, Ours)
PHASES = E.PHASES
MAIN, WS = GC.MAIN_THREAD, GC.WORKER_STREAM
RASTER, PACKED, OFFICIAL_KV = X.RASTER, X.PACKED, X.OFFICIAL_KV

SETTINGS = OrderedDict([
    ("s1280", {"label": "S-1280", "min_pixels": 1310720, "max_pixels": 1310720,
               "what": "min_pixels = max_pixels = 1,280 x 32 x 32 (given): the upper end of the Qwen3-VL README's recommended "
                       "256-1280 visual tokens per image"}),
])

RECOMP, FULL, HYPER, OURS = "recomp", "fullload", "hyperinfer", "ours"
IMPRESS, HYPER_OFF, HYPER_KEEP100, FULL_OFFICIAL = "impress", "hyperinfer_off", "hyperinfer_keep100", "fullload_on_impress_store"
HYPER_NAN, HYPER_REPEAT, FULL_NAN = "hyperinfer_nan", "hyperinfer_repeat", "fullload_nan"
OURS_SYNC, OURS_REPEAT, OURS_NAN = "ours_sync", "ours_repeat", "ours_nan"
MAIN_METHODS = [RECOMP, FULL, HYPER, OURS]
GATE_ONLY = [IMPRESS, HYPER_OFF, HYPER_KEEP100, FULL_OFFICIAL, HYPER_NAN, HYPER_REPEAT, FULL_NAN, OURS_SYNC, OURS_REPEAT, OURS_NAN]
LABEL = {RECOMP: "ReComp", FULL: "FullLoad", HYPER: "HyperInfer", OURS: "Ours", IMPRESS: "IMPRESS"}


def _spec(family, rule, role, what, **kw):
    return dict({"family": family, "gpu_copy": rule, "role": role, "what": what, "nan": False, "ratio": None, "kv_prefetch": None,
                 "impl": None, "sync": False}, **kw)


ARMS = OrderedDict([
    (RECOMP, _spec("recomp", None, "main", "every turn from pixels")),
    (FULL, _spec("fullload", WS, "main", "layer-ordered asynchronous read; the worker copies every K / V block to the GPU")),
    (HYPER, _spec("hyperinfer", WS, "main", "KV heads 0/1/2; prefetched K/V copied by the worker", kv_prefetch="async", impl="hyperinfer")),
    (OURS, _spec("ours", WS, "main", "uniform 25 %, original order, one range per layer read and copied by the worker")),
    (IMPRESS, _spec("impress", WS, "gate", "IMPRESS (KV heads 0/1/2): no K/V prefetch", kv_prefetch="off", impl="impress")),
    (HYPER_OFF, _spec("hyperinfer", WS, "gate", "HyperInfer with the K/V prefetch off", kv_prefetch="off", impl="hyperinfer")),
    (HYPER_KEEP100, _spec("hyperinfer", WS, "gate", "HyperInfer keeping 100 %", kv_prefetch="async", impl="hyperinfer", ratio=1.0)),
    (FULL_OFFICIAL, _spec("fullload", WS, "gate", "the FullLoad loader on HyperInfer's store")),
    (HYPER_NAN, _spec("hyperinfer", WS, "gate", "HyperInfer; every visual row and every upload holds NaN until read / copied",
                      kv_prefetch="async", impl="hyperinfer", nan=True)),
    (HYPER_REPEAT, _spec("hyperinfer", WS, "gate", "HyperInfer, second execution", kv_prefetch="async", impl="hyperinfer")),
    (FULL_NAN, _spec("fullload", WS, "gate", "FullLoad; every upload holds NaN until copied", nan=True)),
    (OURS_SYNC, _spec("ours", MAIN, "gate", "Ours read synchronously: each layer's hook reads and copies its own range", sync=True)),
    (OURS_REPEAT, _spec("ours", WS, "gate", "Ours, second execution")),
    (OURS_NAN, _spec("ours", WS, "gate", "Ours; the host buffer, every visual GPU row and every upload hold NaN until read / copied", nan=True)),
])
PHASE_METHODS = {"gate": MAIN_METHODS + GATE_ONLY, "dev": MAIN_METHODS + GATE_ONLY, "main": list(MAIN_METHODS)}
STORE_OF = {FULL: RASTER, FULL_NAN: RASTER, OURS: PACKED, OURS_SYNC: PACKED, OURS_REPEAT: PACKED, OURS_NAN: PACKED,
            HYPER: OFFICIAL_KV, IMPRESS: OFFICIAL_KV, HYPER_OFF: OFFICIAL_KV, HYPER_KEEP100: OFFICIAL_KV, FULL_OFFICIAL: OFFICIAL_KV,
            HYPER_NAN: OFFICIAL_KV, HYPER_REPEAT: OFFICIAL_KV}
REFERENCE_OF = {RECOMP: "README 59", FULL: "README 59", HYPER: "README 60", OURS: "README 60"}
SOURCES = [p for p in X.SOURCES if p != X.DRIVER] + [
    "mmimpress/gpu_copy.py", "mmimpress/qwen3/serve_v3.py", "scripts/297_qwen3_res1280_stage0.py", "scripts/298_eval_qwen3_mt_gqa_res1280.py",
    "scripts/299_validate_qwen3_mt_gqa_res1280.py", "scripts/278_validate_gpu_copy.py", "scripts/gpu_copy_common.py", DRIVER,
    "tests/test_gpu_copy.py"]
EXTRA_FIELDS = X.EXTRA_FIELDS + ("gpu_copy_stats", "hook_copy", "gpu_copy_arm", "gpu_copy_prepare_ms", "peak_gpu_allocated_bytes",
                                 "peak_gpu_reserved_bytes")
# before any measurement of this run.  Seconds per request: stage 0's pixel-request TTFT (about 0.75 s; S-high 1.4-1.7 s) put
# into README 64's S-high request mix (S-high: 0.72 s gate / DEV, 0.88 s main).  Store bytes per image: interpolated between
# README 64's S-low (282.7 tokens, 122 MB) and S-high (1,999.3 tokens, 735 MB) at this setting's mean visual tokens
PRIOR_SECONDS = {"s1280": {"gate": 0.40, "dev": 0.40, "main": 0.47}}
PRIOR_STORE_BYTES = {"s1280": 489000000.0}             # the three stores of one image


def setting_of(run):
    name = Path(run).name
    for key in SETTINGS:
        if name.startswith(f"{RUN_PREFIX}{key}_"):
            return key
    raise SystemExit(f"run directory must be runs/{RUN_PREFIX}s1280_<UTC>")


# ------------------------------------------------------------------- freeze
def build_manifest():
    manifest = E.build_manifest()
    ref = json.loads((REF_RUN / "manifest.json").read_text())
    for key in ("index_sha256", "workload_sha256", "phase_images", "phase_dialogue_ids", "dialogue_ordinal", "image_identity"):
        if manifest[key] != ref[key]:
            raise RuntimeError(f"manifest field {key} differs from the first run's")
    manifest["schema_version"] = SCHEMA
    manifest["expected_requests"] = {p: len(manifest["phase_dialogue_ids"][p]) * 3 * len(PHASE_METHODS[p]) for p in PHASES}
    manifest["reference_run"] = str(REF_RUN.relative_to(ROOT))
    return manifest


def model_block(setting):
    from mmimpress.qwen3 import runner as R
    s = SETTINGS[setting]
    return {"model_id": R.MODEL_ID, "checkpoint_revision": R.CHECKPOINT_REVISION, "quantization": "NF4 double-quant, compute bfloat16",
            "attention": "eager", "min_pixels": s["min_pixels"], "max_pixels": s["max_pixels"], "seed": R.SEED,
            "max_new_tokens": R.MAX_NEW_TOKENS, "decoding": "greedy", "batch": 1,
            "system_prompt": R.SYSTEM_PROMPT, "answer_instruction": R.ANSWER_INSTRUCTION}


def freeze(run):
    from mmimpress import impress_official as io_
    from mmimpress.qwen3 import store as S
    from mmimpress.qwen3 import store_v2 as S2
    run = Path(run)
    setting = setting_of(run)
    if run.exists() and any(run.iterdir()):
        raise SystemExit("run directory already exists")
    if not (REF_RUN / "main_complete.json").exists() or not (REF2_RUN / "main_complete.json").exists():
        raise SystemExit("a reference run is not complete")
    stage0 = json.loads(STAGE0.read_text())
    high = SETTINGS["s1280"]
    if stage0["status"] != "PASS" or stage0["chosen"]["min_pixels"] != high["min_pixels"] or stage0["chosen"]["max_pixels"] != high["max_pixels"]:
        raise SystemExit("the settings differ from stage 0")
    run.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest()
    limit = int(os.environ.get("QWEN3_RES_DEV_LIMIT", "0")) if "_dev_" in run.name else 0
    if limit:                                   # development rehearsals only
        data = json.loads(E.DATASET.read_text())["dialogues"]
        for p in PHASES:
            keep = manifest["phase_images"][p][:limit]
            manifest["phase_images"][p] = keep
            manifest["phase_dialogue_ids"][p] = [d["dialog_id"] for img in keep for d in data if d["image_id"] == img]
        manifest["expected_requests"] = {p: len(manifest["phase_dialogue_ids"][p]) * 3 * len(PHASE_METHODS[p]) for p in PHASES}
        manifest["rehearsal_image_limit"] = limit
    atomic_json(run / "manifest.json", manifest)
    shutil.copyfile(CONTRACT, run / "CONTRACT.md")
    ref_config = json.loads((REF_RUN / "config.json").read_text())
    model = model_block(setting)
    same = {k: v for k, v in model.items() if k not in ("min_pixels", "max_pixels")} == \
           {k: v for k, v in ref_config["model"].items() if k not in ("min_pixels", "max_pixels")}
    pixels_same = (model["min_pixels"], model["max_pixels"]) == (ref_config["model"]["min_pixels"], ref_config["model"]["max_pixels"])
    if not same or pixels_same != (setting == "slow"):
        raise SystemExit("model settings: every field but the pixel range must equal the first run's; the pixel range equals it in S-low only")
    key = "s_low" if setting == "slow" else "chosen"
    config = {"schema_version": SCHEMA, "run": run.name, "frozen_at_utc": utc(), "contract": str(CONTRACT.relative_to(ROOT)),
              "contract_sha256": sha(CONTRACT), "manifest_sha256": sha(run / "manifest.json"),
              "source_sha256": {p: sha(ROOT / p) for p in SOURCES},
              "setting": dict(SETTINGS[setting], key=setting, stage0=str(STAGE0.relative_to(ROOT)), stage0_sha256=sha(STAGE0),
                              stage0_visual_tokens=stage0[key]["N"], stage0_visual_kv_bytes=stage0[key]["visual_kv_bytes"]),
              "model": model, "model_equals_reference_run_but_pixels": same, "pixel_range_equals_reference_run": pixels_same,
              "methods": {"main": MAIN_METHODS, "gate_only": GATE_ONLY, "arms": {a: dict(s) for a, s in ARMS.items()},
                          "store_of": STORE_OF, "labels": LABEL},
              "phases": {p: {"methods": PHASE_METHODS[p], "images": len(manifest["phase_images"][p]),
                             "dialogues": len(manifest["phase_dialogue_ids"][p]), "expected_requests": manifest["expected_requests"][p]}
                         for p in PHASES},
              "gpu_copy": {"value": WS, "module": "mmimpress/gpu_copy.py", "qwen3_module": "mmimpress/qwen3/serve_v3.py", "max_ahead": None,
                           "fullload": "the worker copies every layer's K block and V block",
                           "ours": "the worker copies every layer's byte range of the packed file",
                           "hyperinfer": "the worker copies the prefetched K / V chunks; the probe block and the missing K / V are read, "
                                         "copied and waited for by the request thread",
                           "stored_bits": "bfloat16 as stored: no dtype conversion on the way to the cache"},
              "selection": {"ours": {"keep_ratio": S.KEEP_RATIO, "k": "ceil(0.25 * N), every layer", "row_order": "original",
                                     "importance": "image-only VisionZip on the Qwen3-VL ViT", "readahead": "layer_stream"},
                            "hyperinfer": {"probe_unit": S2.KV_HEAD, "probe_kv_heads": list(S2.PROBE_KV_HEADS),
                                           "keep_ratio": io_.KEEP_RATIO, "sim_threshold": io_.SIM_THRESHOLD,
                                           "chunk_tokens": S.CHUNK_TOKENS, "public_commit": io_.OFFICIAL_COMMIT}},
              "conditions": ref_config["conditions"],
              "bootstrap": {"resamples": 10000, "seed": 1234, "unit": "image", "ci": 0.95},
              "reference_runs": {
                  "readme59": {"run": str(REF_RUN.relative_to(ROOT)), "config_sha256": sha(REF_RUN / "config.json"),
                               "main_complete_sha256": sha(REF_RUN / "main_complete.json"),
                               "use": "S-low: generated tokens of ReComp and FullLoad (all turns), turn-1 tokens, packed-store hashes"},
                  "readme60": {"run": str(REF2_RUN.relative_to(ROOT)), "config_sha256": sha(REF2_RUN / "config.json"),
                               "main_complete_sha256": sha(REF2_RUN / "main_complete.json"),
                               "use": "S-low: generated tokens of HyperInfer and Ours (all turns)"},
                  "compared": setting == "slow"},
              "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__}}
    atomic_json(run / "config.json", config)
    total = sum(manifest["expected_requests"].values())
    hours = {p: manifest["expected_requests"][p] * PRIOR_SECONDS[setting][p] / 3600 for p in PHASES}
    images = {p: len(manifest["phase_images"][p]) for p in PHASES}
    writes = {p: images[p] * PRIOR_STORE_BYTES[setting] * (1.0 if p != "main" else 1.0) + manifest["expected_requests"][p] * 20e3 for p in PHASES}
    prerun = {"written_before_any_measurement_utc": utc(), "run": run.name, "setting": SETTINGS[setting]["label"],
              "expected_requests": manifest["expected_requests"], "expected_requests_total": total,
              "expected_hours_by_phase": hours, "expected_hours": sum(hours.values()) + 0.3,
              "expected_device_write_gb_by_phase": {p: v / 1e9 for p, v in writes.items()}, "expected_device_write_gb": sum(writes.values()) / 1e9,
              "basis": "seconds per request from stage 0's pixel-request TTFT and README 64's S-high request mix; store bytes per image interpolated between README 64's S-low and S-high at this setting's mean visual tokens",
              "free_gib": shutil.disk_usage(run).free / 2 ** 30, "ssd_temperature_at_freeze": STATUS.ssd_temperature()}
    results = ROOT / "results" / run.name
    results.mkdir(parents=True, exist_ok=True)
    atomic_json(results / "prerun.json", prerun, replace=True)
    print(json.dumps({"run": str(run), "setting": SETTINGS[setting]["label"], "contract_sha256": config["contract_sha256"],
                      "config_sha256": sha(run / "config.json"), "expected_requests": manifest["expected_requests"],
                      "expected_hours": prerun["expected_hours"], "expected_device_write_gb": prerun["expected_device_write_gb"]}, indent=1))


def verify_freeze(run):
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = sha(run / "config.json")
    setting = setting_of(run)
    bad = [p for p, h in config["source_sha256"].items() if sha(ROOT / p) != h]
    if sha(CONTRACT) != config["contract_sha256"] or sha(run / "CONTRACT.md") != config["contract_sha256"]:
        bad.append(str(CONTRACT))
    if sha(run / "manifest.json") != config["manifest_sha256"]:
        bad.append("manifest.json")
    if sha(STAGE0) != config["setting"]["stage0_sha256"]:
        bad.append("stage 0")
    for key, ref in ((("readme59"), REF_RUN), (("readme60"), REF2_RUN)):
        r = config["reference_runs"][key]
        if sha(ref / "config.json") != r["config_sha256"] or sha(ref / "main_complete.json") != r["main_complete_sha256"]:
            bad.append(f"reference run {key}")
    if bad:
        raise RuntimeError("FROZEN_FILES_CHANGED: " + repr(bad))
    if (config["schema_version"] != SCHEMA or config["setting"]["key"] != setting or config["model"] != model_block(setting)
            or config["methods"]["arms"] != {a: dict(s) for a, s in ARMS.items()}
            or any(config["phases"][p]["methods"] != PHASE_METHODS[p] for p in PHASES)):
        raise RuntimeError("FROZEN_SETTING_OR_ARMS_MISMATCH")
    return config, json.loads((run / "manifest.json").read_text())


# ---------------------------------------------------------------- reference
def reference_image(image_id):
    """S-low: the earlier runs' main-phase records of one image -- tokens of ReComp / FullLoad (README 59) and of
    HyperInfer / Ours (README 60) per (dialogue, turn), the turn-1 tokens per dialogue, the packed store."""
    tokens, t1 = {}, {}
    for ref, methods in ((REF_RUN, (RECOMP, FULL)), (REF2_RUN, (HYPER, OURS))):
        for r in read_jsonl(ref / "main" / "images" / image_id / "raw.jsonl.gz"):
            if r["method"] in methods:
                tokens[(r["method"], r["dialog_id"], r["turn"])] = list(r["generated_token_ids"])
            if ref == REF_RUN and r["turn"] == 1:
                t1.setdefault(r["dialog_id"], set()).add(tuple(r["generated_token_ids"]))
    if any(len(v) != 1 for v in t1.values()):
        raise RuntimeError("the reference run has more than one turn-1 token sequence for a dialogue")
    commit = json.loads((REF_RUN / "main" / "images" / image_id / "COMMITTED.json").read_text())
    return {"tokens": tokens, "t1": {d: list(next(iter(v))) for d, v in t1.items()}, "packed": commit["stores"]["packed"],
            "N_image": commit["N_image"]}


def against_reference(rows, reference, store_info, n_image):
    """Per main method: the requests whose generated tokens differ from the earlier record (counted, never a stop here)."""
    per = {}
    for m in MAIN_METHODS:
        mine = [r for r in rows if r["method"] == m]
        bad = [[r["dialog_id"], r["turn"]] for r in mine if r["generated_token_ids"] != reference["tokens"].get((m, r["dialog_id"], r["turn"]))]
        per[m] = {"reference": REFERENCE_OF[m], "requests": len(mine), "mismatch_count": len(bad),
                  "mismatch_by_turn": {str(t): sum(1 for _, x in bad if x == t) for t in (1, 2, 3)}, "mismatches": bad[:10]}
    t1 = [r for r in rows if r["turn"] == 1]
    bad_t1 = sorted({r["dialog_id"] for r in t1 if r["generated_token_ids"] != reference["t1"].get(r["dialog_id"])})
    ps, rp = store_info[PACKED], reference["packed"]
    return {"tokens": per, "t1_requests_all_arms": len(t1), "t1_dialogues_with_other_tokens": len(bad_t1), "t1_mismatches": bad_t1[:10],
            "N_image_same": int(n_image) == int(reference["N_image"]), "packed_sha256_same": ps["packed_sha256"] == rp["packed_sha256"],
            "packed_selection_same": ps["selected_sha256"] == rp["selected_sha256"],
            "packed_importance_bits_same": ps["importance_sha256"] == rp["importance_sha256"]}


# ------------------------------------------------------------------ runtime
class Runtime:
    """The model with the run's pixel range, the reader thread, and -- once per process, outside every timer -- the
    worker's CUDA stream and the size classes of page-locked host memory (as scripts/277)."""

    def __init__(self, run, config, manifest):
        from mmimpress.qwen3 import serve
        from mmimpress.qwen3.runner import Qwen3Runner
        self.run, self.config, self.manifest = run, config, manifest
        s = config["setting"]
        self.runner = Qwen3Runner(min_pixels=s["min_pixels"], max_pixels=s["max_pixels"]).load()
        self.worker = serve.Worker()
        self.fingerprint = self.runner.fingerprint()
        if (self.fingerprint["min_pixels"], self.fingerprint["max_pixels"]) != (s["min_pixels"], s["max_pixels"]):
            raise RuntimeError("the processor does not run with the frozen pixel range")
        GC.copier_for(self.runner.device)
        self.host_classes = GC.warm_host_allocator()
        data = json.loads(E.DATASET.read_text())["dialogues"]
        self.dialogs = {d["dialog_id"]: d for d in data}
        self.by_image = {}
        for d in data:
            self.by_image.setdefault(d["image_id"], []).append(d)


def stored_request(rt, method, ctx, factory):
    """One stored-KV request of an arm.  Everything before the request call is outside the timer (the timer of a
    request starts inside the request function, right before the prompt is assembled)."""
    from mmimpress.qwen3 import serve_v2 as V2
    from mmimpress.qwen3 import serve_v3 as V3
    s = ARMS[method]
    runner, worker = rt.runner, rt.worker
    family = s["family"]
    p0 = time.perf_counter()
    if family == "fullload":
        V3.prepare(ctx, GC.FULLLOAD, WS, s["nan"])
    elif family == "hyperinfer" and s["kv_prefetch"] != "off":
        V3.prepare(ctx, GC.HYPERINFER, WS, s["nan"])
    else:
        GC.copier_for(runner.device)
    prepare_ms = (time.perf_counter() - p0) * 1e3
    torch.cuda.reset_peak_memory_stats()
    if family == "fullload":
        res = V3.request_fullload(runner, ctx, factory, worker=worker, gpu_copy=WS, debug_nan=s["nan"])
    elif family == "ours" and s["sync"]:
        res = V3.request_ours(runner, ctx, factory, worker=None, gpu_copy=MAIN, hook_copy="blocking")
    elif family == "ours":
        res = V3.request_ours(runner, ctx, factory, worker=worker, gpu_copy=WS, debug_unread_nan=s["nan"])
    else:
        kwargs = {"kv_prefetch": s["kv_prefetch"], "impl": s["impl"], "probe_unit": V2.KV_HEAD}
        if s["nan"]:
            kwargs["debug_unread_nan"] = True
        if s["ratio"] is not None:
            kwargs["ratio"] = s["ratio"]
        res = V3.request_hyperinfer(runner, ctx, factory, worker=worker, gpu_copy=WS, **kwargs)
    res["peak_gpu_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    res["peak_gpu_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    rule = s["gpu_copy"]
    stats = res.get("gpu_copy_stats")
    if isinstance(res.get("gpu_copy"), dict):          # a selector's own summary under this key
        stats = res["gpu_copy"]
    res["gpu_copy"] = rule
    res["gpu_copy_stats"] = stats if isinstance(stats, dict) else {"mode": MAIN}
    res["gpu_copy_arm"] = {"debug_nan": s["nan"], "family": family, "sync": s["sync"], "ratio": s["ratio"], "kv_prefetch": s["kv_prefetch"],
                           "impl": s["impl"]}
    res["gpu_copy_prepare_ms"] = prepare_ms
    return res


def pixel_request(rt, image_path, factory, capture):
    torch.cuda.reset_peak_memory_stats()
    res = X.pixel_request(rt, image_path, factory, capture)
    res["peak_gpu_allocated_bytes"] = int(torch.cuda.max_memory_allocated())
    res["peak_gpu_reserved_bytes"] = int(torch.cuda.max_memory_reserved())
    return res


def make_row(rt, phase, dialog, turn, method, ordinal, order, res, history, capture, index):
    row = E.make_row(rt, phase, dialog, turn, method, ordinal, order, res, history, capture, index)
    row["schema"] = SCHEMA
    row["setting"] = rt.config["setting"]["key"]
    for k in EXTRA_FIELDS:
        if k in res:
            row[k] = res[k]
    return row


def warmup(rt, image_path, scratch, methods):
    """Unrecorded: every code path of the phase (twice for the stored arms) on a throw-away store of the phase's first image."""
    from mmimpress.qwen3 import store as S
    if scratch.exists():
        shutil.rmtree(scratch)
    scratch.mkdir(parents=True)
    first = lambda: ("What is in the image?", [])                                             # noqa: E731
    follow = lambda: ("What color is it?", [("What is in the image?", "object")])           # noqa: E731
    for _ in range(2):
        rt.runner.pixel_request(image_path, first)
    rt.runner.pixel_request(image_path, follow)
    kinds = sorted({STORE_OF[m] for m in methods if m in STORE_OF})
    try:
        for kind in kinds:
            res = X.pixel_request(rt, image_path, first, kind)
            X.persist_store(rt, kind, res["capture"], scratch / kind, "warmup")
            del res
        ctxs = {k: S.open_context(scratch / k, rt.runner.device, rt.runner.model.config) for k in kinds}
        for _ in range(2):
            for method in methods:
                if method in STORE_OF:
                    stored_request(rt, method, ctxs[STORE_OF[method]], follow)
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
    if shutil.disk_usage(run).free < E.MIN_FREE_BYTES:
        raise RuntimeError("BLOCKED_STORAGE: less than 20 GiB free")
    image_path = ROOT / manifest["image_identity"][image_id]["image_path"]
    if sha(image_path) != manifest["image_identity"][image_id]["sha256"]:
        raise RuntimeError(f"image {image_id} changed on disk")
    E.assert_gpu_exclusive()
    reference = reference_image(image_id) if rt.config["reference_runs"]["compared"] else None
    kinds = sorted({STORE_OF[m] for m in methods if m in STORE_OF})
    metas, store_info, contexts = {}, {}, {}
    rows, index, started = [], 0, time.time()
    facts = {"ours_rows_equal_fullload_store": None, "ours_question_independent": None}
    recheck = None
    try:
        for di, dialog in enumerate(dialogs):
            ordinal = manifest["dialogue_ordinal"][dialog["dialog_id"]]
            order = E.method_order(methods, ordinal)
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
                        res = pixel_request(rt, image_path, factory, capture or (PACKED if again else None))
                        cap = res.pop("capture")
                        if capture is not None:
                            metas[kind], store_info[kind] = X.persist_store(rt, kind, cap, scratch / kind, image_id)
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
                    facts["ours_rows_equal_fullload_store"] = E.packed_rows_equal_raster(scratch / PACKED, scratch / RASTER,
                                                                                       metas[PACKED], metas[RASTER])
            tick(len(rows))
        E.assert_gpu_exclusive()
        for ctx in contexts.values():
            ctx.close()
        contexts.clear()
        facts["ours_question_independent"] = recheck
        fail, audit = E.audit_image(rows, dialogs, methods)
        if fail:
            raise RuntimeError("IMAGE_AUDIT_FAIL: " + repr(fail[:10]))
        if read_jsonl(art / "raw.jsonl") != [json.loads(json.dumps(safe(r), allow_nan=False)) for r in rows]:
            raise RuntimeError("IMAGE_AUDIT_FAIL: journal differs from the rows in memory")
        n_image = int(metas[kinds[0]]["n_spatial"])
        facts["reference"] = against_reference(rows, reference, store_info, n_image) if reference is not None else None
        main_set = set(MAIN_METHODS)
        facts["t1_tokens_identical_main_methods"] = all(
            len({tuple(r["generated_token_ids"]) for r in rows if r["dialog_id"] == d["dialog_id"] and r["turn"] == 1 and r["method"] in main_set}) == 1
            for d in dialogs)
        facts["peak_gpu_allocated_bytes"] = max(r["peak_gpu_allocated_bytes"] for r in rows)
        facts["peak_gpu_reserved_bytes"] = max(r["peak_gpu_reserved_bytes"] for r in rows)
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
        commit = {"status": "COMMITTED", "image_id": image_id, "phase": phase, "setting": rt.config["setting"]["key"],
                  "requests": len(rows), "dialogues": len(dialogs),
                  "raw_sha256": raw_sha, "raw_gz_sha256": sha(art / "raw.jsonl.gz"), "config_sha256": rt.config["_file_sha256"],
                  "N_image": n_image, "stores": store_info, **audit, **facts,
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


def run_phase(run, phase, resume):
    run = Path(run).resolve()
    config, manifest = verify_freeze(run)
    done_marker = run / f"{phase}_complete.json"
    if done_marker.exists():
        print(f"{phase}: already complete")
        return
    images = manifest["phase_images"][phase]
    have = E.committed(run, phase)
    if (run / phase).exists() and any((run / phase).iterdir()) and not resume:
        raise SystemExit(f"{phase} has data; pass --resume")
    expected = manifest["expected_requests"][phase]
    done_requests = sum(c["requests"] for c in have.values())
    E.assert_gpu_exclusive()
    rt = Runtime(run, config, manifest)
    atomic_json(run / phase / f"start_{utc().replace(':', '').replace('-', '')}.json",
                {"phase": phase, "resume": bool(resume), "committed_images": len(have), "fingerprint": rt.fingerprint,
                 "host_memory_classes": rt.host_classes, "process_id": os.getpid(), "boot_id": STATUS.boot_id(), "at_utc": utc()})
    STATUS.ssd_sample(run, f"{phase}_start")
    todo = [i for i in images if i not in have]
    if todo:
        warmup(rt, ROOT / manifest["image_identity"][todo[0]]["image_path"], run / "scratch" / "_warmup", PHASE_METHODS[phase])
    STATUS.ssd_sample(run, f"{phase}_after_warmup")
    t_start, n_start = time.time(), done_requests
    state = {"image": None, "base": done_requests}

    def tick(n_image_rows):
        now = time.time()
        n = state["base"] + n_image_rows
        rate = (now - t_start) / max(1, n - n_start)
        counter = STATUS.ssd_counter(run, phase)
        temp = STATUS.ssd_temperature()
        STATUS.update(run, stage=f"{phase}_phase", phase=phase, setting=config["setting"]["label"], phase_completed_requests=n,
                      phase_expected_requests=expected, phase_images_committed=len(have), phase_images=len(images),
                      current_image=state["image"], seconds_per_request_this_process=rate, phase_eta_utc=utc(now + rate * (expected - n)),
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
    run = ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)
    if a.cmd == "freeze":
        freeze(run)
    else:
        run_phase(run, a.phase, a.resume)


if __name__ == "__main__":
    main()
