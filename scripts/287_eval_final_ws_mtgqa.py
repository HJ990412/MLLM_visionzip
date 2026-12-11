#!/usr/bin/env python3
"""MT-GQA x one LLaVA model, re-measured in the final configuration (contracts
docs/final_ws_mtgqa_l15_contract.md and docs/final_ws_mtgqa_next_contract.md).

Final configuration (every method): ``gpu_copy="worker_stream"`` and every float16 -> bfloat16 conversion
on the GPU (the copy rule of the public HyperInfer code, commit 91df7a2).

  FullLoad     fullload_async_ws             README 62's worker_stream arm
  HyperInfer   hyperinfer_async_ws_gpuconv   README 62's arm of that name: the prefetched K/V is copied by the
                                             worker on its own CUDA stream; the missing K/V and the probe keys are
                                             copied and waited for by the request thread; every conversion on the GPU
  Ours         <ours>_ws                     README 62's worker_stream arm (uniform 25 %, original row order, packed)

One run measures one model.  The run name selects it:

  runs/final_ws_mtgqa_l15_<UTC>    LLaVA-1.5-7B    conditions of README 53 (scripts/252 on scripts/206)
  runs/final_ws_mtgqa_next_<UTC>   LLaVA-NeXT-7B   conditions of README 52 (scripts/252 on scripts/222)

Where the code comes from

* scripts/276 (the gpu_copy comparison of README 62, not modified) is loaded as a private module; through it
  scripts/252, 228, 225 and the per-model harness.  Its ``Backend`` -- the dispatcher that puts
  ``mmimpress.gpu_copy.using`` (and ``host_copy_converts_on_gpu``) around the unchanged stored request of an
  arm -- is used as it is; the arm, phase and expected-request tables are replaced, in this process only, by
  the ones below.  The harness lifecycle (image-major, fsync'ed journal line before every request, page cache
  dropped before every stored request, commit, resume, scratch cleanup) and the request calls run unchanged.
* Written here: the arm table (README 62's arms of the final configuration, their second executions and
  NaN-filled executions, the reference arms, ReComp), the main phase, this run's per-image audit and freeze.
  No method code is added: ``mmimpress/gpu_copy.py`` is README 62's file.

Arms of the gate (4 images) and dev (DEV 40, the pilot) phases: 16
  final         fullload_async_ws, hyperinfer_async_ws_gpuconv, <ours>_ws
  reference     recompute                                               ReComp
                fullload_async, hyperinfer_async, <ours>                the earlier rule: main_thread, host conversion
                fullload_async_gpuconv, hyperinfer_async_gpuconv, <ours>_gpuconv
                                                                        main-thread copy, conversion on the GPU
  second run    fullload_async_ws_repeat, hyperinfer_async_ws_gpuconv_repeat, <ours>_ws_repeat
  NaN           fullload_async_ws_nan, hyperinfer_async_ws_gpuconv_nan, <ours>_ws_nan
                every upload NaN-filled before its copy
Arms of the main phase (398 images): the three final arms, alternated per dialogue.

Stages
  --stage freeze
  --stage gate|dev|main [--resume]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import llava_next_main_status as RAW_STATUS  # noqa: E402
from mmimpress import gpu_copy as GC  # noqa: E402


def load_script(name, filename):
    import importlib.util
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


G = load_script("_final_ws_mtgqa_gpu_copy", "276_eval_gpu_copy_llava.py")
U, H228, E1, UC = G.U, G.H228, G.E1, G.UC
sha, atomic_json, results_dir, source_hashes = U.sha, U.atomic_json, U.results_dir, U.source_hashes
MODEL_DIR, MODEL_LABEL, BACKEND_SCRIPT, REPORT_SCRIPT, GiB = U.MODEL_DIR, U.MODEL_LABEL, U.BACKEND_SCRIPT, U.REPORT_SCRIPT, U.GiB

SCHEMA = "final-ws-mtgqa-v1"
DATASET = U.DATASET
MODELS = ("l15", "next")
RUN_PREFIX = {"l15": "final_ws_mtgqa_l15_", "next": "final_ws_mtgqa_next_"}
CONTRACT = {m: ROOT / f"docs/final_ws_mtgqa_{m}_contract.md" for m in MODELS}
PORT_TABLE = G.PORT_TABLE
DRIVER = "scripts/run_final_ws_mtgqa.sh"
PUBLIC_COMMIT = G.PUBLIC_COMMIT
MAIN, WS = GC.MAIN_THREAD, GC.WORKER_STREAM
RECOMP = "recompute"
FULL, HYPER = G.FULL, G.HYPER
FULL_WS, FULL_WS_REPEAT, FULL_WS_NAN = G.FULL_WS, G.FULL_WS_REPEAT, G.FULL_WS_NAN
HYPER_FINAL = HYPER + "_ws_gpuconv"
HYPER_FINAL_REPEAT, HYPER_FINAL_NAN = HYPER_FINAL + "_repeat", HYPER_FINAL + "_nan"
PHASES = ("gate", "dev", "main")
assert U.PHASES == PHASES
# the earlier main runs whose rows this run is compared with (same image, dialogue, turn, method); never written
EARLIER = {
    "l15": {"ReComp": ("runs/llava15_mt_gqa_main_20261120T165001Z", ".", "recompute"),
            "FullLoad": ("runs/llava15_mt_gqa_main_20261120T165001Z", ".", "fullload_async"),
            "HyperInfer": ("runs/mt_gqa_hyperinfer_v2_20261125T034057Z", "llava15", "hyperinfer_async"),
            "Ours": ("runs/ours_uniform_mtgqa_l15_20261129T154231Z", "llava15", UC.OURS["l15"])},
    "next": {"ReComp": ("runs/mt_gqa_main_v2_20261124T051939Z", ".", "recompute"),
             "FullLoad": ("runs/mt_gqa_main_v2_20261124T051939Z", ".", "fullload_async"),
             "HyperInfer": ("runs/mt_gqa_hyperinfer_v2_20261125T034057Z", "llava_next", "hyperinfer_async"),
             "Ours": ("runs/ours_uniform_mtgqa_next_20261129T154231Z", "llava_next", UC.OURS["next"])},
}
README_SECTION = {"l15": 53, "next": 52}


def _spec(base, family, rule, display, role, method, nan=False, repeat_of=None, gpuconv=False):
    return {"base": base, "family": family, "gpu_copy": rule, "nan": bool(nan), "held": False, "repeat_of": repeat_of,
            "convert_on_gpu": bool(gpuconv), "display": display, "role": role, "method": method}


def arm_specs(model):
    """Arm -> what it runs.  ``base``: the existing arm whose entry of the harness arm table it uses;
    ``method``: the method whose earlier main-run record the arm is compared with."""
    ours = UC.OURS[model]
    t = OrderedDict()
    t[FULL_WS] = _spec(FULL, "fullload", WS, "FullLoad", "final", "FullLoad")
    t[HYPER_FINAL] = _spec(HYPER, "hyperinfer", WS, "HyperInfer", "final", "HyperInfer", gpuconv=True)
    t[ours + "_ws"] = _spec(ours, "ours", WS, "Ours", "final", "Ours")
    t[RECOMP] = _spec(RECOMP, "recompute", MAIN, "ReComp (참고, 같은 세션)", "reference", "ReComp")
    t[FULL] = _spec(FULL, "fullload", MAIN, "FullLoad, 기존 방식 (main_thread, host 변환)", "reference", "FullLoad")
    t[HYPER] = _spec(HYPER, "hyperinfer", MAIN, "HyperInfer, 기존 방식 (main_thread, host 변환)", "reference", "HyperInfer")
    t[ours] = _spec(ours, "ours", MAIN, "Ours, 기존 방식 (main_thread, host 변환)", "reference", "Ours")
    t[FULL + "_gpuconv"] = _spec(FULL, "fullload", MAIN, "FullLoad, 주 thread 복사 + GPU 변환", "reference", "FullLoad", gpuconv=True)
    t[HYPER + "_gpuconv"] = _spec(HYPER, "hyperinfer", MAIN, "HyperInfer, 주 thread 복사 + GPU 변환", "reference", "HyperInfer", gpuconv=True)
    t[ours + "_gpuconv"] = _spec(ours, "ours", MAIN, "Ours, 주 thread 복사 + GPU 변환", "reference", "Ours", gpuconv=True)
    t[FULL_WS_REPEAT] = _spec(FULL, "fullload", WS, "FullLoad, 두 번째 실행", "gate", "FullLoad", repeat_of=FULL_WS)
    t[HYPER_FINAL_REPEAT] = _spec(HYPER, "hyperinfer", WS, "HyperInfer, 두 번째 실행", "gate", "HyperInfer", repeat_of=HYPER_FINAL, gpuconv=True)
    t[ours + "_ws_repeat"] = _spec(ours, "ours", WS, "Ours, 두 번째 실행", "gate", "Ours", repeat_of=ours + "_ws")
    t[FULL_WS_NAN] = _spec(FULL, "fullload", WS, "FullLoad, 복사 전 NaN", "gate", "FullLoad", nan=True)
    t[HYPER_FINAL_NAN] = _spec(HYPER, "hyperinfer", WS, "HyperInfer, 복사 전 NaN", "gate", "HyperInfer", nan=True, gpuconv=True)
    t[ours + "_ws_nan"] = _spec(ours, "ours", WS, "Ours, 복사 전 NaN", "gate", "Ours", nan=True)
    return t


ARMS = {m: arm_specs(m) for m in MODELS}
FINAL = {m: {"FullLoad": FULL_WS, "HyperInfer": HYPER_FINAL, "Ours": UC.OURS[m] + "_ws"} for m in MODELS}
ROLES = {m: {"fullload": {"final": FULL_WS, "repeat": FULL_WS_REPEAT, "nan": FULL_WS_NAN, "main_thread": FULL, "gpuconv": FULL + "_gpuconv"},
             "hyperinfer": {"final": HYPER_FINAL, "repeat": HYPER_FINAL_REPEAT, "nan": HYPER_FINAL_NAN, "main_thread": HYPER,
                            "gpuconv": HYPER + "_gpuconv"},
             "ours": {"final": UC.OURS[m] + "_ws", "repeat": UC.OURS[m] + "_ws_repeat", "nan": UC.OURS[m] + "_ws_nan", "main_thread": UC.OURS[m],
                      "gpuconv": UC.OURS[m] + "_gpuconv"},
             "recompute": {"reference": RECOMP}} for m in MODELS}
MAIN_METHODS = {m: [FINAL[m]["FullLoad"], FINAL[m]["HyperInfer"], FINAL[m]["Ours"]] for m in MODELS}
PHASE_METHODS = {m: {"gate": list(ARMS[m]), "dev": list(ARMS[m]), "main": list(MAIN_METHODS[m])} for m in MODELS}
N_ARMS = len(ARMS["l15"])
EXPECTED_REQUESTS = {"gate": 49 * 3 * N_ARMS, "dev": 378 * 3 * N_ARMS, "main": 12183 * 3}
# seconds per request before a phase has measured its own rate (status.json / prerun.json estimate only):
# gate / dev: README 62's phases (0.195, 0.61 s); main: the mean of the earlier main runs of the three methods
SECONDS_PER_REQUEST_PRIOR = {"l15": {"gate": 0.20, "dev": 0.20, "main": 0.21}, "next": {"gate": 0.63, "dev": 0.61, "main": 0.65}}

# ---- this run's tables in the private copies of scripts/276, 252, 228 and 225 (this process only)
for _name, _s in ARMS["l15"].items():      # the HyperInfer arms: scripts/225's Backend registers every entry of this table
    if _s["family"] == "hyperinfer" and _name not in H228.HYPER_ARMS:
        H228.HYPER_ARMS[_name] = {"kv_prefetch": "async", "nan": _s["nan"], "display": _s["display"]}
assert H228.HYPER_ARMS is E1.HYPER_ARMS and H228.HYPER_ARMS[HYPER] == {"kv_prefetch": "async", "nan": False, "display": "HyperInfer"}
G.SCHEMA, G.DRIVER, G.ARMS, G.ROLES = SCHEMA, DRIVER, ARMS, ROLES
U.SCHEMA, U.DRIVER, U.RUN_PREFIX, U.CONTRACT = SCHEMA, DRIVER, RUN_PREFIX, CONTRACT
U.PHASE_METHODS, U.EXPECTED_REQUESTS, U.SECONDS_PER_REQUEST_PRIOR = PHASE_METHODS, EXPECTED_REQUESTS, SECONDS_PER_REQUEST_PRIOR
E1.SCHEMA, E1.DRIVER, E1.SECONDS_PER_REQUEST_PRIOR = SCHEMA, DRIVER, SECONDS_PER_REQUEST_PRIOR
model_of = U.model_of
UNIFORM_BACKEND = G.Backend.__bases__[0]      # scripts/252's Backend (scripts/276 replaced the name U.Backend by its own subclass)
assert UNIFORM_BACKEND.__module__ == U.__name__ and UNIFORM_BACKEND.__name__ == "Backend" and UNIFORM_BACKEND is not G.Backend


# ================================================================== backend
class Backend(G.Backend):
    """scripts/276's backend (scripts/252's with the dispatcher that selects the copy rule of an arm) with the arms,
    the main phase and the audit of this run."""

    def __init__(self, model, top, expected=None):
        UNIFORM_BACKEND.__init__(self, model, top, expected=expected)      # scripts/276's own __init__ registers its 21 arms; not used here
        self.spec = ARMS[model]
        arms, src = self.SRC.ARMS, self.SRC
        assert self.names["ours"] == ROLES[model]["ours"]["main_thread"]
        for name, s in self.spec.items():
            base = arms[s["base"]]
            assert base["family"] == s["family"], name
            if s["family"] == "recompute":
                assert name == RECOMP and base["kind"] == "none"
                continue
            assert base["async"] is True, name
            if name not in arms:
                arms[name] = dict(base, display=s["display"])
            assert {k: v for k, v in arms[name].items() if k != "display"} == {k: v for k, v in base.items() if k != "display"}, name
            if s["base"] in src.READAHEAD:
                src.READAHEAD[name] = src.READAHEAD[s["base"]]
        assert src.READAHEAD["max_ahead"] is None                     # the read-ahead bound of the earlier main runs
        from mmimpress.serve import PrefixCache
        self._cache_write = PrefixCache.write
        self.M.audit_image_rows = self.audit

    # ---------------------------------------------------------------- audit
    def audit(self, rows, manifest, config, phase, image_id, artifact=None):
        """Per-image audit of this run, from the journal rows and the Ours store metadata.  The comparisons with the
        earlier records and between arms are judged by scripts/288: an audit failure aborts the phase."""
        M, model, arms = self.M, self.model, self.SRC.ARMS
        methods = config["phases"][phase]["methods"]
        ids = set(manifest["phase_dialogue_ids"][phase])
        by_image = manifest.get("_by_image")
        if by_image is None:
            by_image = {}
            for d in manifest["dialogues"]:
                by_image.setdefault(d["image_id"], []).append(d)
        dialogs = [d for d in by_image.get(image_id, []) if d["dialog_id"] in ids]
        failures = []

        def bad(check, **where):
            failures.append(dict(where, check=check))

        if not dialogs:
            bad("known_image", image_id=image_id)
        want = {(d["dialog_id"], m, t) for d in dialogs for m in methods for t in (1, 2, 3)}
        got = [(r["dialog_id"], r["method_id"], r["turn_id"]) for r in rows]
        if len(got) != len(set(got)) or set(got) != want:
            bad("request_set", expected=len(want), found=len(got))
        index = {(r["dialog_id"], r["method_id"], r["turn_id"]): r for r in rows}
        packed_meta, evidence = None, {}
        if artifact is not None and dialogs:
            artifact = Path(artifact)
            for kind in M.store_kinds(methods):
                meta = json.loads((artifact / f"{kind}_meta.json").read_text())
                p = json.loads((artifact / f"{kind}_persistence.json").read_text())
                if meta.get("dataset") != DATASET or meta.get("run_schema") != SCHEMA:
                    bad("store_dataset_and_schema", kind=kind)
                src = p["source"]
                if src["dialog_id"] != dialogs[0]["dialog_id"] or src["method_id"] not in methods or arms[src["method_id"]]["kind"] != kind:
                    bad("store_built_from_first_dialogue_T1_of_its_kind", kind=kind)
                if kind == self.kind:
                    packed_meta = meta
            if packed_meta is not None:
                if packed_meta.get("layer_budget_id") != self.names["vector"] or packed_meta.get("row_order") != "original":
                    bad("ours_store_vector_and_row_order", kind=self.kind)
                evidence["counts"] = UC.counts_check(packed_meta)
                if evidence["counts"]["status"] != "PASS":
                    bad("ours_store_is_uniform_25", kind=self.kind)
        t1_same = True
        for d in dialogs:
            t1 = {tuple(index[(d["dialog_id"], m, 1)]["generated_token_ids"]) for m in methods if (d["dialog_id"], m, 1) in index}
            t1_same = t1_same and len(t1) == 1
            for m in methods:
                spec, family = self.spec[m], arms[m]["family"]
                generated = {}
                for t in (1, 2, 3):
                    r = index.get((d["dialog_id"], m, t))
                    if r is None:
                        break
                    where = {"dialog_id": d["dialog_id"], "method_id": m, "turn_id": t}
                    q = d["turns"][t - 1]
                    if (r["image_id"] != image_id or r["phase"] != phase or r["question_id"] != str(q["question_id"]) or r["gold"] != q["answers"]
                            or r.get("dataset") != DATASET or r.get("schema_version") != SCHEMA):
                        bad("identity", **where)
                    if r["score"] != M.strict_score(r["prediction"], q["answers"][0]):
                        bad("score", **where)
                    if r["prompt"] != self.prompt(methods, d, t, m, generated):
                        bad("prompt_history", **where)
                    if model == "next" and not (r.get("tokenization") == "official" and r.get("official_token_ids_match") is True):
                        bad("official_token_ids", **where)
                    if r["config_sha256"] != config["_file_sha256"] or r["manifest_sha256"] != config["_manifest_sha256"]:
                        bad("frozen_config", **where)
                    res = r["result"]
                    pixel = t == 1 or family == "recompute"
                    if res.get("vision_forward_count") != int(pixel):
                        bad("vision_call", **where)
                    kinds = r["probe_read_bytes"] + r["k_read_bytes"] + r["v_read_bytes"]
                    generated[t] = r
                    if pixel:
                        if r["ssd_read_bytes"] != 0 or r["ssd_preads"] != 0 or r["packed_read_bytes"] != 0 or r.get("source_store") is not None:
                            bad("pixel_request_reads_nothing", **where)
                        continue
                    # ---- the copy rule the request ran with
                    g = res.get("gpu_copy_stats") or {}
                    arm_rec = dict(res.get("gpu_copy_arm") or {})
                    converted = arm_rec.pop("gpu_converted_writes", None)
                    if res.get("gpu_copy") != spec["gpu_copy"] or arm_rec != {"held_stop": False, "debug_nan": spec["nan"],
                                                                             "base": spec["base"], "convert_on_gpu": spec["convert_on_gpu"]}:
                        bad("gpu_copy_of_the_arm", **where)
                    if bool(converted) != spec["convert_on_gpu"]:
                        bad("gpu_side_conversion_of_the_arm", **where)
                    moves = spec["gpu_copy"] == WS
                    if g.get("mode") != (WS if moves else MAIN):
                        bad("gpu_copy_mode_of_the_request", **where)
                    if moves and (g.get("retired") != g.get("uploads") or bool(g.get("debug_nan")) != spec["nan"]):
                        bad("gpu_copy_uploads_released", **where)
                    if r["pread_calls"] + r["preadv_calls"] != r["ssd_preads"]:
                        bad("read_accounting_calls", **where)
                    if family == "ours":
                        if r.get("store_kind") != self.kind or r.get("row_order") != "original":
                            bad("ours_store_kind", **where)
                        if (r["ssd_read_bytes"] <= 0 or r["packed_read_bytes"] != r["ssd_read_bytes"] or kinds != 0 or r["pread_calls"] != 0
                                or r["preadv_calls"] != r["ssd_preads"]):
                            bad("ours_followup_reads_the_packed_file_only", **where)
                        if packed_meta is not None and r["ssd_read_bytes"] != packed_meta["packed_total_bytes"]:
                            bad("ours_bytes_equal_the_packed_file", **where)
                        if res.get("layer_budget_id") != self.names["vector"] or res.get("layer_budget_sha256") != UC.RATIO_SHA:
                            bad("ours_vector_identity_of_the_request", **where)
                        k = UC.uniform_count(r["N_content"])
                        if res.get("k_per_layer") is not None and [int(x) for x in res["k_per_layer"]] != [k] * UC.NUM_LAYERS:
                            bad("ours_rows_per_layer_of_the_request", **where)
                        if moves and g.get("upload_bytes") != r["ssd_read_bytes"]:
                            bad("ours_uploads_cover_the_packed_file", **where)
                    elif family == "fullload":
                        if r["ssd_read_bytes"] <= 0 or kinds != r["ssd_read_bytes"] or r["packed_read_bytes"] != 0 or r["k_read_bytes"] != r["v_read_bytes"]:
                            bad("read_accounting", **where)
                        if moves and (g.get("upload_bytes") != r["ssd_read_bytes"] or g.get("uploads") != 2 * r["geometry"]["num_layers"]):
                            bad("fullload_uploads_cover_every_block", **where)
                    else:
                        assert family == "hyperinfer", family
                        if r["ssd_read_bytes"] <= 0 or kinds != r["ssd_read_bytes"] or r["packed_read_bytes"] != 0:
                            bad("read_accounting", **where)
                        if len(res["selection_digest"]["per_layer"]) != r["geometry"]["num_layers"]:
                            bad("selection_record", **where)
                        h = res["hyperinfer"]
                        cols = h["layers"]
                        if h["prefetched_bytes"] + h["sync_bytes"] != r["k_read_bytes"] + r["v_read_bytes"]:
                            bad("prefetch_byte_accounting", **where)
                        if any(a + b != n or c + e != n for a, b, c, e, n in zip(cols["k_hit"], cols["k_missing"], cols["v_hit"], cols["v_missing"],
                                                                                   cols["needed_chunks"])):
                            bad("prefetch_chunk_accounting", **where)
                        if any(kk - vv not in (0, 1) for kk, vv in zip(cols["k_done"], cols["v_done"])):      # K then V, one read at a time
                            bad("prefetch_read_order", **where)
                        if cols["k_done"][0] != 0 or cols["v_done"][0] != 0 or cols["ended"][0] is not None:
                            bad("prefetch_first_layer", **where)
                        if h["jobs"] != r["geometry"]["num_layers"] - 1 or h.get("truncation") != "reactive":
                            bad("prefetch_jobs", **where)
                        if moves and (g.get("upload_bytes") != h["prefetched_bytes"] or g.get("uploads") != sum(cols["k_done"]) + sum(cols["v_done"])):
                            bad("hyperinfer_uploads_are_the_prefetched_chunks", **where)
                        if spec["nan"] and "unread_row_guard" not in res:
                            bad("unread_row_guard_missing", **where)
        return {"status": "PASS" if not failures else "FAIL", "failures": failures, "rows": len(rows), "methods": methods,
                "t1_tokens_identical_across_arms": bool(t1_same), "uniform_store": evidence, "audit": "scripts/287 Backend.audit"}


U.Backend = Backend      # scripts/252's run_stage builds the backend by this name


# ------------------------------------------------------------------- freeze
def earlier_state(model):
    """The earlier main runs this run is compared with: complete, with the arm this run names."""
    out = {}
    for method, (run, sub, arm) in EARLIER[model].items():
        base = ROOT / run / sub
        done = json.loads((base / "main_execution_complete.json").read_text())
        cfg = json.loads((ROOT / run / "config.json").read_text())
        assert done["status"] == "PASS", (method, run)
        started = sorted(base.glob("main_start_*.json"))
        out[method] = {"run": run, "directory": sub, "arm": arm, "requests": done["requests"], "config_sha256": sha(ROOT / run / "config.json"),
                       "manifest_sha256": sha(ROOT / run / "manifest.json"),
                       "main_started_utc": RAW_STATUS.utc(json.loads(started[0].read_text())["started_unix"]),
                       "main_finished_utc": RAW_STATUS.utc(done["finished_unix"]), "schema_version": cfg.get("schema_version")}
    return out


def freeze(top):
    import transformers
    top = Path(top)
    model = model_of(top)
    assert top.parent == ROOT / "runs" and CONTRACT[model].is_file() and PORT_TABLE.is_file()
    assert not (top / "config.json").exists(), "already frozen"
    refs, ref_cfg = U.reference_state(model)
    hyper_cfg = json.loads((U.HYPER_RUN / "config.json").read_text())
    U.environment_check({"the earlier main run": ref_cfg, "the HyperInfer run": hyper_cfg})
    earlier = earlier_state(model)
    now = source_hashes()
    changed = {"main": sorted(k for k, v in ref_cfg["source_sha256"].items() if not REPORT_SCRIPT.match(k) and now.get(k) != v),
               "hyperinfer": sorted(k for k, v in hyper_cfg["source_sha256"].items() if not REPORT_SCRIPT.match(k) and now.get(k) != v)}
    assert not any(changed.values()), ("a source file frozen by an earlier run changed", changed)
    head = subprocess.check_output(["git", "-C", os.environ.get("IMPRESS_OFFICIAL_REPO", "/home/dblab/hj/_external_ref/HyperInfer"),
                                    "rev-parse", "HEAD"], text=True).strip()
    assert head == PUBLIC_COMMIT, head
    B = Backend(model, top)
    M = B.M
    top.mkdir(parents=True, exist_ok=True)
    results_dir(top).mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("FINAL_WS_DEV_LIMIT", "0")) if "_dev_" in top.name else 0
    manifest = U.build_manifest(model, limit)
    for m, e in earlier.items():      # the same dialogues and main images as every earlier record
        em = json.loads((ROOT / e["run"] / "manifest.json").read_text())
        assert em["dialogues"] == manifest["dialogues"], m
        assert limit or em["phase_images"]["main"] == manifest["phase_images"]["main"], m
    atomic_json(top / "manifest.json", manifest, replace=False)
    (top / "vectors").mkdir()
    target = top / "vectors" / UC.VECTOR_SOURCE[model].name
    shutil.copyfile(UC.VECTOR_SOURCE[model], target)
    budget = UC.budget_entry(model, target)
    # ---- storage plan: store sizes the earlier main run measured on the same images
    images = sorted({i for ph in PHASES for i in manifest["phase_images"][ph]})
    old_kind = f"packedorig_{UC.PYR_VECTOR[model]}"
    size = {"raster": E1.reference_store_bytes(model, "raster", images), B.NEW_KIND: E1.reference_store_bytes(model, B.NEW_KIND, images),
            B.kind: E1.reference_store_bytes(model, old_kind, images)}
    for ph in PHASES:
        assert sorted(M.store_kinds(PHASE_METHODS[model][ph])) == sorted(size), ph
    per_image = lambda i: size["raster"][i] + 2 * size[B.NEW_KIND][i] + size[B.kind][i]      # noqa: E731
    writes = {ph: int(sum(per_image(i) for i in manifest["phase_images"][ph])) for ph in PHASES}
    writes["total"] = sum(writes.values())
    largest = max(size["raster"][i] + size[B.NEW_KIND][i] + size[B.kind][i] for i in images)
    free = shutil.disk_usage(top).free
    plan = {"policy": "FRESH_IMAGE_STREAMING (image-major): one live image; stores built from the arms' own T1 of the image's first dialogue -> "
                      "served -> audited -> committed -> run-local scratch deleted by exact SHA256 allowlist",
            "minimum_reserve_bytes": 30 * GiB, "peak_working_set_bytes": largest + 4 * GiB, "largest_image_bundle_bound_bytes": largest,
            "maximum_new_payload_bytes": 20 * GiB, "raw_and_evidence_growth_bound_bytes": 16 * GiB,
            "expected_ssd_write_bytes": writes, "expected_ssd_write_total_bytes": writes["total"],
            "expected_ssd_write_note": "per image, in every phase: the FullLoad store, the IMPRESS-layout store HyperInfer reads (written, then rewritten in "
                                       "the reordered layout) and the Ours packed store; sizes from the earlier main run's disk_usage.json of the same "
                                       "image; rows and evidence not included.  No write-saving design and no write-based stop (instruction)",
            "free_bytes_at_freeze": free,
            "deletion_scope": "runs/<RUN>/<model>/scratch only (exact SHA allowlist after audit+commit; the stores of an interrupted image); "
                              "existing stores never deleted"}
    plan["required_free_bytes"] = plan["minimum_reserve_bytes"] + plan["peak_working_set_bytes"] + plan["raw_and_evidence_growth_bound_bytes"]
    plan["status"] = "PASS" if free >= plan["required_free_bytes"] else "BLOCKED_STORAGE"
    atomic_json(top / "storage_plan.json", plan, replace=False)
    if plan["status"] != "PASS":
        raise RuntimeError(f"BLOCKED_STORAGE: free {free} < required {plan['required_free_bytes']}")
    sub = top / MODEL_DIR[model]; sub.mkdir()
    shutil.copyfile(top / "storage_plan.json", sub / "storage_plan.json")
    arms = B.SRC.ARMS
    used = list(ARMS[model])
    models = {model: {"label": MODEL_LABEL[model], "model": M.MODEL_ID, "revision": M.REVISION, "directory": MODEL_DIR[model],
                      "backend": f"scripts/{BACKEND_SCRIPT[model]}", "backend_sha256": sha(ROOT / "scripts" / BACKEND_SCRIPT[model]),
                      "tokenization": ("official: prompt with one space after <image> (scripts/222); ids compared with the original-LLaVA ids after every request"
                                       if model == "next" else "fast tokenizer on the prompt (scripts/206, the path of the earlier main run)"),
                      "server_args": M.SERVER_ARGS, "impress_official": B.SRC.OFFICIAL, "readahead": {k: v for k, v in B.SRC.READAHEAD.items()},
                      "arms": {a: dict(arms[a]) for a in used}, "gpu_copy_arms": {a: dict(s) for a, s in ARMS[model].items()}, "roles": ROLES[model],
                      "final": FINAL[model], "ours": B.names["ours"],
                      "store_kinds": {"raster": "FullLoad", B.NEW_KIND: "HyperInfer (IMPRESS layout)",
                                      B.kind: "Ours (packed, original row order, uniform 25 % per layer)"},
                      "phases": {ph: {"methods": PHASE_METHODS[model][ph], "dialogues": len(manifest["phase_dialogue_ids"][ph]),
                                      "images": len(manifest["phase_images"][ph]),
                                      "tokenization": M.TOK.TOKENIZATION_OFFICIAL if model == "next" else None} for ph in PHASES},
                      "vector": {"vector": B.names["vector"], "file": target.name, "file_sha256": UC.VECTOR_FILE_SHA[model], "ratio_sha256": UC.RATIO_SHA,
                                 "source": str(UC.VECTOR_SOURCE[model].relative_to(ROOT))},
                      "layer_budgets": {B.names["vector"]: budget},
                      "conditions_of": f"README {README_SECTION[model]}절(이 조합의 최신 본실험)",
                      "reference_rows": refs, "earlier_records": earlier}}
    config = {"schema_version": SCHEMA, "dataset": DATASET, "model_key": model, "seed": 1234, "greedy": True, "max_new_tokens": 16, "batch_size": 1,
              "cpu_threads": 2, "history_policy": "method_local_generated", "metric": "strict normalized EM",
              "final_configuration": {
                  "gpu_copy": WS, "dtype_conversion": "on the GPU (the store stays float16; the cache is bfloat16)",
                  "module": "mmimpress/gpu_copy.py", "module_sha256": sha(ROOT / "mmimpress/gpu_copy.py"), "public_commit": PUBLIC_COMMIT, "max_ahead": None,
                  "fullload": "every layer's K block and V block: read and copied to the GPU by the read-ahead worker on its own CUDA stream",
                  "ours": "every byte range of the packed file: read and copied to the GPU by the read-ahead worker on its own CUDA stream",
                  "hyperinfer": "the prefetched K / V chunks: copied by the worker on its own CUDA stream; the probe block and the missing K / V: read, "
                                "copied and waited for by the request thread; every conversion on the GPU (README 62: hyperinfer_async_ws_gpuconv)"},
              "models": models, "model_order": [model], "phase_methods": PHASE_METHODS[model], "main_methods": PHASE_METHODS[model]["main"],
              "run_phases": list(PHASES), "hyperinfer_arms": {k: dict(v) for k, v in H228.HYPER_ARMS.items()},
              "arm_order": manifest["arm_rotation"],
              "source_sha256": now, "frozen_files_of_earlier_runs_changed": changed,
              "contract_sha256": sha(CONTRACT[model]), "port_table_sha256": sha(PORT_TABLE),
              "manifest_sha256": sha(top / "manifest.json"), "storage_plan_sha256": sha(top / "storage_plan.json"),
              "bootstrap": {"resamples": UC.RESAMPLES, "seed": UC.SEED, "unit": "image", "ci": 0.95},
              "resume_policy": "committed images skipped; inside an interrupted image complete dialogues are kept and the interrupted dialogue restarts "
                               "at turn 1; unverifiable stores -> the image restarts",
              "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
                              "numpy": np.__version__}}
    atomic_json(top / "config.json", config, replace=False)
    shutil.copy2(CONTRACT[model], top / "CONTRACT.md"); shutil.copy2(PORT_TABLE, top / "PORT_TABLE.md")
    atomic_json(top / "environment_before.json", {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
                                                  "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
                                                  "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)})
    atomic_json(top / "protection_before.json", M.stat_inventory(top, top / "protection_before.tsv.gz"), replace=False)
    seconds = {ph: manifest["expected_requests"][ph] * SECONDS_PER_REQUEST_PRIOR[model][ph] for ph in PHASES}
    total_s = sum(seconds.values())
    prerun = {"written_before_any_measurement_utc": RAW_STATUS.utc(time.time()), "run": top.name, "model": model,
              "expected_requests": manifest["expected_requests"], "expected_requests_total": sum(manifest["expected_requests"].values()),
              "expected_ssd_write": {"bytes": writes, "total_tb": writes["total"] / 1e12, "note": plan["expected_ssd_write_note"]},
              "expected_duration": {"seconds_per_request_prior": SECONDS_PER_REQUEST_PRIOR[model], "phase_hours": {ph: s / 3600 for ph, s in seconds.items()},
                                    "total_hours": total_s / 3600 + 0.25,
                                    "basis": "seconds per request of README 62's gate / dev phases and of the earlier main runs; tests, gate checks and "
                                             "the report add about 15 min"},
              "free_space": {"free_bytes": free, "free_gib": free / GiB, "required_free_bytes": plan["required_free_bytes"]},
              "smart": RAW_STATUS.smart_snapshot(), "ssd_temperature_at_freeze": RAW_STATUS.ssd_temperature()}
    atomic_json(results_dir(top) / "prerun.json", prerun)
    RAW_STATUS.update(top, expected_requests=prerun["expected_requests_total"], completed_requests=0,
                      expected_ssd_write_tb=round(writes["total"] / 1e12, 3), expected_total_hours=round(prerun["expected_duration"]["total_hours"], 1),
                      eta_utc=RAW_STATUS.utc(time.time() + total_s + 900), eta_note="pre-run estimate (see prerun.json)")
    print(json.dumps({"freeze": "PASS", "run": str(top), "model": model, "expected": manifest["expected_requests"], "free_gib": free / GiB,
                      "expected_ssd_write_tb": writes["total"] / 1e12, "expected_hours": prerun["expected_duration"]["total_hours"]}), flush=True)


def verify_freeze(top):
    config, manifest = U.verify_freeze(top)
    if "_dev_" not in Path(top).name and sha(PORT_TABLE) != config["port_table_sha256"]:
        raise RuntimeError("FROZEN_PORT_TABLE_MISMATCH")
    if config["hyperinfer_arms"] != {k: dict(v) for k, v in H228.HYPER_ARMS.items()} or config["schema_version"] != SCHEMA:
        raise RuntimeError("FROZEN_ARMS_MISMATCH")
    model = config["model_key"]
    if config["models"][model]["gpu_copy_arms"] != {a: dict(s) for a, s in ARMS[model].items()} or config["models"][model]["final"] != FINAL[model]:
        raise RuntimeError("FROZEN_ARMS_MISMATCH")
    return config, manifest


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="runs/final_ws_mtgqa_<l15|next>_<UTC>")
    p.add_argument("--stage", choices=("freeze",) + PHASES, required=True)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs"
    model_of(top)
    if args.stage == "freeze":
        return freeze(top)
    verify_freeze(top)
    return U.run_stage(top, args.stage, args.resume)


if __name__ == "__main__":
    main()
