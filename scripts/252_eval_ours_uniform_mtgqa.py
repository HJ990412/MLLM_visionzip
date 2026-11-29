#!/usr/bin/env python3
"""MT-GQA x one model: Ours with the uniform 25 % layer budget
(contracts docs/ours_uniform_mtgqa_next_contract.md and docs/ours_uniform_mtgqa_l15_contract.md).

One run measures one model.  The run name selects it:

  runs/ours_uniform_mtgqa_next_<UTC>   LLaVA-NeXT-7B   harness scripts/222 (original-LLaVA token ids)
  runs/ours_uniform_mtgqa_l15_<UTC>    LLaVA-1.5-7B    harness scripts/206

Only Ours is measured in the main phase.  ReComp, FullLoad, IMPRESS, HyperInfer and the earlier Ours
(PyramidKV-style allocation; a reference row) are the recorded rows of the earlier main runs; the
report pairs them by image, dialogue and turn.

Where the code comes from

* scripts/228 is loaded as a private module for its ``Backend`` (= scripts/225's: the imported per-model
  harness with the run's arm / phase tables, the dispatcher in front of the stored request and the
  status writer attached).  The harness lifecycle (image-major, journals, commit, resume, scratch
  cleanup), pixel / stored requests, store writers and activation run unchanged.
* ``ours_uniform_common.apply`` replaces the Ours vector constant of the harness by the existing uniform
  document and registers the Ours arms of this run.  Nothing else of the method changes: image-only
  VisionZip importance, original row order, packed store, asynchronous read.
* Written here: this run's arm and phase tables, the per-image audit (with the store checks of gates
  1 and 2 recorded as evidence), the question-independence stage, freeze and stages.

Arms
  fullload_async         FullLoad -- gate and dev phases (the FullLoad store of gate 2; the same-session FullLoad of the pilot)
  <ours>                 Ours, synchronous read      (gate 4)
  <ours>_async           Ours -- the only arm of the main phase
  <ours>_async_repeat    Ours executed a second time (gate 4)

Phases: gate (4 images) -> dev (DEV 40, the pilot) -> main (398 images, Ours).

Stages
  --stage freeze
  --stage gate|dev|main [--resume]
  --stage qindep --phase gate|dev      three stores per image from three different questions (gate 3)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import llava_next_main_status as RAW_STATUS  # noqa: E402
import ours_uniform_common as UC  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H228 = load_script("_ours_uniform_mtgqa_hyperinfer_v2", "228_eval_mt_gqa_hyperinfer_v2.py")
E1 = H228.E1                       # the private copy of scripts/225 that scripts/228 holds
sha, atomic_json, results_dir, source_hashes = E1.sha, E1.atomic_json, E1.results_dir, E1.source_hashes
MODEL_DIR, MODEL_LABEL, BACKEND_SCRIPT, REPORT_SCRIPT, GiB = E1.MODEL_DIR, E1.MODEL_LABEL, E1.BACKEND_SCRIPT, E1.REPORT_SCRIPT, E1.GiB
NO_RETRY_MARKERS = E1.NO_RETRY_MARKERS

SCHEMA = "ours-uniform-mtgqa-v1"
DATASET = "MT-GQA-reconstructed"
MODELS = ("next", "l15")
RUN_PREFIX = {"next": "ours_uniform_mtgqa_next_", "l15": "ours_uniform_mtgqa_l15_"}
CONTRACT = {m: ROOT / f"docs/ours_uniform_mtgqa_{m}_contract.md" for m in MODELS}
DRIVER = "scripts/run_ours_uniform_mtgqa.sh"
REF_RUN = dict(E1.REF_RUN)                                              # ReComp / FullLoad / IMPRESS / Ours(PYR) rows
HYPER_RUN = ROOT / "runs/mt_gqa_hyperinfer_v2_20261125T034057Z"         # HyperInfer rows (both models)
REF_METHODS = {"next": {"ReComp": "recompute", "FullLoad": "fullload_async", "IMPRESS": "impress_official_async", "Ours(PYR)": UC.PYR_OURS["next"]},
               "l15": {"ReComp": "recompute", "FullLoad": "fullload_async", "IMPRESS": "impress_official_async", "Ours(PYR)": UC.PYR_OURS["l15"]}}
HYPER = H228.HYPER
FULL = E1.FULL
PHASES = ("gate", "dev", "main")
assert E1.PHASES == PHASES
PHASE_METHODS = {m: {"gate": [FULL, UC.OURS_SYNC[m], UC.OURS[m], UC.OURS_REPEAT[m]],
                     "dev": [FULL, UC.OURS_SYNC[m], UC.OURS[m], UC.OURS_REPEAT[m]],
                     "main": [UC.OURS[m]]} for m in MODELS}
EXPECTED_REQUESTS = {"gate": 49 * 3 * 4, "dev": 378 * 3 * 4, "main": 12183}
QINDEP_PHASES = ("gate", "dev")
QINDEP_QUESTIONS = 3
# seconds per request before a phase has measured its own rate (status.json / prerun.json estimate only): the earlier main runs
SECONDS_PER_REQUEST_PRIOR = {"next": {"gate": 0.70, "dev": 0.70, "main": 0.60}, "l15": {"gate": 0.30, "dev": 0.30, "main": 0.25}}

# this run's tables in the private copy of scripts/225 (this process only; the per-model ones are set by Backend)
E1.SCHEMA, E1.DRIVER, E1.SECONDS_PER_REQUEST_PRIOR = SCHEMA, DRIVER, SECONDS_PER_REQUEST_PRIOR


def model_of(top):
    name = Path(top).name
    for m in MODELS:
        if name.startswith(RUN_PREFIX[m]):
            return m
    raise AssertionError(f"run name must start with one of {sorted(RUN_PREFIX.values())}")


# ================================================================== backend
class Backend(H228.Backend):
    """scripts/228's backend with the uniform Ours arms, this run's tables and this run's audit."""

    def __init__(self, model, top, expected=None):
        E1.MODELS = (model,)
        E1.PHASE_METHODS = PHASE_METHODS[model]
        E1.GATE_METHODS = list(PHASE_METHODS[model]["gate"])
        E1.MAIN_METHODS = list(PHASE_METHODS[model]["main"])
        E1.EXPECTED_REQUESTS = dict(EXPECTED_REQUESTS)
        super().__init__(model, top, expected=expected or {model: dict(EXPECTED_REQUESTS)})
        M = self.M
        self.names = UC.apply(model, M)
        self.kind = self.names["kind"]
        arms = self.SRC.ARMS
        assert M.DATASET == DATASET and M.ORIG_KIND == self.kind and M.VECTOR == self.names["vector"]
        for a in (self.names["sync"], self.names["ours"], self.names["repeat"]):
            assert arms[a]["family"] == "ours" and arms[a]["kind"] == self.kind, a
        assert arms[self.names["sync"]]["async"] is False and arms[self.names["ours"]]["async"] is True and arms[self.names["repeat"]]["async"] is True
        assert arms[FULL]["family"] == "fullload" and arms[FULL]["kind"] == "raster"
        used = {a for ph in PHASES for a in PHASE_METHODS[model][ph]}
        assert not any(UC.PYR_VECTOR[model] in a for a in used), "a PyramidKV-style arm is in this run's tables"

    # ------------------------------------------------- helpers of the qindep stage
    def pixel(self, runner, servers, image_path, factory, capture):
        M = self.M
        if self.model == "next":
            return M.pixel_request(runner, servers, image_path, factory, capture)
        return M.normal_request(runner, servers["base"], image_path, factory,
                                "raster" if capture in M.FULL_KINDS else ("packed" if capture != "none" else "none"),
                                with_stats=capture == self.NEW_KIND)

    def persist_with(self, runner, servers, result, diag, path, image_id, kind, source, docs):
        M = self.M
        if self.model == "next":
            return M.N.persist(runner, result, diag, path, image_id, kind, source, docs, None)
        return M.persist(runner, servers["base"], result, diag, path, image_id, kind, source, docs, None)

    # ------------------------------------------------------------ audit
    def audit(self, rows, manifest, config, phase, image_id, artifact=None):
        """Per-image audit of this run, from the journal rows and the store metadata of the image.
        The store checks of gates 1 and 2 are recorded here (the stores are deleted after the commit) and
        judged by scripts/253; an audit failure aborts the phase, a gate failure is a recorded result."""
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
        metas = {}
        evidence = {}
        if artifact is not None and dialogs:
            artifact = Path(artifact)
            for kind in M.store_kinds(methods):
                meta = json.loads((artifact / f"{kind}_meta.json").read_text())
                p = json.loads((artifact / f"{kind}_persistence.json").read_text())
                metas[kind] = meta
                if meta.get("dataset") != DATASET or meta.get("run_schema") != SCHEMA:
                    bad("store_dataset_and_schema", kind=kind)
                src = p["source"]
                if src["dialog_id"] != dialogs[0]["dialog_id"] or src["method_id"] not in methods or arms[src["method_id"]]["kind"] != kind:
                    bad("store_built_from_first_dialogue_T1_of_its_kind", kind=kind)
            if self.kind in metas:
                meta = metas[self.kind]
                if meta.get("layer_budget_id") != self.names["vector"] or meta.get("row_order") != "original":
                    bad("ours_store_vector_and_row_order", kind=self.kind)
                evidence["counts"] = UC.counts_check(meta)
                run = artifact.parents[3]
                scratch = run / "scratch" / phase / image_id / artifact.name
                if "raster" in metas and (scratch / self.kind).is_dir() and (scratch / "raster").is_dir():
                    t0 = time.perf_counter()
                    evidence["rows_vs_fullload_store"] = UC.packed_rows_equal_raster(scratch / self.kind, scratch / "raster")
                    evidence["rows_vs_fullload_store"]["compare_ms"] = (time.perf_counter() - t0) * 1e3
                atomic_json(artifact / "uniform_store_check.json", dict(evidence, image_id=image_id, kind=self.kind, vector=self.names["vector"]))
        t1_same = True
        for d in dialogs:
            t1 = {tuple(index[(d["dialog_id"], m, 1)]["generated_token_ids"]) for m in methods if (d["dialog_id"], m, 1) in index}
            t1_same = t1_same and len(t1) == 1
            for m in methods:
                family = arms[m]["family"]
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
                    pixel = t == 1
                    if res.get("vision_forward_count") != int(pixel):
                        bad("vision_call", **where)
                    kinds = r["probe_read_bytes"] + r["k_read_bytes"] + r["v_read_bytes"]
                    if pixel:
                        if r["ssd_read_bytes"] != 0 or r["ssd_preads"] != 0 or r["packed_read_bytes"] != 0 or r.get("source_store") is not None:
                            bad("pixel_request_reads_nothing", **where)
                    elif family == "ours":
                        if r.get("store_kind") != self.kind or r.get("row_order") != "original":
                            bad("ours_store_kind", **where)
                        if (r["ssd_read_bytes"] <= 0 or r["packed_read_bytes"] != r["ssd_read_bytes"] or kinds != 0 or r["pread_calls"] != 0
                                or r["preadv_calls"] != r["ssd_preads"]):
                            bad("ours_followup_reads_the_packed_file_only", **where)
                        if self.kind in metas and r["ssd_read_bytes"] != metas[self.kind]["packed_total_bytes"]:
                            bad("ours_bytes_equal_the_packed_file", **where)
                        if res.get("layer_budget_id") != self.names["vector"] or res.get("layer_budget_sha256") != UC.RATIO_SHA:
                            bad("ours_vector_identity_of_the_request", **where)
                        k = UC.uniform_count(r["N_content"])
                        if res.get("k_per_layer") is not None and [int(x) for x in res["k_per_layer"]] != [k] * UC.NUM_LAYERS:
                            bad("ours_rows_per_layer_of_the_request", **where)
                    else:
                        assert family == "fullload", family
                        if r["ssd_read_bytes"] <= 0 or kinds != r["ssd_read_bytes"] or r["packed_read_bytes"] != 0 or r["k_read_bytes"] != r["v_read_bytes"]:
                            bad("read_accounting", **where)
                        if r["pread_calls"] + r["preadv_calls"] != r["ssd_preads"]:
                            bad("read_accounting_calls", **where)
                    generated[t] = r
        return {"status": "PASS" if not failures else "FAIL", "failures": failures, "rows": len(rows), "methods": methods,
                "t1_tokens_identical_across_arms": bool(t1_same), "uniform_store": evidence, "audit": "scripts/252 Backend.audit"}


# ------------------------------------------------------------------- freeze
def build_manifest(model, limit=0):
    """The dialogues, images and phase image sets of the earlier main run of this model (``limit`` > 0: development rehearsals only)."""
    ref = json.loads((REF_RUN[model] / "manifest.json").read_text())
    hyper = json.loads((HYPER_RUN / "manifest.json").read_text())
    ds = ref["dialogues"]
    assert hyper["dialogues"] == ds and hyper["image_identity"] == ref["image_identity"]
    for name in PHASES:
        assert hyper["phase_images"][name] == ref["phase_images"][name], name
    for image, identity in ref["image_identity"].items():
        assert sha(ROOT / identity["image_path"]) == identity["sha256"], image
    image_sets = {ph: list(ref["phase_images"][ph]) for ph in PHASES}
    if limit:
        image_sets = {"gate": image_sets["gate"][:limit], "dev": image_sets["dev"][:limit], "main": image_sets["main"][:limit + 1]}
    phase_ids = {ph: [d["dialog_id"] for d in ds if d["image_id"] in set(image_sets[ph])] for ph in PHASES}
    manifest = {"dataset": ref["dataset"], "schema_version": SCHEMA, "index_sha256": ref["index_sha256"], "workload_sha256": ref["workload_sha256"],
                "dialogues": ds, "image_identity": ref["image_identity"], "phase_dialogue_ids": phase_ids, "phase_images": image_sets,
                "phase_methods": PHASE_METHODS[model],
                "expected_requests": {p: len(phase_ids[p]) * 3 * len(PHASE_METHODS[model][p]) for p in PHASES},
                "reference_manifest_sha256": {"main": sha(REF_RUN[model] / "manifest.json"), "hyperinfer": sha(HYPER_RUN / "manifest.json")},
                "gate_policy": "every dialogue of the four gate images of the earlier main run",
                "dev_policy": "every MT-GQA dialogue of the 40 DEV images of the earlier main run (the pilot)",
                "main_policy": "all 398 images / 4,061 dialogues, manifest order",
                "arm_rotation": "method order of a dialogue = the phase's arm list rotated by (the dialogue's ordinal in the dataset % number of arms)"}
    assert manifest["dataset"] == DATASET
    assert limit or manifest["expected_requests"] == EXPECTED_REQUESTS, manifest["expected_requests"]
    if limit:
        manifest["rehearsal_image_limit"] = limit
    return manifest


def reference_state(model):
    """The earlier runs whose rows the report pairs with: complete, with the arms this run names."""
    out = {}
    cfg = json.loads((REF_RUN[model] / "config.json").read_text())
    done = json.loads((REF_RUN[model] / "main_execution_complete.json").read_text())
    assert done["status"] == "PASS" and done["requests"] == 12183 * 4
    main_methods = cfg["phases"]["main"]["methods"]
    assert all(a in main_methods for a in REF_METHODS[model].values()), main_methods
    out["main"] = {"run": str(REF_RUN[model].relative_to(ROOT)), "config_sha256": sha(REF_RUN[model] / "config.json"), "methods": dict(REF_METHODS[model]),
                   "ours_vector": UC.PYR_VECTOR[model], "requests": done["requests"]}
    sub = HYPER_RUN / MODEL_DIR[model]
    hdone = json.loads((sub / "main_execution_complete.json").read_text())
    assert hdone["status"] == "PASS" and hdone["requests"] == 12183
    out["hyperinfer"] = {"run": str(HYPER_RUN.relative_to(ROOT)), "directory": MODEL_DIR[model], "config_sha256": sha(HYPER_RUN / "config.json"),
                         "method": HYPER, "requests": hdone["requests"]}
    return out, cfg


def environment_check(cfgs):
    import transformers
    here = (transformers.__version__, torch.__version__, np.__version__, sys.executable)
    for name, cfg in cfgs.items():
        env = cfg["environment"]
        assert here == (env["transformers"], env["torch"], env["numpy"], env["executable"]), f"not the environment of {name}"


def freeze(top):
    import transformers
    top = Path(top)
    model = model_of(top)
    assert top.parent == ROOT / "runs" and CONTRACT[model].is_file()
    assert not (top / "config.json").exists(), "already frozen"
    refs, ref_cfg = reference_state(model)
    hyper_cfg = json.loads((HYPER_RUN / "config.json").read_text())
    environment_check({"the earlier main run": ref_cfg, "the HyperInfer run": hyper_cfg})
    now = source_hashes()
    changed = {"main": sorted(k for k, v in ref_cfg["source_sha256"].items() if not REPORT_SCRIPT.match(k) and now.get(k) != v),
               "hyperinfer": sorted(k for k, v in hyper_cfg["source_sha256"].items() if not REPORT_SCRIPT.match(k) and now.get(k) != v)}
    assert not any(changed.values()), ("a source file frozen by an earlier run changed", changed)
    B = Backend(model, top)
    M = B.M
    top.mkdir(parents=True, exist_ok=True)
    results_dir(top).mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("OURS_UNIFORM_DEV_LIMIT", "0")) if "_dev_" in top.name else 0
    manifest = build_manifest(model, limit)
    atomic_json(top / "manifest.json", manifest, replace=False)
    # ---- the uniform document, copied into the run
    (top / "vectors").mkdir()
    target = top / "vectors" / UC.VECTOR_SOURCE[model].name
    shutil.copyfile(UC.VECTOR_SOURCE[model], target)
    budget = UC.budget_entry(model, target)
    old = ref_cfg["layer_budgets"][UC.PYR_VECTOR[model]]
    assert old["total_ratio"] == budget["total_ratio"] == 0.25 and abs(sum(old["layer_keep_ratios"]) - sum(budget["layer_keep_ratios"])) < 1e-9
    # ---- storage plan: store sizes the earlier main run measured on the same images (the uniform store has the size of the earlier Ours store)
    images = sorted({i for ph in PHASES for i in manifest["phase_images"][ph]})
    old_kind = f"packedorig_{UC.PYR_VECTOR[model]}"
    size = {"raster": E1.reference_store_bytes(model, "raster", images), B.kind: E1.reference_store_bytes(model, old_kind, images)}
    writes = {ph: int(sum(size[k][i] for i in manifest["phase_images"][ph] for k in M.store_kinds(PHASE_METHODS[model][ph]))) for ph in PHASES}
    writes["question_independence"] = int(sum(QINDEP_QUESTIONS * size[B.kind][i] for ph in QINDEP_PHASES for i in manifest["phase_images"][ph]))
    writes["total"] = sum(writes.values())
    largest = max(size["raster"][i] + (QINDEP_QUESTIONS + 1) * size[B.kind][i] for i in images)
    free = shutil.disk_usage(top).free
    plan = {"policy": "FRESH_IMAGE_STREAMING (image-major): one live image; stores built from the arms' own T1 of the image's first dialogue -> "
                      "served -> audited -> committed -> run-local scratch deleted by exact SHA256 allowlist",
            "minimum_reserve_bytes": 30 * GiB, "peak_working_set_bytes": largest + 4 * GiB, "largest_image_bundle_bound_bytes": largest,
            "maximum_new_payload_bytes": 20 * GiB, "raw_and_evidence_growth_bound_bytes": 16 * GiB,
            "expected_ssd_write_bytes": writes, "expected_ssd_write_total_bytes": writes["total"],
            "expected_ssd_write_note": "per image: the Ours packed store and, in the gate and dev phases, the FullLoad store; three more Ours stores per "
                                       "gate / dev image in the question-independence stage; sizes from the earlier main run's disk_usage.json of the "
                                       "same image; rows and evidence not included",
            "free_bytes_at_freeze": free,
            "deletion_scope": "runs/<RUN>/<model>/scratch only (exact SHA allowlist after audit+commit; the stores of an interrupted image; the "
                              "question-independence stores after their comparison); existing stores never deleted"}
    plan["required_free_bytes"] = plan["minimum_reserve_bytes"] + plan["peak_working_set_bytes"] + plan["raw_and_evidence_growth_bound_bytes"]
    plan["status"] = "PASS" if free >= plan["required_free_bytes"] else "BLOCKED_STORAGE"
    atomic_json(top / "storage_plan.json", plan, replace=False)
    if plan["status"] != "PASS":
        raise RuntimeError(f"BLOCKED_STORAGE: free {free} < required {plan['required_free_bytes']}")
    sub = top / MODEL_DIR[model]; sub.mkdir()
    shutil.copyfile(top / "storage_plan.json", sub / "storage_plan.json")
    arms = B.SRC.ARMS
    used = []
    for ph in PHASES:
        used += [a for a in PHASE_METHODS[model][ph] if a not in used]
    models = {model: {"label": MODEL_LABEL[model], "model": M.MODEL_ID, "revision": M.REVISION, "directory": MODEL_DIR[model],
                      "backend": f"scripts/{BACKEND_SCRIPT[model]}", "backend_sha256": sha(ROOT / "scripts" / BACKEND_SCRIPT[model]),
                      "tokenization": ("official: prompt with one space after <image> (scripts/222); ids compared with the original-LLaVA ids after every request"
                                       if model == "next" else "fast tokenizer on the prompt (scripts/206, the path of the earlier main run)"),
                      "server_args": M.SERVER_ARGS, "readahead": {k: v for k, v in B.SRC.READAHEAD.items()},
                      "arms": {a: dict(arms[a]) for a in used}, "ours": B.names["ours"], "ours_sync": B.names["sync"], "ours_repeat": B.names["repeat"],
                      "store_kinds": {"raster": "FullLoad", B.kind: "Ours (packed, original row order, uniform 25 % per layer)"},
                      "phases": {ph: {"methods": PHASE_METHODS[model][ph], "dialogues": len(manifest["phase_dialogue_ids"][ph]),
                                      "images": len(manifest["phase_images"][ph]),
                                      "tokenization": M.TOK.TOKENIZATION_OFFICIAL if model == "next" else None} for ph in PHASES},
                      "vector": {"vector": B.names["vector"], "file": target.name, "file_sha256": UC.VECTOR_FILE_SHA[model], "ratio_sha256": UC.RATIO_SHA,
                                 "source": str(UC.VECTOR_SOURCE[model].relative_to(ROOT)), "replaces": UC.PYR_VECTOR[model]},
                      "layer_budgets": {B.names["vector"]: budget}, "reference_rows": refs}}
    config = {"schema_version": SCHEMA, "dataset": DATASET, "model_key": model, "seed": 1234, "greedy": True, "max_new_tokens": 16, "batch_size": 1,
              "cpu_threads": 2, "history_policy": "method_local_generated", "metric": "strict normalized EM",
              "ours": {"importance": "image-only VisionZip (CLIP penultimate-layer CLS-to-patch attention of the turn-1 vision forward)",
                       "layer_budget": "uniform: k_l = ceil(0.25 * N) in every decoder layer", "row_order": "original", "store": "packed",
                       "read": "asynchronous (layer_stream)", "changed_against_the_earlier_ours": "the layer budget vector only"},
              "models": models, "model_order": [model], "phase_methods": PHASE_METHODS[model], "main_methods": PHASE_METHODS[model]["main"],
              "question_independence": {"phases": list(QINDEP_PHASES), "questions_per_image": QINDEP_QUESTIONS},
              "arm_order": manifest["arm_rotation"],
              "source_sha256": now, "frozen_files_of_earlier_runs_changed": changed,
              "contract_sha256": sha(CONTRACT[model]), "manifest_sha256": sha(top / "manifest.json"), "storage_plan_sha256": sha(top / "storage_plan.json"),
              "bootstrap": {"resamples": UC.RESAMPLES, "seed": UC.SEED, "unit": "image", "ci": 0.95},
              "resume_policy": "committed images skipped; inside an interrupted image complete dialogues are kept and the interrupted dialogue restarts "
                               "at turn 1; unverifiable stores -> the image restarts",
              "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
                              "numpy": np.__version__}}
    atomic_json(top / "config.json", config, replace=False)
    shutil.copy2(CONTRACT[model], top / "CONTRACT.md")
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
                                    "total_hours": total_s / 3600 + 0.75,
                                    "basis": "seconds per request of the earlier main runs; unit tests, gate checks, the question-independence stage and the report add about 45 min"},
              "free_space": {"free_bytes": free, "free_gib": free / GiB, "required_free_bytes": plan["required_free_bytes"]},
              "smart": RAW_STATUS.smart_snapshot(), "ssd_temperature_at_freeze": RAW_STATUS.ssd_temperature()}
    atomic_json(results_dir(top) / "prerun.json", prerun)
    RAW_STATUS.update(top, expected_requests=prerun["expected_requests_total"], completed_requests=0,
                      expected_ssd_write_tb=round(writes["total"] / 1e12, 3), expected_total_hours=round(prerun["expected_duration"]["total_hours"], 1),
                      eta_utc=RAW_STATUS.utc(time.time() + total_s + 2700), eta_note="pre-run estimate (see prerun.json)")
    print(json.dumps({"freeze": "PASS", "run": str(top), "model": model, "expected": manifest["expected_requests"], "free_gib": free / GiB,
                      "expected_ssd_write_tb": writes["total"] / 1e12, "expected_hours": prerun["expected_duration"]["total_hours"]}), flush=True)


def verify_freeze(top):
    import transformers
    top = Path(top)
    model = model_of(top)
    config = json.loads((top / "config.json").read_text())
    now = source_hashes()
    changed = sorted(k for k, v in config["source_sha256"].items() if now.get(k) != v)
    if changed and not ("_dev_" in top.name and os.environ.get("OURS_UNIFORM_DEV_ALLOW_SOURCE_DRIFT") == "1"):
        raise RuntimeError("FROZEN_SOURCE_CONFIG_MISMATCH: " + repr(changed[:10]))
    if "_dev_" not in top.name and sha(CONTRACT[model]) != config["contract_sha256"]:
        raise RuntimeError("FROZEN_CONTRACT_MISMATCH")
    if sha(top / "manifest.json") != config["manifest_sha256"] or sha(top / "storage_plan.json") != config["storage_plan_sha256"]:
        raise RuntimeError("FROZEN_MANIFEST_OR_STORAGE_PLAN_MISMATCH")
    v = config["models"][model]["vector"]
    if sha(top / "vectors" / v["file"]) != v["file_sha256"] or v["file_sha256"] != UC.VECTOR_FILE_SHA[model]:
        raise RuntimeError("FROZEN_VECTOR_MISMATCH")
    if config["model_key"] != model or config["phase_methods"] != PHASE_METHODS[model]:
        raise RuntimeError("FROZEN_ARMS_MISMATCH")
    if transformers.__version__ != config["environment"]["transformers"] or torch.__version__ != config["environment"]["torch"]:
        raise RuntimeError("FROZEN_ENVIRONMENT_MISMATCH")
    manifest = json.loads((top / "manifest.json").read_text())
    config["_file_sha256"] = sha(top / "config.json"); config["_manifest_sha256"] = sha(top / "manifest.json")
    manifest["_ordinals"] = {d["dialog_id"]: i for i, d in enumerate(manifest["dialogues"])}
    by_image = {}
    for d in manifest["dialogues"]:
        by_image.setdefault(d["image_id"], []).append(d)
    manifest["_by_image"] = by_image
    return config, manifest


def model_config(config, model):
    """The dictionary the imported harness reads as its run configuration."""
    return {"phases": config["models"][model]["phases"], "layer_budgets": config["models"][model]["layer_budgets"],
            "source_sha256": config["source_sha256"], "cpu_threads": config["cpu_threads"],
            "_file_sha256": config["_file_sha256"], "_manifest_sha256": config["_manifest_sha256"]}


def run_stage(top, phase, resume):
    top = Path(top)
    model = model_of(top)
    config, manifest = verify_freeze(top)
    sub = top / MODEL_DIR[model]
    if phase == "main":      # the main phase is admitted only by the recorded gate decision
        admit = json.loads((top / "gates" / "admission.json").read_text())
        if admit["status"] != "PASS" or admit["config_sha256"] != config["_file_sha256"]:
            raise RuntimeError("MAIN_NOT_ADMITTED")
    if (sub / phase).exists() and not resume:
        raise FileExistsError("use --resume; previous artifacts preserved")
    B = Backend(model, top, expected={model: manifest["expected_requests"]})
    M = B.M
    M.assert_gpu_exclusive()
    cfg = model_config(config, model)
    runner, servers = B.load(cfg)
    try:
        atomic_json(sub / f"{phase}_start_{time.strftime('%Y%m%dT%H%M%S')}.json",
                    {"started_unix": time.time(), "pid": os.getpid(), "resume": bool(resume), "boot_id": RAW_STATUS.boot_id(), "model": model,
                     "ssd_temperature": RAW_STATUS.ssd_temperature(), "free_bytes": shutil.disk_usage(top).free})
        receipt = M.run_phase(runner, servers, sub, phase, cfg, manifest)
        atomic_json(sub / f"{phase}_execution_complete.json", {"status": "PASS", **receipt, "finished_unix": time.time()})
    except BaseException as exc:
        error = {"status": "PARTIAL", "error": repr(exc), "traceback": traceback.format_exc(), "at_unix": time.time(), "model": model,
                 "resume_command": f"{DRIVER} {top.relative_to(ROOT)}"}
        atomic_json(sub / ("interruption_" + phase + "_" + time.strftime("%Y%m%dT%H%M%S") + ".json"), error)
        RAW_STATUS.update(top, last_error={"stage": f"{model}:{phase}_phase", "error": repr(exc)[:800], "at_utc": RAW_STATUS.utc(time.time())})
        if any(marker in repr(exc) for marker in NO_RETRY_MARKERS):      # a restart would stop at the same place
            atomic_json(sub / f"NO_RETRY_{phase}.json", {"error": repr(exc)[:2000], "at_unix": time.time()})
        print(json.dumps({k: v for k, v in error.items() if k != "traceback"}), flush=True)
        raise
    finally:
        for server in servers.values():
            server.close()


# -------------------------------------------------- question independence
def attempts_of(sub, phase):
    out = {}
    for cp in sorted((sub / phase / "images").glob("*/COMMITTED.json")):
        out[cp.parent.name] = cp.parent / json.loads(cp.read_text())["attempt_id"]
    return out


def distinct_questions(dialogs, count):
    out = []
    for d in dialogs:
        for turn in d["turns"]:
            q = turn["question"].strip()
            if q not in [x[1] for x in out]:
                out.append((turn, q))
            if len(out) == count:
                return out
    return out


def stage_qindep(top, phase, B=None, loaded=None, config=None, manifest=None, out_path=None):
    """Gate 3 evidence (GPU): for every image of the phase, three new turn-1 pixel requests with three different
    questions of the image each build an Ours store through the run's own capture and writer calls.  Recorded per
    image: whether the per-layer index tables, row counts, byte table, file set and every metadata field except the
    record of the capturing request are identical across the three stores and equal to the store the phase committed.
    The K/V payload bytes are recorded, not judged (they depend on the token length of the capturing prompt)."""
    from mmimpress.packed_store import PACKED_NAME
    top = Path(top)
    model = model_of(top) if B is None else B.model
    assert phase in QINDEP_PHASES
    if config is None:
        config, manifest = verify_freeze(top)
    sub = top / MODEL_DIR[model]
    out_path = out_path or top / "gates" / f"qindep_{phase}_evidence.json"
    if out_path.exists():
        print(json.dumps({"qindep": "SKIP (recorded)", "phase": phase})); return
    assert (sub / f"{phase}_execution_complete.json").exists(), f"{phase} phase is not complete"
    own = B is None
    if own:
        B = Backend(model, top, expected={model: manifest["expected_requests"]})
    M = B.M
    cfg = model_config(config, model)
    docs = cfg["layer_budgets"]
    if loaded is None:
        M.assert_gpu_exclusive()
        loaded = B.load(cfg)
    runner, servers = loaded
    methods = config["models"][model]["phases"][phase]["methods"]
    ours = B.names["ours"]
    ids = set(manifest["phase_dialogue_ids"][phase])
    attempts = attempts_of(sub, phase)
    images = []
    try:
        for n, image in enumerate(manifest["phase_images"][phase]):
            folder = attempts[image]
            committed = json.loads((folder / f"{B.kind}_meta.json").read_text())
            ds = [d for d in manifest["_by_image"][image] if d["dialog_id"] in ids]
            picked = distinct_questions(ds, QINDEP_QUESTIONS)
            assert len(picked) == QINDEP_QUESTIONS, (image, [q for _, q in picked])
            scratch = sub / "scratch" / "qindep" / phase / image
            assert scratch.resolve().is_relative_to((sub / "scratch").resolve())
            if scratch.exists():      # left by an interrupted earlier execution of this stage
                shutil.rmtree(scratch)
            scratch.mkdir(parents=True)
            metas, files, suffix_tokens, digests = [], [], [], []
            for i, (turn, _) in enumerate(picked):
                dialog = dict(ds[0], turns=[turn] + list(ds[0]["turns"][1:]))      # the run's own turn-1 prompt, with this question
                factory = B.factory(methods, dialog, 1, ours, {})
                result, diag = B.pixel(runner, servers, ROOT / ds[0]["image_path"], factory, B.kind)
                source = {"dialog_id": ds[0]["dialog_id"], "method_id": ours, "physical_execution_id": f"qindep-{image}-{i}",
                          "logical_request_id": f"qindep:{top.name}:{phase}:{image}:q{i}"}
                B.persist_with(runner, servers, result, diag, scratch / f"q{i}", image, B.kind, source, docs)
                suffix = M.QA._suffix_from_tokenized(runner, runner.processor.tokenizer(diag["prompt"], return_tensors="pt"))
                result.pop("captured_past_key_values", None)
                del result, diag
                meta = json.loads((scratch / f"q{i}" / "meta.json").read_text())
                metas.append(meta); files.append(sorted(p.name for p in (scratch / f"q{i}").iterdir()))
                suffix_tokens.append(int(suffix.numel())); digests.append(meta["packed_sha256"])
            judged = UC.layouts_equal(metas, files)
            same_as_committed = UC.store_layout(committed) == UC.store_layout(metas[0])
            counts = [UC.counts_check(m)["status"] for m in metas]
            payloads = [np.fromfile(scratch / f"q{i}" / PACKED_NAME, dtype=np.float16) for i in range(QINDEP_QUESTIONS)]
            pairs = []
            for i in range(QINDEP_QUESTIONS):
                for j in range(i + 1, QINDEP_QUESTIONS):
                    neq = int((payloads[i].view(np.uint16) != payloads[j].view(np.uint16)).sum())
                    pairs.append({"questions": [i, j], "suffix_tokens": [suffix_tokens[i], suffix_tokens[j]],
                                  "equal_prompt_length": suffix_tokens[i] == suffix_tokens[j], "payload_equal": digests[i] == digests[j],
                                  "fraction_of_fp16_elements_that_differ": neq / int(payloads[i].size)})
            del payloads
            ok = judged["status"] == "PASS" and same_as_committed and all(c == "PASS" for c in counts)
            images.append(dict(judged, image_id=image, questions=[q for _, q in picked], suffix_tokens=suffix_tokens,
                               layout_equal_to_committed_store=bool(same_as_committed), uniform_counts=counts,
                               reported_payload={"packed_sha256": digests, "committed_packed_sha256": committed["packed_sha256"],
                                                 "all_payloads_equal": len(set(digests)) == 1, "pairs": pairs},
                               status="PASS" if ok else "FAIL"))
            shutil.rmtree(scratch)
            B.status.update(sub, stage=f"qindep_{phase}", qindep_images_done=n + 1, qindep_images_total=len(manifest["phase_images"][phase]))
            print(json.dumps({"image_id": image, "status": images[-1]["status"], "suffix_tokens": suffix_tokens,
                              "payload_equal_pairs": [p["payload_equal"] for p in pairs]}), flush=True)
    finally:
        if own:
            for server in servers.values():
                server.close()
    doc = {"phase": phase, "model": model, "images": images, "image_count": len(images), "images_expected": len(manifest["phase_images"][phase]),
           "pass_count": sum(x["status"] == "PASS" for x in images), "questions_per_image": QINDEP_QUESTIONS,
           "config_sha256": config["_file_sha256"], "written_unix": time.time()}
    out_path.parent.mkdir(exist_ok=True)
    atomic_json(out_path, doc, replace=False)
    print(json.dumps({"qindep": phase, "images": len(images), "pass": doc["pass_count"]}), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="runs/ours_uniform_mtgqa_<next|l15>_<UTC>")
    p.add_argument("--stage", choices=("freeze", "qindep") + PHASES, required=True)
    p.add_argument("--phase", choices=QINDEP_PHASES)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs"
    model_of(top)
    if args.stage == "freeze":
        return freeze(top)
    if args.stage == "qindep":
        return stage_qindep(top, args.phase)
    return run_stage(top, args.stage, args.resume)


if __name__ == "__main__":
    main()
