#!/usr/bin/env python3
"""MT-VQA-v2-reconstructed-25k main experiment v2 (contract docs/mtvqa_main_v2_contract.md).

  LLaVA-NeXT  ReComp, FullLoad, HyperInfer (v2, reactive truncation), Ours  -- all 25,000 images
  LLaVA-1.5   Ours, HyperInfer -- 25,000 images; ReComp / FullLoad / IMPRESS are the rows of
              runs/llava15_mtvqa_impress_code_20261118T053221Z (reused by the report)

IMPRESS runs only in the gate and dev phases (HyperInfer is checked against it there).

Where the code comes from

* scripts/228 (MT-GQA HyperInfer v2, not modified) is loaded as a private module.  Its ``Backend``
  (= scripts/225's Backend: the imported per-model harness -- scripts/222 for LLaVA-NeXT with the
  original-LLaVA token ids, scripts/206 for LLaVA-1.5 -- with the HyperInfer arms, the dispatcher in
  front of the stored request and the status writer attached; + the v2 HyperInfer request
  ``hyper_hit``) is subclassed.  The harnesses' lifecycle (image-major, journals, commit, resume,
  scratch cleanup), pixel / stored requests, store writers and activation run unchanged.
* What this script replaces, in this process only: the arm and phase tables and the expected request
  counts (per model: they differ between the two models), the row builder (the harness's ``make_row``
  wrapped with ``enrich``: the official VQA score), the dataset identity written to the store metadata,
  the per-image audit, and freeze / stages.

Stages
  --stage freeze                  config, manifest, vectors, v3 geometry, storage plan, protection inventory, prerun.json
  --stage gate|dev|main --model M [--resume]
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

from mmimpress import hyperinfer_v2 as H2  # noqa: E402
from mmimpress import mt_gqa_tokens as TOK  # noqa: E402
from mmimpress.layer_budget import load_budget_document  # noqa: E402
from mmimpress.mtvqa25k.adapter import dialogues_for_base, enrich  # noqa: E402
from mmimpress.mtvqa25k.scorer import independent_score  # noqa: E402
import llava_next_main_status as RAW_STATUS  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


H228 = load_script("_mtvqa_main_v2_hyperinfer_v2", "228_eval_mt_gqa_hyperinfer_v2.py")
E1 = H228.E1                       # the private copy of scripts/225 that scripts/228 holds
sha, atomic_json, results_dir, source_hashes = E1.sha, E1.atomic_json, E1.results_dir, E1.source_hashes
MODEL_DIR, MODEL_LABEL, BACKEND_SCRIPT, REPORT_SCRIPT, GiB = E1.MODEL_DIR, E1.MODEL_LABEL, E1.BACKEND_SCRIPT, E1.REPORT_SCRIPT, E1.GiB
NO_RETRY_MARKERS = E1.NO_RETRY_MARKERS

SCHEMA = "mtvqa-main-v2"
DATASET = "MT-VQA-v2-reconstructed-25k"
RUN_PREFIX = "mtvqa_main_v2_"
CONTRACT = ROOT / "docs/mtvqa_main_v2_contract.md"
PORT_TABLE = ROOT / "docs/hyperinfer_port_contract.md"
DRIVER = "scripts/run_mtvqa_main_v2.sh"
DATA = ROOT / "data/mt_vqa_v2_reconstructed_25k"
WORKLOAD_SHA = "eb3c5e812fd6937cc0741cac6dd85d6839a7d00288dffbfa7ea8294272269cc8"
N_DIALOGUES = 25000
V3_RUN = ROOT / "runs/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z"
V3_LLAVA = V3_RUN / "llava"
L15_REF_RUN = ROOT / "runs/llava15_mtvqa_impress_code_20261118T053221Z"      # LLaVA-1.5 ReComp / FullLoad / IMPRESS rows (reused)
L15_REUSED = ("recompute", "fullload_async", "impress_official_async")
NEXT_STOPPED_RUN = ROOT / "runs/llava_next_mtvqa_main_20261121T063602Z"     # legacy tokenization, stopped at 167 images; not continued
# runs whose harness code is imported here: every source file they froze must be unchanged
FROZEN_BY = {"mt_gqa_main_v2": ROOT / "runs/mt_gqa_main_v2_20261124T051939Z",
             "llava15_mt_gqa_main": ROOT / "runs/llava15_mt_gqa_main_20261120T165001Z",
             "mt_gqa_hyperinfer_v2": ROOT / "runs/mt_gqa_hyperinfer_v2_20261125T034057Z"}

MODELS = ("l15", "next")           # execution order
PHASES = ("gate", "dev", "main")
assert E1.PHASES == PHASES
RECOMP = "recompute"
FULL, IMPRESS = E1.FULL, E1.IMPRESS
HYPER, HYPER_OFF, HYPER_REPEAT, HYPER_NAN = H228.HYPER, H228.HYPER_OFF, H228.HYPER_REPEAT, H228.HYPER_NAN
HYPER_ARMS = H228.HYPER_ARMS
OURS = {"next": "ours_origorder_kv25_PYR-beta-raw_packed_async", "l15": "llava15_kv_PYR-b20_origorder_packed_async"}
OURS_REPEAT = {m: a + "_repeat" for m, a in OURS.items()}
HYPER_CHECK = [HYPER_OFF, HYPER, HYPER_REPEAT, HYPER_NAN]
_GATE = {"next": [RECOMP, FULL, IMPRESS, OURS["next"], OURS_REPEAT["next"]] + HYPER_CHECK,
         "l15": [FULL, IMPRESS, OURS["l15"], OURS_REPEAT["l15"]] + HYPER_CHECK}
PHASE_METHODS = {"next": {"gate": list(_GATE["next"]), "dev": list(_GATE["next"]), "main": [RECOMP, FULL, HYPER, OURS["next"]]},
                 "l15": {"gate": list(_GATE["l15"]), "dev": list(_GATE["l15"]), "main": [HYPER, OURS["l15"]]}}
MAIN_DISPLAY = {RECOMP: "ReComp", FULL: "FullLoad", IMPRESS: "IMPRESS", HYPER: "HyperInfer", OURS["next"]: "Ours", OURS["l15"]: "Ours"}
PHASE_IMAGES = {"gate": 4, "dev": 40, "main": N_DIALOGUES}
EXPECTED_REQUESTS = {m: {ph: PHASE_IMAGES[ph] * 3 * len(PHASE_METHODS[m][ph]) for ph in PHASES} for m in MODELS}
# seconds per request before a phase has measured its own rate (status.json / prerun.json estimate only):
# the development rehearsal runs/mtvqa_main_v2_dev_20261128T185734Z (2 gate / 2 dev / 3 main images per model; wall time between
# image commits: LLaVA-1.5 gate/dev 7.6 s per 24 requests, main 3.05 s per 6; LLaVA-NeXT gate/dev 28.7 s per 27, main 18.1 s per 12)
SECONDS_PER_REQUEST_PRIOR = {"next": {"gate": 1.07, "dev": 1.07, "main": 1.51}, "l15": {"gate": 0.32, "dev": 0.32, "main": 0.51}}
# bytes of rows and evidence kept per committed main image (prerun estimate only; the same rehearsal's committed image folders)
EVIDENCE_BYTES_PER_IMAGE = {"next": 1.85e6, "l15": 0.5e6}
VECTOR_FILE = {"next": "layer_budget_llava_PYR-beta-raw.json", "l15": "layer_budget_llava15_PYR-b20.json"}

# this run's tables in the private copy of scripts/225 (this process only; the per-model ones are set by Backend)
E1.SCHEMA, E1.DRIVER, E1.MODELS, E1.SECONDS_PER_REQUEST_PRIOR = SCHEMA, DRIVER, MODELS, SECONDS_PER_REQUEST_PRIOR


def lower_score(prediction, annotation):
    """Auxiliary score of the report: the same official VQA score with the prediction lower-cased."""
    return independent_score(prediction.lower(), annotation)["vqa_score"]


def model_methods(model):
    out = []
    for ph in PHASES:
        out += [a for a in PHASE_METHODS[model][ph] if a not in out]
    return out


# ================================================================== backend
class Backend(H228.Backend):
    """scripts/228's backend with this run's per-model tables, the VQA-score row builder and this run's audit."""

    def __init__(self, model, top, expected=None):
        E1.PHASE_METHODS = PHASE_METHODS[model]
        E1.GATE_METHODS = list(PHASE_METHODS[model]["gate"])
        E1.MAIN_METHODS = list(PHASE_METHODS[model]["main"])
        E1.EXPECTED_REQUESTS = EXPECTED_REQUESTS[model]
        super().__init__(model, top, expected=expected or EXPECTED_REQUESTS)
        M = self.M
        M.DATASET = DATASET                     # rows and store metadata of the harness (the writer reads the module global)
        if model == "next":
            M.N.DATASET = DATASET
        arms = self.SRC.ARMS
        for a in model_methods(model):
            assert a in arms, a
        for a in (OURS[model], OURS_REPEAT[model]):
            assert arms[a]["family"] == "ours" and arms[a]["kind"] == M.ORIG_KIND and arms[a]["async"] is True, a
        assert arms[RECOMP]["family"] == "recompute" and arms[FULL]["family"] == "fullload" and arms[IMPRESS]["family"] == "impress_official"
        self.base_make_row = M.make_row
        M.make_row = self.make_row

    # ------------------------------------------------------------- rows
    def make_row(self, runner, result, diag, meta, **kw):
        """The harness's row, then the official VQA score of scripts/209 (``enrich``: score, annotation, scorer fields)."""
        row = self.base_make_row(runner, result, diag, meta, **kw)
        return enrich(row, kw["dialog"]["turns"][kw["turn"] - 1], runner.processor.tokenizer, "llava")

    # ------------------------------------------------------------ audit
    def audit(self, rows, manifest, config, phase, image_id, artifact=None):
        """Per-image audit of this run, from the journal rows (and the store metadata of the image)."""
        M, model, arms = self.M, self.model, self.SRC.ARMS
        methods = config["phases"][phase]["methods"]
        ids = set(manifest["phase_dialogue_ids"][phase])
        by_image = manifest["_by_image"] if "_by_image" in manifest else {}
        if not by_image:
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
                    if r.get("annotation") != q["annotation"] or r.get("scorer_answer") != r["prediction"]:
                        bad("official_annotation", **where)
                    if abs(independent_score(r["prediction"], q["annotation"])["vqa_score"] - r["score"]) > 1e-10:
                        bad("official_vqa_score_recalculation", **where)
                    if r["prompt"] != self.prompt(methods, d, t, m, generated):
                        bad("prompt_history", **where)
                    if model == "next" and not (r.get("tokenization") == TOK.TOKENIZATION_OFFICIAL and r.get("official_token_ids_match") is True):
                        bad("official_token_ids", **where)
                    if r["config_sha256"] != config["_file_sha256"] or r["manifest_sha256"] != config["_manifest_sha256"]:
                        bad("frozen_config", **where)
                    res = r["result"]
                    pixel = t == 1 or family == "recompute"
                    if res.get("vision_forward_count") != int(pixel):
                        bad("vision_call", **where)
                    kinds = r["probe_read_bytes"] + r["k_read_bytes"] + r["v_read_bytes"]
                    if pixel:
                        if r["ssd_read_bytes"] != 0 or r["ssd_preads"] != 0 or r["packed_read_bytes"] != 0 or r.get("source_store") is not None:
                            bad("pixel_request_reads_nothing", **where)
                    elif family == "ours":
                        if (r["ssd_read_bytes"] <= 0 or r["packed_read_bytes"] != r["ssd_read_bytes"] or kinds != 0 or r["pread_calls"] != 0
                                or r["preadv_calls"] != r["ssd_preads"]):
                            bad("ours_followup_reads_the_packed_file_only", **where)
                        if M.ORIG_KIND in metas and r["ssd_read_bytes"] != metas[M.ORIG_KIND]["packed_total_bytes"]:
                            bad("ours_bytes_equal_the_packed_file", **where)
                    else:
                        on = m in HYPER_ARMS and HYPER_ARMS[m]["kv_prefetch"] != "off"
                        if r["ssd_read_bytes"] <= 0 or kinds != r["ssd_read_bytes"] or r["packed_read_bytes"] != 0:
                            bad("read_accounting", **where)
                        if r["pread_calls"] + r["preadv_calls"] != r["ssd_preads"]:
                            bad("read_accounting_calls", **where)
                        if not on and r["k_read_bytes"] != r["v_read_bytes"]:
                            bad("read_accounting_kv", **where)
                        if family != "fullload" and len(res.get("selection_digest", {}).get("per_layer", [])) != r["geometry"]["num_layers"]:
                            bad("selection_record", **where)
                        if on:
                            h = res["hyperinfer"]
                            cols = h["layers"]
                            if h["prefetched_bytes"] + h["sync_bytes"] != r["k_read_bytes"] + r["v_read_bytes"]:
                                bad("prefetch_byte_accounting", **where)
                            if any(a + b != n or c + e != n for a, b, c, e, n in zip(cols["k_hit"], cols["k_missing"], cols["v_hit"], cols["v_missing"],
                                                                                       cols["needed_chunks"])):
                                bad("prefetch_chunk_accounting", **where)
                            if any(k - v not in (0, 1) for k, v in zip(cols["k_done"], cols["v_done"])):
                                bad("prefetch_read_order", **where)
                            if cols["k_done"][0] != 0 or cols["v_done"][0] != 0 or cols["ended"][0] is not None:
                                bad("prefetch_first_layer", **where)
                            if h["jobs"] != r["geometry"]["num_layers"] - 1 or h.get("truncation") != "reactive":
                                bad("prefetch_jobs", **where)
                        if m in HYPER_ARMS and HYPER_ARMS[m]["nan"] and "unread_row_guard" not in res:
                            bad("unread_row_guard_missing", **where)
                    generated[t] = r
        return {"status": "PASS" if not failures else "FAIL", "failures": failures, "rows": len(rows), "methods": methods,
                "t1_tokens_identical_across_arms": bool(t1_same), "audit": "scripts/249 Backend.audit"}


# ------------------------------------------------------------------- freeze
def build_manifest(limit=0):
    """``limit`` > 0 (development rehearsals only): the first ``limit`` gate / dev images and ``limit + 1`` main images."""
    from concurrent.futures import ThreadPoolExecutor
    from mmimpress.mtvqa25k.dataset import workload_hash
    raw = json.loads((DATA / "dialogues.json").read_text())
    assert raw["dataset"] == DATASET and len(raw["dialogues"]) == N_DIALOGUES
    assert workload_hash(raw["dialogues"]) == WORKLOAD_SHA == json.loads((DATA / "config.json").read_text())["ordered_workload_sha256"]
    ds = dialogues_for_base(raw["dialogues"])
    v3 = {ph: json.loads((V3_LLAVA / ph / "manifest.json").read_text()) for ph in ("smoke", "pilot40", "main")}
    assert v3["main"]["dialogues"] == ds, "dataset dialogues differ from the v3 MT-VQA main manifest"
    l15_ref = json.loads((L15_REF_RUN / "manifest.json").read_text())
    assert l15_ref["dialogues"] == ds, "dataset dialogues differ from the 2026-11-18 LLaVA-1.5 run's manifest"
    assert [d["global_dialog_ordinal"] for d in ds] == list(range(N_DIALOGUES)) and len({d["image_id"] for d in ds}) == N_DIALOGUES
    for d in ds:
        assert len(d["turns"]) == 3 and all(len(t["answers"]) == 10 and "annotation" in t for t in d["turns"])
        assert all(m not in t["question"] for t in d["turns"] for m in ("<image>", "<s>", "</s>"))

    def check(d):
        return sha(ROOT / d["image_path"]) == d["image_sha256"]
    with ThreadPoolExecutor(max_workers=8) as pool:
        assert all(pool.map(check, ds)), "an image file differs from the frozen dataset"
    by_image = {d["image_id"]: d for d in ds}
    smoke = [d["image_id"] for d in v3["smoke"]["dialogues"]]
    pilot = [d["image_id"] for d in v3["pilot40"]["dialogues"]]
    assert len(smoke) == 4 and len(pilot) == 40 and set(smoke) <= set(by_image) and set(pilot) <= set(by_image)
    assert l15_ref["phase_images"]["pilot"] == pilot, "the 2026-11-18 pilot images are not the v3 pilot40 images"
    phase_images = {"gate": smoke, "dev": pilot, "main": [d["image_id"] for d in ds]}
    if limit:
        phase_images = {"gate": smoke[:limit], "dev": pilot[:limit], "main": phase_images["main"][:limit + 1]}
    phase_ids = {ph: [by_image[i]["dialog_id"] for i in imgs] for ph, imgs in phase_images.items()}
    expected = {m: {ph: len(phase_ids[ph]) * 3 * len(PHASE_METHODS[m][ph]) for ph in PHASES} for m in MODELS}
    manifest = {"dataset": DATASET, "schema_version": SCHEMA, "ordered_workload_sha256": WORKLOAD_SHA,
                "dataset_file_sha256": sha(DATA / "dialogues.json"),
                "dialogues": ds, "image_identity": {d["image_id"]: {"image_path": d["image_path"], "sha256": d["image_sha256"]} for d in ds},
                "phase_dialogue_ids": phase_ids, "phase_images": phase_images, "phase_methods": PHASE_METHODS,
                "expected_requests": expected,
                "v3_manifest_sha256": {ph: sha(V3_LLAVA / ph / "manifest.json") for ph in v3},
                "l15_reference_manifest_sha256": sha(L15_REF_RUN / "manifest.json"),
                "v3_phase_images": {"smoke": smoke, "pilot40": pilot},
                "gate_policy": "the four images of the v3 smoke manifest, in that order",
                "dev_policy": "the 40 images of the v3 pilot40 manifest, in that order (= the 2026-11-18 run's pilot images)",
                "main_policy": "all 25,000 images, manifest order (global_dialog_ordinal 0..24999)",
                "arm_rotation": "method order of a dialogue = the phase's arm list rotated by (global_dialog_ordinal % number of arms)"}
    assert limit or expected == EXPECTED_REQUESTS, expected
    if limit:
        manifest["rehearsal_image_limit"] = limit
    return manifest


def l15_store_bytes(M):
    """scripts/206's store sizes of one LLaVA-1.5 image (576 visual tokens, no separator)."""
    full = (2 * M.NUM_LAYERS * M.N_VISUAL * M.S.ROW_BYTES + M.NUM_LAYERS * M.N_VISUAL * M.SERVER_ARGS["probe_heads"] * 128 * 2
            + M.NUM_LAYERS * M.OFFICIAL["probe_heads"] * M.N_VISUAL * 4 + (2 << 20))
    packed = M.PACKED_BYTES + (2 << 20)
    return {"raster": full, M.NEW_KIND: full, M.ORIG_KIND: packed, "layer_file": M.N_VISUAL * M.S.ROW_BYTES}


def storage_estimate(top, backends, manifest):
    """Expected bytes the store builds write, per model and phase (recorded, not a gate) and the largest per-image bundle."""
    out, largest = {}, 0
    every = sorted({i for ph in PHASES for i in manifest["phase_images"][ph]})
    for m in MODELS:
        B = backends[m]
        M = B.M
        if m == "next":
            N = M.N
            geometry = json.loads((top / "reference" / "v3_geometry.json").read_text())
            bound = N.store_bytes(2880, 48)
            per = {}
            for image in every:
                g = geometry.get(image)
                b = N.store_bytes(g["N"], g["newline"]) if g else bound
                per[image] = {"raster": b["raster"], M.NEW_KIND: b["written"] - b["raster"] - b[M.ORIG_KIND], M.ORIG_KIND: b[M.ORIG_KIND],
                              "_size": {"raster": b["raster"], M.NEW_KIND: b[M.NEW_KIND], M.ORIG_KIND: b[M.ORIG_KIND]},
                              "_layer_file": (g["N"] + g["newline"]) * N.ROW_BYTES if g else (2880 + 48) * N.ROW_BYTES}
            missing = sum(1 for i in every if i not in geometry)
            basis = "scripts/209 store_bytes on the v3 record's per-image geometry (visual tokens + separators)"
        else:
            s = l15_store_bytes(M)
            per = {i: {"raster": s["raster"], M.NEW_KIND: 2 * s[M.NEW_KIND], M.ORIG_KIND: s[M.ORIG_KIND],
                       "_size": {k: s[k] for k in ("raster", M.NEW_KIND, M.ORIG_KIND)}, "_layer_file": s["layer_file"]}
                   for i in every}
            missing = 0
            basis = "scripts/206 store size formulas (576 visual tokens)"
        writes, bundle = {}, 0
        for ph in PHASES:
            kinds = M.store_kinds(PHASE_METHODS[m][ph])
            writes[ph] = int(sum(per[i][k] for i in manifest["phase_images"][ph] for k in kinds))
            bundle = max([bundle] + [sum(per[i]["_size"][k] for k in kinds) + per[i]["_layer_file"] for i in manifest["phase_images"][ph]])
        writes["total"] = sum(writes[ph] for ph in PHASES)
        main_kinds = M.store_kinds(PHASE_METHODS[m]["main"])
        mean_main = float(np.mean([sum(per[i][k] for k in main_kinds) for i in manifest["phase_images"]["main"]]))
        out[m] = {"bytes": writes, "per_main_image_mean_bytes": mean_main, "largest_image_bundle_bytes": int(bundle),
                  "images_without_geometry": missing, "basis": basis,
                  "per_kind_write": {"raster": "the FullLoad store", M.NEW_KIND: "the IMPRESS-layout store, written then rewritten in the reordered layout",
                                     M.ORIG_KIND: "the Ours packed store"}}
        largest = max(largest, bundle)
    return out, largest


def frozen_source_check(backends):
    now = source_hashes()
    changed = {}
    for name, run in FROZEN_BY.items():
        cfg = json.loads((run / "config.json").read_text())
        changed[name] = sorted(k for k, v in cfg["source_sha256"].items() if not REPORT_SCRIPT.match(k) and now.get(k) != v)
    ref = json.loads((L15_REF_RUN / "config.json").read_text())
    allowed = set(backends["l15"].M.CHANGED_SINCE_IMPL_REF)
    c1118 = sorted(k for k, v in ref["source_sha256"].items() if not REPORT_SCRIPT.match(k) and now.get(k) != v)
    return now, changed, {"changed": c1118, "allowed": sorted(allowed), "outside_allowed": sorted(set(c1118) - allowed)}


def environment_check():
    import transformers
    here = (transformers.__version__, torch.__version__, np.__version__, sys.executable)
    for run in [L15_REF_RUN] + list(FROZEN_BY.values()):
        env = json.loads((run / "config.json").read_text())["environment"]
        assert here == (env["transformers"], env["torch"], env["numpy"], env["executable"]), f"not the environment of {run.name}"


def copy_vectors(top, backends):
    """The Ours layer-budget vectors, copied into the run and checked against the runs that used them."""
    (top / "vectors").mkdir()
    out = {}
    for m in MODELS:
        M = backends[m].M
        if m == "next":
            N = M.N
            target = top / "vectors" / VECTOR_FILE[m]
            assert N.VECTOR_SOURCE.name == target.name
            shutil.copyfile(N.VECTOR_SOURCE, target)
            assert sha(target) == N.VECTOR_FILE_SHA == sha(N.VECTOR_SOURCE)
            doc = load_budget_document(target)
            old = json.loads((FROZEN_BY["mt_gqa_main_v2"] / "config.json").read_text())["layer_budgets"][N.VECTOR]
            assert doc["layer_budget_sha256"] == N.VECTOR_RATIO_SHA == old["layer_budget_sha256"] and doc["layer_keep_ratios"] == old["layer_keep_ratios"]
            assert doc["r_min"] == old["r_min"] == 0.0 and doc["r_max"] == old["r_max"] and doc["alloc_id"] == N.VECTOR
            budget = {"path": str(target.relative_to(ROOT)), "layer_budget_sha256": doc["layer_budget_sha256"], "layer_keep_ratios": doc["layer_keep_ratios"],
                      "r_min": doc["r_min"], "r_max": doc["r_max"], "alloc_id": N.VECTOR, "policy": doc["policy"], "schema": doc["schema"],
                      "num_layers": doc["num_layers"], "total_ratio": doc["total_ratio"], "source": doc["source"]}
            assert budget == {k: v if k != "path" else budget["path"] for k, v in old.items()}, "the PYR-beta-raw document differs from the MT-GQA main v2 run"
            out[m] = {"vector": N.VECTOR, "file": target.name, "file_sha256": N.VECTOR_FILE_SHA, "ratio_sha256": N.VECTOR_RATIO_SHA,
                      "source": str(N.VECTOR_SOURCE.relative_to(ROOT)), "layer_budgets": {N.VECTOR: budget}}
        else:
            target = top / "vectors" / VECTOR_FILE[m]
            assert target.name == f"layer_budget_llava15_{M.VECTOR}.json"
            shutil.copyfile(M.VECTOR_SOURCE, target)
            assert sha(target) == M.VECTOR_FILE_SHA == sha(M.VECTOR_SOURCE)
            doc = M.load_budget(target)
            old = json.loads((FROZEN_BY["llava15_mt_gqa_main"] / "config.json").read_text())["layer_budgets"][M.VECTOR]
            assert doc["layer_budget_sha256"] == M.VECTOR_RATIO_SHA == old["layer_budget_sha256"] and doc["layer_keep_ratios"] == old["layer_keep_ratios"]
            assert doc["alloc_id"] == M.VECTOR and doc["r_min"] == 0.0 and doc["r_max"] == 1.0 and doc["total_ratio"] == 0.25
            counts = M.keep_counts(doc, M.N_VISUAL)
            assert sum(2 * k * M.S.ROW_BYTES for k in counts) == M.PACKED_BYTES
            budget = dict(doc, path=str(target.relative_to(ROOT)))
            out[m] = {"vector": M.VECTOR, "file": target.name, "file_sha256": M.VECTOR_FILE_SHA, "ratio_sha256": M.VECTOR_RATIO_SHA,
                      "source": str(M.VECTOR_SOURCE.relative_to(ROOT)), "layer_budgets": {M.VECTOR: budget}, "rows_per_layer_N576": counts}
    return out


def l15_reference_state():
    """The 2026-11-18 run: complete, and the arms whose rows are reused are its arms."""
    cfg = json.loads((L15_REF_RUN / "config.json").read_text())
    done = json.loads((L15_REF_RUN / "main_execution_complete.json").read_text())
    images = sum(1 for _ in (L15_REF_RUN / "main" / "images").glob("*/COMMITTED.json"))
    assert done["status"] == "PASS" and done["requests"] == N_DIALOGUES * 3 * 4 and images == N_DIALOGUES, (done.get("requests"), images)
    assert all(a in cfg["phase_methods"]["main"] for a in L15_REUSED)
    return {"run": str(L15_REF_RUN.relative_to(ROOT)), "config_sha256": sha(L15_REF_RUN / "config.json"), "main_requests": done["requests"],
            "main_images_committed": images, "reused_methods": list(L15_REUSED), "main_methods_of_that_run": cfg["phase_methods"]["main"],
            "not_reused": "its Ours arm (llava15_kv_PYR-b20_packed_async) is the importance-row-order packed store"}


def freeze(top):
    import transformers
    top = Path(top)
    assert top.parent == ROOT / "runs" and top.name.startswith(RUN_PREFIX) and CONTRACT.is_file()
    assert not (top / "config.json").exists(), "already frozen"
    environment_check()
    l15_ref = l15_reference_state()
    backends = {m: Backend(m, top) for m in MODELS}
    now, changed, c1118 = frozen_source_check(backends)
    assert not any(changed.values()), ("a source file frozen by an earlier run changed", changed)
    assert not c1118["outside_allowed"], ("a file frozen by the 2026-11-18 run changed outside the approved list", c1118)
    top.mkdir(parents=True, exist_ok=True)
    results_dir(top).mkdir(parents=True, exist_ok=True)
    limit = int(os.environ.get("MTVQA_V2_DEV_LIMIT", "0")) if "_dev_" in top.name else 0
    manifest = build_manifest(limit)
    backends["next"].M.compact_json(top / "manifest.json", manifest)
    vectors = copy_vectors(top, backends)
    # ---- the v3 record's per-image geometry (LLaVA-NeXT store sizes); scripts/209 build_reference, read only on the v3 run
    t0 = time.time()
    v3_images = dict(manifest["v3_phase_images"], main=[d["image_id"] for d in manifest["dialogues"]])
    reference = backends["next"].M.N.build_reference(top, v3_images)
    reference["seconds"] = time.time() - t0
    atomic_json(top / "reference" / "summary.json", reference, replace=False)
    # ---- storage plan
    writes, largest = storage_estimate(top, backends, manifest)
    total = sum(w["bytes"]["total"] for w in writes.values())
    evidence = {m: EVIDENCE_BYTES_PER_IMAGE[m] * sum(len(manifest["phase_images"][ph]) for ph in PHASES) for m in MODELS}
    free = shutil.disk_usage(top).free
    plan = {"policy": "FRESH_IMAGE_STREAMING (image-major): one live image; stores built from the arms' own T1 of the image's dialogue -> "
                      "served -> audited -> committed -> run-local scratch deleted by exact SHA256 allowlist",
            "minimum_reserve_bytes": 30 * GiB, "peak_working_set_bytes": largest + 4 * GiB, "largest_image_bundle_bound_bytes": largest,
            "maximum_new_payload_bytes": 20 * GiB, "raw_and_evidence_growth_bound_bytes": 16 * GiB,
            "expected_ssd_write_bytes": {m: w["bytes"] for m, w in writes.items()}, "expected_ssd_write_total_bytes": total,
            "expected_ssd_write_detail": writes,
            "expected_ssd_write_note": "store builds only (recorded, not a gate); rows and evidence not included",
            "expected_evidence_bytes": evidence,
            "expected_evidence_note": "rows + evidence kept per committed image (estimate from earlier runs' committed image folders); never deleted",
            "free_bytes_at_freeze": free,
            "deletion_scope": "runs/<RUN>/<model>/scratch only (exact SHA allowlist after audit+commit; the stores of an interrupted image); "
                              "existing stores never deleted"}
    plan["required_free_bytes"] = plan["minimum_reserve_bytes"] + plan["peak_working_set_bytes"] + plan["raw_and_evidence_growth_bound_bytes"]
    plan["status"] = "PASS" if free >= plan["required_free_bytes"] else "BLOCKED_STORAGE"
    atomic_json(top / "storage_plan.json", plan, replace=False)
    if plan["status"] != "PASS":
        raise RuntimeError(f"BLOCKED_STORAGE: free {free} < required {plan['required_free_bytes']}")
    models = {}
    for m in MODELS:
        B = backends[m]
        sub = top / MODEL_DIR[m]; sub.mkdir()
        shutil.copyfile(top / "storage_plan.json", sub / "storage_plan.json")
        models[m] = {"label": MODEL_LABEL[m], "model": B.M.MODEL_ID, "revision": B.M.REVISION, "directory": MODEL_DIR[m],
                     "backend": f"scripts/{BACKEND_SCRIPT[m]}", "backend_sha256": sha(ROOT / "scripts" / BACKEND_SCRIPT[m]),
                     "tokenization": ("official: prompt with one space after <image> (scripts/222); ids compared with the original-LLaVA ids after every request"
                                      if m == "next" else "fast tokenizer on the prompt (scripts/206 = the path of the 2026-11-18 run)"),
                     "impress_official": B.SRC.OFFICIAL, "server_args": B.M.SERVER_ARGS,
                     "arms": {a: dict(B.SRC.ARMS[a]) for a in model_methods(m)}, "ours": OURS[m], "ours_repeat": OURS_REPEAT[m],
                     "store_kinds": {"raster": "FullLoad", B.NEW_KIND: "IMPRESS layout (IMPRESS and HyperInfer)", B.M.ORIG_KIND: "Ours (packed, original row order)"},
                     "phases": {ph: {"methods": PHASE_METHODS[m][ph], "dialogues": len(manifest["phase_dialogue_ids"][ph]),
                                     "images": len(manifest["phase_images"][ph]),
                                     "tokenization": TOK.TOKENIZATION_OFFICIAL if m == "next" else None} for ph in PHASES},
                     "vector": {k: v for k, v in vectors[m].items() if k != "layer_budgets"}, "layer_budgets": vectors[m]["layer_budgets"],
                     "reused_rows": l15_ref if m == "l15" else None}
    config = {"schema_version": SCHEMA, "dataset": DATASET, "seed": 1234, "greedy": True, "max_new_tokens": 16, "batch_size": 1,
              "cpu_threads": 2, "history_policy": "method_local_generated",
              "metric": "official ten-answer leave-one-out VQA score (mmimpress.mtvqa25k; scripts/209 enrich)",
              "auxiliary_metric": "case-insensitive: the same score with the prediction lower-cased (report only, not a gate)",
              "models": models, "model_order": list(MODELS), "phase_methods": PHASE_METHODS, "main_methods": {m: PHASE_METHODS[m]["main"] for m in MODELS},
              "hyperinfer_arms": {k: dict(v) for k, v in HYPER_ARMS.items()},
              "hyperinfer": {"module": "mmimpress/hyperinfer_v2.py", "module_sha256": sha(ROOT / "mmimpress/hyperinfer_v2.py"),
                             "request": "scripts/228 Backend.hyper_hit", "truncation": "reactive (the run of runs/mt_gqa_hyperinfer_v2_20261125T034057Z)"},
              "impress_in_main": False, "next_stopped_run_not_continued": str(NEXT_STOPPED_RUN.relative_to(ROOT)),
              "arm_order": manifest["arm_rotation"],
              "source_sha256": now, "frozen_files_of_earlier_runs_changed": changed, "files_changed_since_20261118_freeze": c1118,
              "contract_sha256": sha(CONTRACT), "port_table_sha256": sha(PORT_TABLE),
              "manifest_sha256": sha(top / "manifest.json"), "storage_plan_sha256": sha(top / "storage_plan.json"),
              "dataset_file_sha256": manifest["dataset_file_sha256"],
              "bootstrap": {"resamples": 10000, "seed": 1234, "unit": "image", "ci": 0.95},
              "resume_policy": "committed images skipped; an interrupted image restarts at its dialogue's T1 (one dialogue per image), its stores are rebuilt",
              "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
                              "numpy": np.__version__}}
    atomic_json(top / "config.json", config, replace=False)
    shutil.copy2(CONTRACT, top / "CONTRACT.md")
    atomic_json(top / "environment_before.json", {"python": sys.version, "torch": torch.__version__, "transformers": transformers.__version__,
                                                  "nvidia_smi": subprocess.check_output(["nvidia-smi"], text=True),
                                                  "pip_freeze": subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)})
    atomic_json(top / "protection_before.json", backends["next"].M.stat_inventory(top, top / "protection_before.tsv.gz"), replace=False)
    seconds = {m: {ph: manifest["expected_requests"][m][ph] * SECONDS_PER_REQUEST_PRIOR[m][ph] for ph in PHASES} for m in MODELS}
    total_s = sum(sum(v.values()) for v in seconds.values())
    prerun = {"written_before_any_measurement_utc": RAW_STATUS.utc(time.time()), "run": top.name,
              "expected_requests": manifest["expected_requests"],
              "expected_requests_total": sum(sum(v.values()) for v in manifest["expected_requests"].values()),
              "expected_ssd_write": {"bytes": {m: w["bytes"] for m, w in writes.items()}, "total_tb": total / 1e12,
                                     "per_model_tb": {m: w["bytes"]["total"] / 1e12 for m, w in writes.items()},
                                     "main_tb": {m: w["bytes"]["main"] / 1e12 for m, w in writes.items()},
                                     "per_main_image_mean_gb": {m: w["per_main_image_mean_bytes"] / 1e9 for m, w in writes.items()},
                                     "detail": writes, "note": plan["expected_ssd_write_note"]},
              "expected_evidence_gb": {m: v / 1e9 for m, v in evidence.items()},
              "expected_duration": {"seconds_per_request_prior": SECONDS_PER_REQUEST_PRIOR,
                                    "phase_hours": {m: {ph: s / 3600 for ph, s in v.items()} for m, v in seconds.items()},
                                    "total_hours": total_s / 3600 + 0.5, "total_days": (total_s / 3600 + 0.5) / 24,
                                    "basis": "seconds per request of the development rehearsal of 2026-11-29 (a few images per phase); tests, tokens, gate checks "
                                             "and the report add about 30 min"},
              "free_space": {"free_bytes": free, "free_gib": free / GiB, "required_free_bytes": plan["required_free_bytes"],
                             "largest_image_bundle_bytes": largest},
              "v3_reference": {k: reference.get(k) for k in ("status", "missing_count", "images_expected", "seconds")},
              "l15_reused_rows": l15_ref,
              "smart": RAW_STATUS.smart_snapshot(), "ssd_counters_at_freeze": RAW_STATUS._safe(RAW_STATUS.sectors),
              "ssd_temperature_at_freeze": RAW_STATUS.ssd_temperature()}
    atomic_json(results_dir(top) / "prerun.json", prerun)
    RAW_STATUS.update(top, expected_requests=prerun["expected_requests_total"], completed_requests=0,
                      expected_ssd_write_tb=round(total / 1e12, 2), expected_total_hours=round(prerun["expected_duration"]["total_hours"], 1),
                      eta_utc=RAW_STATUS.utc(time.time() + total_s + 1800), eta_note="pre-run estimate (see prerun.json)")
    print(json.dumps({"freeze": "PASS", "run": str(top), "expected": manifest["expected_requests"], "free_gib": free / GiB,
                      "expected_ssd_write_tb": total / 1e12, "expected_hours": prerun["expected_duration"]["total_hours"],
                      "v3_reference": reference.get("status"), "changed_since_1118": c1118["changed"]}), flush=True)


def verify_freeze(top):
    import transformers
    top = Path(top)
    config = json.loads((top / "config.json").read_text())
    now = source_hashes()
    changed = sorted(k for k, v in config["source_sha256"].items() if now.get(k) != v)
    if changed and not ("_dev_" in top.name and os.environ.get("MTVQA_V2_DEV_ALLOW_SOURCE_DRIFT") == "1"):
        raise RuntimeError("FROZEN_SOURCE_CONFIG_MISMATCH: " + repr(changed[:10]))
    if "_dev_" not in top.name and sha(CONTRACT) != config["contract_sha256"]:
        raise RuntimeError("FROZEN_CONTRACT_MISMATCH")
    if sha(top / "manifest.json") != config["manifest_sha256"] or sha(top / "storage_plan.json") != config["storage_plan_sha256"]:
        raise RuntimeError("FROZEN_MANIFEST_OR_STORAGE_PLAN_MISMATCH")
    if sha(DATA / "dialogues.json") != config["dataset_file_sha256"]:
        raise RuntimeError("FROZEN_DATASET_MISMATCH")
    for m in MODELS:
        v = config["models"][m]["vector"]
        if sha(top / "vectors" / v["file"]) != v["file_sha256"]:
            raise RuntimeError("FROZEN_VECTOR_MISMATCH: " + m)
    if config["phase_methods"] != PHASE_METHODS or config["hyperinfer_arms"] != {k: dict(v) for k, v in HYPER_ARMS.items()}:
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


def model_manifest(manifest, model):
    """The manifest as the harness of one model sees it (its own expected request counts)."""
    return dict(manifest, expected_requests=manifest["expected_requests"][model])


def run_stage(top, model, phase, resume):
    top = Path(top)
    config, manifest = verify_freeze(top)
    sub = top / MODEL_DIR[model]
    if phase == "main":      # the main phase is admitted only by the recorded gate decision of this model
        admit = json.loads((top / "gates" / f"{model}_admission.json").read_text())
        if admit["status"] != "PASS" or admit["config_sha256"] != config["_file_sha256"]:
            raise RuntimeError("MAIN_NOT_ADMITTED")
    if (sub / phase).exists() and not resume:
        raise FileExistsError("use --resume; previous artifacts preserved")
    B = Backend(model, top, expected=manifest["expected_requests"])
    M = B.M
    M.assert_gpu_exclusive()
    cfg = model_config(config, model)
    runner, servers = B.load(cfg)
    try:
        atomic_json(sub / f"{phase}_start_{time.strftime('%Y%m%dT%H%M%S')}.json",
                    {"started_unix": time.time(), "pid": os.getpid(), "resume": bool(resume), "boot_id": RAW_STATUS.boot_id(), "model": model,
                     "idle_synchronize_cost": H2.idle_synchronize_cost(), "ssd_temperature": RAW_STATUS.ssd_temperature(),
                     "free_bytes": shutil.disk_usage(top).free})
        receipt = M.run_phase(runner, servers, sub, phase, cfg, model_manifest(manifest, model))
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="runs/mtvqa_main_v2_<UTC>")
    p.add_argument("--stage", choices=("freeze",) + PHASES, required=True)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs" and top.name.startswith(RUN_PREFIX)
    if args.stage == "freeze":
        return freeze(top)
    return run_stage(top, args.model, args.stage, args.resume)


if __name__ == "__main__":
    main()
