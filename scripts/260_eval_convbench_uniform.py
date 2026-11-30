#!/usr/bin/env python3
"""ConvBench x {LLaVA-NeXT-7b, LLaVA-1.5-7b}: Ours with the uniform 25 % layer budget
(contract docs/convbench_uniform_contract.md).

Only Ours is measured in the main phase.  ReComp, FullLoad, IMPRESS and the earlier Ours (PyramidKV-style
allocation; an appendix reference row) are the recorded rows of the main experiment
(results/convbench_main_20261122T103401Z), HyperInfer the recorded rows of
results/convbench_hyperinfer_20261125T131424Z; the report pairs them by conversation and turn.

No method code is changed or added.  Where the code comes from:

* The ConvBench request loop is scripts/217 (the runner of the main experiment), loaded as a private module
  and used as it is: prompt rendering and the official-token-id check before every request, ``max_new_tokens``
  1024, turn 1 from pixels for every arm, the first arm of a store kind builds that store from its own turn 1,
  page cache dropped before every stored request, one committed document per conversation, the failure rule
  and the resume rule.  Its arm and phase tables come from this run's private copy of
  ``convbench_main_common`` (scripts/convbench_uniform_common.py).
* The harness of each model is the one scripts/217 imports (scripts/209 for LLaVA-NeXT, scripts/206 for
  LLaVA-1.5), in a fresh copy on which ``ours_uniform_common.apply`` has replaced the Ours vector constant by
  the existing uniform document and registered the uniform Ours arms.  Request, capture, writer and activation
  calls are the harness's own.

What this script adds: the evidence of the store checks (gates 1 and 2) in every committed conversation
document -- computed after the conversation's requests, while its stores still exist --, the
question-independence stage (gate 3), freeze and pre-run checks of this run.

Arms
  fullload      FullLoad                      (gate / pilot: the FullLoad store of gate 2, the same-session FullLoad)
  ours_sync     Ours, synchronous read        (gate 4)
  ours          Ours -- the only arm of the main phase
  ours_repeat   Ours, executed a second time  (gate 4)

Phases, per model: gate (4 conversations, 4 arms) -> pilot (40 conversations, 4 arms)
-> overflow (2 conversations, Ours; only if the pilot has no Ours input above 4096 tokens) -> main (577, Ours).

Stages: --stage freeze | prerun                              (no model)
        --stage gate | pilot | overflow | main  --model next | llava15
        --stage qindep --phase gate | pilot     --model next | llava15
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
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

import convbench_uniform_common as UCC  # noqa: E402
import llava_next_main_status as STATUS  # noqa: E402
import ours_uniform_common as UC  # noqa: E402

C = UCC.C
E = UCC.load_with_common("_convbench_uniform_runner", "217_eval_convbench_main.py")      # the ConvBench runner
GiB = 1 << 30
FREE_SPACE_FACTOR = E.FREE_SPACE_FACTOR


class Backend(E.Backend):
    """The backend of scripts/217 on the uniform harness, with this run's arms."""

    def __init__(self, model):
        with UCC.installed(model):      # scripts/217 loads the harness by name; here that name is the uniform copy
            super().__init__(model)
        mod, names = UCC.uniform_harness(model)
        assert self.B is mod and self.vector_source == UC.VECTOR_SOURCE[UCC.MODEL_KEY[model]]
        self.names = names
        self.ours_kind = names["kind"]
        assert (self.arms[C.OURS_SYNC], self.arms[C.OURS], self.arms[C.OURS_REPEAT]) == (names["sync"], names["ours"], names["repeat"])
        self.arms = {role: self.arms[role] for role in UCC.RUN_ROLES}
        for role in (C.OURS_SYNC, C.OURS, C.OURS_REPEAT):
            assert self.family(role) == "ours" and self.kind(role) == self.ours_kind
        assert self.family(C.FULL) == "fullload" and self.kind(C.FULL) == "raster"
        assert not any(UC.PYR_VECTOR[UCC.MODEL_KEY[model]] in arm for arm in self.arms.values())


# ------------------------------------------------- store evidence (gates 1, 2)
def store_evidence(be, scratch):
    """What gates 1 and 2 read, from the conversation's stores on disk (after its requests, before they are removed)."""
    scratch = Path(scratch)
    packed, raster = scratch / be.ours_kind, scratch / "raster"
    out = {"kind": be.ours_kind, "vector": be.names["vector"]}
    if not (packed / "meta.json").exists():
        return dict(out, status="MISSING", reason="the Ours store was not built")
    meta = json.loads((packed / "meta.json").read_text())
    out["counts"] = UC.counts_check(meta)
    out["layout_sha256"] = UCC.layout_sha256(meta)
    out["packed_sha256"] = meta["packed_sha256"]
    out["identity_ok"] = bool(meta.get("layer_budget_id") == be.names["vector"] and meta.get("row_order") == "original"
                              and meta.get("dataset") == "ConvBench" and meta.get("run_schema") == C.SCHEMA)
    if (raster / "meta.json").exists():
        t0 = time.perf_counter()
        out["rows_vs_fullload_store"] = UC.packed_rows_equal_raster(packed, raster)
        out["rows_vs_fullload_store"]["compare_ms"] = (time.perf_counter() - t0) * 1e3
    return out


_runner_run_conversation = E.run_conversation


def run_conversation(be, G, slow, conv, phase, res, attempt, tolerate, journal):
    """scripts/217's conversation, then the store evidence: the runner removes the stores only after the commit."""
    doc = _runner_run_conversation(be, G, slow, conv, phase, res, attempt, tolerate, journal)
    scratch = Path(res) / "scratch" / be.model / phase / C.safe_name(conv["conversation_id"])
    try:
        doc["uniform_store"] = store_evidence(be, scratch)
    except Exception as exc:      # noqa: BLE001  (recorded: the gate reads a missing or failed check as FAIL)
        doc["uniform_store"] = {"status": "ERROR", "error": repr(exc)[:500], "traceback": traceback.format_exc()[-2000:]}
    return doc


E.run_conversation = run_conversation      # the private copy of scripts/217 (this process only)


# ------------------------------------------------------- the recorded runs
def recorded_costs(model, index):
    """Per conversation, from the main experiment's record: bytes the store builds wrote and seconds the requests took."""
    out = {}
    for conv in index:
        doc = UCC.recorded_doc(model, conv["conversation_id"])
        assert doc is not None and not doc["failures"], conv["conversation_id"]
        kind = [k for k in doc["stores"] if k.startswith("packedorig_")]
        assert len(kind) == 1, kind
        s_ours, s_full = doc["stores"][kind[0]], doc["stores"]["raster"]
        store_s = lambda s: (float(s["service_persistence_ms"]) + float(s.get("activation_ms") or 0.0)) / 1000      # noqa: E731
        e2e = {r: sum(x["request_e2e_ms"] for x in doc["rows"] if x["role"] == r) / 1000 for r in (C.RECOMP, C.FULL, C.IMP, C.OURS)}
        stores_all = sum(store_s(s) for s in doc["stores"].values())
        out[conv["conversation_id"]] = {
            "write_ours": int(s_ours["os_write_bytes"]), "write_fullload": int(s_full["os_write_bytes"]),
            "disk_ours": int(doc["store_bytes_on_disk"][kind[0]]), "disk_fullload": int(doc["store_bytes_on_disk"]["raster"]),
            "e2e_ours_s": e2e[C.OURS], "e2e_fullload_s": e2e[C.FULL], "store_ours_s": store_s(s_ours), "store_fullload_s": store_s(s_full),
            "other_s_per_request": max(0.0, float(doc["seconds"]) - sum(e2e.values()) - stores_all) / 12,
            "ours_largest_input": max(x["input_tokens"] for x in doc["rows"] if x["role"] == C.OURS)}
    return out


def phase_estimate(costs, cids, roles, qindep=False):
    """(bytes written, seconds) a phase is expected to take: FullLoad arm = recorded FullLoad, every Ours arm = recorded Ours(PYR)
    (the uniform store has the size of the earlier Ours store); ``qindep``: three more Ours stores and turn-1 requests per conversation."""
    writes = seconds = 0.0
    for cid in cids:
        c = costs[cid]
        n_ours = sum(r != C.FULL for r in roles)
        writes += c["write_ours"] + (c["write_fullload"] if C.FULL in roles else 0)
        seconds += (n_ours * c["e2e_ours_s"] + c["store_ours_s"] + 3 * len(roles) * c["other_s_per_request"]
                    + ((c["e2e_fullload_s"] + c["store_fullload_s"]) if C.FULL in roles else 0.0))
        if qindep:
            writes += UCC.QINDEP_QUESTIONS * c["write_ours"]
            seconds += UCC.QINDEP_QUESTIONS * (c["e2e_ours_s"] / 3 + c["store_ours_s"])
    return int(writes), float(seconds)


# ---------------------------------------------------------------- freeze
def freeze_checks():
    """Everything the freeze asserts before a config is written.  Returns (models, changed, main config, current source hashes)."""
    import transformers
    G = E.gen_module()
    main_cfg = json.loads((UCC.MAIN_RUN / "config.json").read_text())
    hyper_cfg = json.loads((UCC.HYPER_RUN / "config.json").read_text())
    now = C.source_hashes()
    changed = {"convbench_main": sorted(k for k, v in main_cfg["source_sha256"].items() if now.get(k) != v),
               "convbench_hyperinfer": sorted(k for k, v in hyper_cfg["source_sha256"].items() if not C.REPORT_SCRIPT.match(k) and now.get(k) != v)}
    assert not any(changed.values()), ("a source file frozen by an earlier run changed", changed)
    for name, cfg in (("convbench_main", main_cfg), ("convbench_hyperinfer", hyper_cfg)):
        env = cfg["environment"]
        assert (transformers.__version__, torch.__version__, np.__version__, sys.executable) == (
            env["transformers"], env["torch"], env["numpy"], env["executable"]), f"not the environment of {name}"
    assert C.sha(C.INDEX) == main_cfg["index_sha256"] == hyper_cfg["index_sha256"]
    assert C.sha(C.ALIGN_DOC) == main_cfg["alignment_doc_sha256"] and C.sha(UCC.MAIN_CONTRACT) == main_cfg["contract_sha256"]
    # ---- the earlier runs are complete (their rows and judgments are what the report reads)
    assert json.loads((UCC.MAIN_RUN / "status.json").read_text())["stage"] == "done"
    models = {}
    for model in C.MODELS:
        key = UCC.MODEL_KEY[model]
        assert (UCC.MAIN_RUN / model / "main" / "DONE.json").exists() and (UCC.MAIN_RUN / "judge" / model / "DONE").exists()
        assert (UCC.HYPER_RUN / model / "main" / "DONE.json").exists()
        identity = json.loads((UCC.HYPER_RUN / "gates" / model / "identity.json").read_text())
        reference = E.reference_checks(E.Backend(model))      # the unmodified harness is the code and the settings of its reference runs
        old_be = E.Backend(model)
        be = Backend(model)
        assert be.B is not old_be.B, "the uniform harness must be its own copy"
        d = be.describe()
        old = main_cfg["models"][model]
        for k in ("model_id", "revision", "server_args", "impress"):
            assert d[k] == old[k], (model, k)
        assert {k: v for k, v in d["readahead"].items() if k not in (be.names["ours"], be.names["repeat"])} == old["readahead"], model
        assert d["arms"][C.FULL] == old["arms"][C.FULL] and d["store_kinds"][C.FULL] == old["store_kinds"][C.FULL] == "raster"
        for role in (C.OURS_SYNC, C.OURS, C.OURS_REPEAT):      # the uniform arm = the recorded arm, except the store kind (and the arm id)
            new_arm, old_arm = d["arms"][role], old["arms"][role]
            assert UC.PYR_VECTOR[key] in old_arm["backend_arm"] and old_arm["kind"] == f"packedorig_{UC.PYR_VECTOR[key]}"
            assert {k: v for k, v in new_arm.items() if k not in ("backend_arm", "kind")} == {k: v for k, v in old_arm.items() if k not in ("backend_arm", "kind")}
            assert new_arm["kind"] == be.ours_kind == UC.ORIG_KIND[key]
            assert d["readahead"].get(new_arm["backend_arm"], "none") == old["readahead"].get(old_arm["backend_arm"], "none")
        assert d["vector"] == {"id": UC.VECTOR[key], "file": str(UC.VECTOR_SOURCE[key].relative_to(ROOT)), "file_sha256": UC.VECTOR_FILE_SHA[key],
                               "ratio_sha256": UC.RATIO_SHA}
        assert old["vector"]["id"] == UC.PYR_VECTOR[key]
        docs = be.docs()
        assert list(docs) == [UC.VECTOR[key]] and docs[UC.VECTOR[key]]["layer_keep_ratios"] == [UC.RATIO] * UC.NUM_LAYERS
        models[model] = dict(d, reference_checks=reference, render_after_image=G.OFFICIAL_RENDER[model][0], render_after_eos=G.OFFICIAL_RENDER[model][1],
                             ours_arms=dict(be.names), replaces_vector=UC.PYR_VECTOR[key],
                             hyperinfer_quality_source={"identity_status": identity["status"], "judge_needed": identity["judge_needed"]})
    assert G.NOMINAL_CAP == C.MAX_NEW
    return models, changed, main_cfg, hyper_cfg, now


def freeze(res):
    import transformers
    res = Path(res)
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX) and C.CONTRACT.is_file()
    if (res / "config.json").exists():
        raise FileExistsError("config.json exists: the run is already frozen")
    index, index_sha = C.load_index()
    models, changed, main_cfg, hyper_cfg, now = freeze_checks()
    costs = {m: recorded_costs(m, index) for m in C.MODELS}
    bundle = max(c["disk_fullload"] + (UCC.QINDEP_QUESTIONS + 1) * c["disk_ours"] for m in C.MODELS for c in costs[m].values())
    config = {
        "schema": C.SCHEMA, "frozen_utc": C.utc(), "contract": str(C.CONTRACT.relative_to(ROOT)), "contract_sha256": C.sha(C.CONTRACT),
        "main_contract_sha256": C.sha(UCC.MAIN_CONTRACT), "alignment_doc_sha256": C.sha(C.ALIGN_DOC), "index_sha256": index_sha,
        "main_run": {"run": str(UCC.MAIN_RUN.relative_to(ROOT)), "config_sha256": C.sha(UCC.MAIN_RUN / "config.json"),
                     "rows": "ReComp, FullLoad, IMPRESS, Ours (PyramidKV-style allocation; appendix reference row)"},
        "hyperinfer_run": {"run": str(UCC.HYPER_RUN.relative_to(ROOT)), "config_sha256": C.sha(UCC.HYPER_RUN / "config.json"), "rows": "HyperInfer"},
        "frozen_files_of_earlier_runs_changed": changed,
        "ours": {"importance": "image-only VisionZip (CLIP penultimate-layer CLS-to-patch attention of the turn-1 vision forward)",
                 "layer_budget": "uniform: k_l = ceil(0.25 * N) in every decoder layer", "row_order": "original", "store": "packed",
                 "read": "asynchronous (layer_stream)", "changed_against_the_earlier_ours": "the layer budget vector only",
                 "swap": "scripts/ours_uniform_common.py apply() on a fresh copy of the harness module"},
        "models": models, "model_order": list(C.MODELS),
        "phase_roles": UCC.PHASE_ROLES, "display": UCC.DISPLAY,
        "generation": main_cfg["generation"],
        "judge": {"cap": C.JUDGE_CAP, "script": "scripts/262_convbench_uniform_judge.py (the functions of scripts/219 and scripts/214)", "view": "capN",
                  "rule": "every Ours answer of the main phase is judged with the frozen judge and an empty cache of this run; the recorded judgments of "
                          "the other methods are read from the earlier runs",
                  "check": f"gate 7: {UCC.JUDGE_CHECK_CONVERSATIONS} pilot conversations per model, the recorded Ours answers of the main experiment judged "
                           "again with an empty cache: winner, parse stage and judgment text equal to the recorded judgment, character for character"},
        "question_independence": {"phases": list(UCC.QINDEP_PHASES), "questions_per_conversation": UCC.QINDEP_QUESTIONS},
        "statistics": {"unit": "conversation", "resamples": UC.RESAMPLES, "seed": UC.SEED, "ci": 0.95},
        "phases": {"gate": {"ordinals": list(C.GATE_ORDINALS), "roles": UCC.GATE_ROLES},
                   "pilot": {"ordinals": list(C.PILOT_ORDINALS), "roles": UCC.PILOT_ROLES},
                   "overflow": {"roles": UCC.MAIN_ROLES, "selection": "after the pilot: only when the pilot has no Ours input above 4096 tokens"},
                   "main": {"ordinals": "0..576 (index order)", "roles": UCC.MAIN_ROLES}},
        "conversation_ids": {"gate": [index[o]["conversation_id"] for o in C.GATE_ORDINALS],
                             "pilot": [index[o]["conversation_id"] for o in C.PILOT_ORDINALS]},
        "arm_rotation": "arm order of a conversation = the phase's arm list rotated by (index ordinal % number of arms)",
        "expected_requests": {"gate_per_model": 4 * 3 * len(UCC.GATE_ROLES), "pilot_per_model": 40 * 3 * len(UCC.PILOT_ROLES),
                              "main_per_model": C.N_CONV * 3, "main_total": 2 * C.N_CONV * 3},
        "failure_policy": main_cfg["failure_policy"],
        "storage": {"largest_bundle_bytes_bound": int(bundle), "free_space_factor": FREE_SPACE_FACTOR, "required_free_bytes": int(FREE_SPACE_FACTOR * bundle),
                    "bound": "the largest FullLoad store + four Ours stores (one served, three of the question-independence stage) of one conversation, "
                             "sizes from the main experiment's record",
                    "policy": "one live conversation; its stores are deleted when it is committed", "deletion_scope": "results/<run>/scratch only"},
        "source_sha256": now,
        "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
                        "numpy": np.__version__},
    }
    C.atomic_json(res / "config.json", config)
    shutil.copy2(C.CONTRACT, res / "CONTRACT.md")
    (res / "vectors").mkdir(exist_ok=True)
    for model in C.MODELS:      # a copy for the record; the harness reads the existing document itself
        src = UC.VECTOR_SOURCE[UCC.MODEL_KEY[model]]
        shutil.copyfile(src, res / "vectors" / src.name)
    print(json.dumps({"freeze": "PASS", "run": str(res), "source_files": len(now), "reference_checks": {m: models[m]["reference_checks"] for m in models}}),
          flush=True)


# ---------------------------------------------------------------- prerun
def prerun(res):
    """Checks before any GPU measurement; writes <res>/prerun.json."""
    res = Path(res)
    config = UCC.verify_freeze(res)
    index, _ = C.load_index()
    started = time.time()
    limit = C.dev_limit(res)
    writes, seconds, costs = {}, {}, {}
    for model in C.MODELS:
        costs[model] = recorded_costs(model, index)
        ids = {ph: [c["conversation_id"] for c in C.phase_conversations(res, model, ph, index)] for ph in ("gate", "pilot", "main")}
        longest = sorted(costs[model], key=lambda c: -costs[model][c]["ours_largest_input"])[:C.OVERFLOW_CONVERSATIONS]
        est = {ph: phase_estimate(costs[model], ids[ph], UCC.PHASE_ROLES[ph], qindep=ph in UCC.QINDEP_PHASES) for ph in ids}
        est["overflow_if_run"] = phase_estimate(costs[model], longest, UCC.PHASE_ROLES["overflow"])
        writes[model] = {ph: e[0] for ph, e in est.items()}
        writes[model]["total"] = int(sum(writes[model].values()))
        seconds[model] = {ph: e[1] + 120 for ph, e in est.items()}      # + model loading
        seconds[model]["judge"] = E.ALIGN_JUDGE_SECONDS_PER_ANSWER_SET * (len(ids["main"]) / C.N_CONV)
        seconds[model]["total"] = float(sum(seconds[model].values()))
    total = sum(writes[m]["total"] for m in C.MODELS)
    fixed = 1500      # the test suites of both environments, the judge check, gate checks, the file inventories and the reports
    total_s = sum(seconds[m]["total"] for m in C.MODELS) + fixed
    free = shutil.disk_usage(res).free
    required = int(config["storage"]["required_free_bytes"])
    recorded = {m: {"conversations": len(costs[m]),
                    "ours_requests_above_4096": sum(1 for conv in index for r in UCC.recorded_doc(m, conv["conversation_id"])["rows"]
                                                    if r["role"] == C.OURS and r["status"] == "ok" and r["input_above_4096"]),
                    "ours_store_write_gb_mean": float(np.mean([c["write_ours"] for c in costs[m].values()]) / 1e9),
                    "ours_seconds_per_conversation_mean": float(np.mean([c["e2e_ours_s"] + c["store_ours_s"] for c in costs[m].values()]))}
                for m in C.MODELS}
    smart = STATUS.smart_snapshot()
    blocking = []
    if free < required:
        blocking.append(f"free space {free} B is below {FREE_SPACE_FACTOR} x the largest per-conversation store bundle ({required} B)")
    # (size, mtime) of every file of results/, runs/ and kvstore* outside this run: compared again when the run ends
    protection = E.Backend("next").B.stat_inventory(res, res / "protection_before.tsv.gz")
    C.atomic_json(res / "protection_before.json", protection)
    doc = {
        "written_before_any_gpu_measurement_utc": C.utc(), "run": res.name, "status": "PASS" if not blocking else "BLOCKED", "blocking": blocking,
        "rehearsal_limit": limit or None,
        "expected_requests": {m: {"gate": 4 * 3 * len(UCC.GATE_ROLES), "pilot": 40 * 3 * len(UCC.PILOT_ROLES), "main": C.N_CONV * 3} for m in C.MODELS},
        "expected_ssd_write": {
            "definition": "per conversation, the bytes the store builds wrote in the main experiment for the same conversation: the Ours packed store "
                          "(the uniform store has the size of the earlier Ours store) and, in the gate and pilot phases, the FullLoad store and three "
                          "more Ours stores of the question-independence stage. Request rows, status files and the judge cache are not included.",
            "bytes": writes, "total_bytes": int(total), "total_tb": total / 1e12, "per_model_tb": {m: writes[m]["total"] / 1e12 for m in C.MODELS}},
        "expected_duration": {
            "seconds": seconds, "fixed_seconds": fixed, "total_hours": total_s / 3600,
            "judge_hours_per_model": E.ALIGN_JUDGE_SECONDS_PER_ANSWER_SET / 3600,
            "basis": "per conversation: the recorded seconds of the Ours requests (x number of Ours arms) and of the FullLoad requests, the recorded "
                     "store writing and activation seconds, and the main experiment's remaining seconds per request; judging one answer set "
                     "(577 x 3 judgments) took 3.6 h in the alignment run and is included once per model"},
        "free_space": {"free_bytes": free, "free_gib": free / GiB, "required_free_bytes": required,
                       "rule": f"do not start when free space < {FREE_SPACE_FACTOR} x the largest per-conversation store bundle; rechecked before every conversation",
                       "ok": free >= required},
        "smart": smart, "ssd_counters_at_prerun": STATUS._safe(STATUS.sectors), "ssd_temperature_at_prerun": STATUS.ssd_temperature(),
        "recorded_main_experiment": recorded,
        "protection_inventory": {"file": "protection_before.json", "files": protection["files"], "sha256": protection["sha256"]},
        "seconds": time.time() - started}
    C.atomic_json(res / "prerun.json", doc)
    C.atomic_json(res / "prerun_receipt.json", {"status": doc["status"], "blocking": blocking, "prerun_sha256": C.sha(res / "prerun.json"),
                                                "config_sha256": config["_file_sha256"], "at_utc": C.utc()})
    STATUS.update(C.res_rel(res), expected_ssd_write_tb=round(total / 1e12, 3), expected_total_hours=round(total_s / 3600, 1),
                  smart=smart["status"], prerun=doc["status"], eta_utc=C.utc(time.time() + total_s), eta_note="pre-run estimate (see prerun.json)")
    print(json.dumps({"prerun": doc["status"], "blocking": blocking, "expected_ssd_write_tb": round(total / 1e12, 3),
                      "hours": round(total_s / 3600, 1), "free_gib": round(free / GiB, 1), "smart": smart["status"]}), flush=True)
    return doc


# -------------------------------------------------- question independence
def qindep_path(res, model, phase):
    return Path(res) / "gates" / model / f"qindep_{phase}_evidence.json"


def stage_qindep(res, model, phase, config):
    """Gate 3 evidence (GPU): for every conversation of the phase, three new turn-1 pixel requests -- the run's own turn-1
    prompt with each of the conversation's three questions -- each build an Ours store through the run's own capture and
    writer calls.  Recorded per conversation: whether the per-layer index tables, row counts, byte table, file set and every
    metadata field except the record of the capturing request are identical across the three stores, and whether the layout
    equals the layout of the store the phase committed.  The K/V payload bytes are recorded, not judged."""
    from mmimpress.packed_store import PACKED_NAME
    from transformers import AutoTokenizer
    res = Path(res)
    out_path = qindep_path(res, model, phase)
    if out_path.exists():
        print(json.dumps({"qindep": "SKIP (recorded)", "model": model, "phase": phase})); return
    if not C.phase_complete(res, model, phase):
        raise SystemExit(f"the {phase} phase of {model} is not complete")
    index, _ = C.load_index()
    convs = C.phase_conversations(res, model, phase, index)
    docs = C.committed(res, model, phase, index)
    be = Backend(model)
    E.wait_for_gpu(be, res, f"qindep_{phase}")
    be.load()
    be.servers["base"].max_new_tokens = 16      # the store is captured from the prefill of the turn-1 prompt; the answer length does not enter it
    G = E.gen_module()
    slow = AutoTokenizer.from_pretrained(be.tokenizer_source(), use_fast=False, legacy=True)
    tokenizer, image_token_id = be.runner.processor.tokenizer, int(be.runner.image_token_id)
    rel = C.res_rel(res)
    items = []
    try:
        for n, conv in enumerate(convs):
            cid = conv["conversation_id"]
            committed = (docs[cid].get("uniform_store") or {})
            questions = []
            for t in conv["turns"]:
                if t["question"] not in questions:
                    questions.append(t["question"])
            assert len(questions) >= UCC.QINDEP_QUESTIONS, (cid, questions)
            questions = questions[:UCC.QINDEP_QUESTIONS]
            scratch = res / "scratch" / model / "qindep" / phase / C.safe_name(cid)
            E.remove_tree(res, scratch)      # left by an interrupted earlier execution of this stage
            scratch.mkdir(parents=True)
            metas, files, prompt_tokens, digests = [], [], [], []
            be.B.assert_gpu_exclusive()
            for i, q in enumerate(questions):
                prompt = E.render(G, model, [q], [])
                ok, n_ids = E.token_check(G, tokenizer, slow, image_token_id, prompt, G.canonical_prompt([q], []))
                assert ok, f"official token check failed for {cid} question {i}"
                result, diag = be.pixel(ROOT / conv["image_path"], lambda p=prompt: (p, "", []), be.ours_kind)
                assert diag["prompt"] == prompt
                source = {"dialog_id": cid, "method_id": be.arms[C.OURS], "physical_execution_id": f"qindep-{C.safe_name(cid)}-{i}",
                          "logical_request_id": f"qindep:{res.name}:{model}:{phase}:{cid}:q{i}", "role": C.OURS}
                be.persist(result, diag, scratch / f"q{i}", str(conv["image_id"]), be.ours_kind, source, scratch / f"q{i}_turn1_stats.npz")
                result.pop("captured_past_key_values", None)
                del result, diag
                meta = json.loads((scratch / f"q{i}" / "meta.json").read_text())
                metas.append(meta); files.append(sorted(p.name for p in (scratch / f"q{i}").iterdir()))
                prompt_tokens.append(int(n_ids)); digests.append(meta["packed_sha256"])
            left = be.dirty()
            assert not left, left
            judged = UC.layouts_equal(metas, files)
            layout = UCC.layout_sha256(metas[0])
            same_as_committed = committed.get("layout_sha256") == layout
            counts = [UC.counts_check(m)["status"] for m in metas]
            payloads = [np.fromfile(scratch / f"q{i}" / PACKED_NAME, dtype=np.uint16) for i in range(len(questions))]
            pairs = []
            for i in range(len(questions)):
                for j in range(i + 1, len(questions)):
                    neq = int((payloads[i] != payloads[j]).sum())
                    pairs.append({"questions": [i, j], "prompt_tokens": [prompt_tokens[i], prompt_tokens[j]],
                                  "equal_prompt_length": prompt_tokens[i] == prompt_tokens[j], "payload_equal": digests[i] == digests[j],
                                  "fraction_of_fp16_elements_that_differ": neq / int(payloads[i].size)})
            del payloads
            good = judged["status"] == "PASS" and same_as_committed and all(c == "PASS" for c in counts)
            items.append(dict(judged, conversation_id=cid, questions=questions, prompt_tokens=prompt_tokens, layout_sha256=layout,
                              layout_equal_to_committed_store=bool(same_as_committed), uniform_counts=counts,
                              reported_payload={"packed_sha256": digests, "committed_packed_sha256": committed.get("packed_sha256"),
                                                "all_payloads_equal": len(set(digests)) == 1, "pairs": pairs},
                              status="PASS" if good else "FAIL"))
            E.remove_tree(res, scratch)
            torch.cuda.empty_cache()
            STATUS.update(rel, stage=f"{model}_qindep_{phase}", qindep_conversations_done=n + 1, qindep_conversations_total=len(convs))
            print(json.dumps({"qindep": phase, "model": model, "conversation": cid, "status": items[-1]["status"], "prompt_tokens": prompt_tokens,
                              "payload_equal_pairs": [p["payload_equal"] for p in pairs]}), flush=True)
    finally:
        be.close()
    doc = {"phase": phase, "model": model, "conversations": items, "conversation_count": len(items), "conversations_expected": len(convs),
           "pass_count": sum(x["status"] == "PASS" for x in items), "questions_per_conversation": UCC.QINDEP_QUESTIONS,
           "config_sha256": config["_file_sha256"], "at_utc": C.utc()}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    C.atomic_json(out_path, doc)
    print(json.dumps({"qindep": phase, "model": model, "conversations": len(items), "pass": doc["pass_count"]}), flush=True)


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True, help="results/convbench_uniform_<UTC>")
    p.add_argument("--stage", choices=("freeze", "prerun", "qindep") + UCC.PHASES, required=True)
    p.add_argument("--model", choices=C.MODELS)
    p.add_argument("--phase", choices=UCC.QINDEP_PHASES)
    args = p.parse_args()
    res = args.res.resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    if args.stage == "freeze":
        return freeze(res)
    if args.stage == "prerun":
        doc = prerun(res)
        sys.exit(0 if doc["status"] == "PASS" else 1)
    if args.model is None:
        p.error("--model is required for a request phase")
    config = UCC.verify_freeze(res)
    receipt = C.read_json(res / "prerun_receipt.json") or {}
    if receipt.get("status") != "PASS" or receipt.get("config_sha256") != config["_file_sha256"]:
        raise RuntimeError("PRERUN_NOT_PASSED")
    if args.stage == "qindep":
        if args.phase is None:
            p.error("--phase is required for the question-independence stage")
        return stage_qindep(res, args.model, args.phase, config)
    phase, model = args.stage, args.model
    if phase == "main":      # the main phase is admitted only by the recorded gate decision of this model
        admit = C.read_json(res / "gates" / model / "admission.json") or {}
        if admit.get("status") != "PASS" or admit.get("config_sha256") != config["_file_sha256"]:
            raise RuntimeError("MAIN_NOT_ADMITTED")
    if C.phase_complete(res, model, phase):
        print(json.dumps({"phase": phase, "model": model, "status": "already complete"}))
        return
    be = Backend(model)
    E.wait_for_gpu(be, res, phase)
    be.load()
    C.append_jsonl(res / "process_log.jsonl", {"event": "phase_process_start", "model": model, "phase": phase, "pid": os.getpid(),
                                               "boot_id": C.boot_id(), "at_utc": C.utc(), "ssd_temperature": STATUS.ssd_temperature()})
    try:
        E.run_phase(be, res, phase, config)
    except E.FatalState as exc:
        STATUS.update(C.res_rel(res), last_error={"stage": f"{model}_{phase}", "error": repr(exc)[:500], "at_utc": C.utc(),
                                                  "note": "process state not clean after a failed request; the phase process is restarted"})
        print(json.dumps({"fatal_state": repr(exc)[:500]}), flush=True)
        os._exit(75)
    except BaseException as exc:
        STATUS.update(C.res_rel(res), last_error={"stage": f"{model}_{phase}", "error": repr(exc)[:500], "at_utc": C.utc()})
        print(json.dumps({"error": repr(exc)[:1000], "traceback": traceback.format_exc()[-3000:]}), flush=True)
        raise
    finally:
        be.close()


if __name__ == "__main__":
    main()
