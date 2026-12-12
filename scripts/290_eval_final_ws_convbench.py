#!/usr/bin/env python3
"""ConvBench x {LLaVA-NeXT-7b, LLaVA-1.5-7b} in the final configuration (contract docs/final_ws_convbench_contract.md):
FullLoad, HyperInfer and Ours measured again with ``gpu_copy="worker_stream"`` and every float16 -> bfloat16
conversion on the GPU; the three arms alternate inside every conversation.  IMPRESS is not measured.  ReComp does
not read the SSD: its recorded rows are used (the pilot runs a same-session ReComp arm as a reference only).

No method code is changed or added.  Where the code comes from:

* The ConvBench request loop is scripts/217 (the runner of the main experiment), loaded as a private module and
  used as it is: prompt rendering and the official-token-id check before every request, ``max_new_tokens`` 1024,
  turn 1 from pixels for every arm, the first arm of a store kind builds that store from its own turn 1, page cache
  dropped before every stored request, one committed document per conversation, the failure rule and the resume
  rule.  Its arm and phase tables come from this run's private copy of ``convbench_main_common``
  (scripts/final_ws_convbench_common.py).
* The harness of each model is the uniform harness of the ConvBench uniform run (scripts/convbench_uniform_common
  ``uniform_harness``: a fresh copy of scripts/209 / scripts/206 with the uniform 25 % Ours arms).
* Every stored request passes ``Backend.dispatch`` of scripts/276 (README 62) -- the copy rule and the conversion
  location of the arm around the unchanged request of its family (FullLoad / Ours: the harness's stored request;
  HyperInfer: scripts/228 ``hyper_hit``, scripts/225 ``hyper_request``) -- through an object that only carries the
  harness module and the arm table.  The arm table is the one of scripts/287 (the MT-GQA runs of this work): the
  same sixteen arms, ``mmimpress/gpu_copy.py`` as it is.

What this script adds: the mapping of this run's roles to those arms, the per-request check that a stored request
ran with the copy rule of its arm, three extra fields in a row (as scripts/231), freeze and pre-run estimate.

Phases, per model: gate (4 conversations, 16 arms) -> pilot (40 conversations, 16 arms) -> main (577, 3 arms).

Stages: --stage freeze | prerun                       (no model)
        --stage gate | pilot | main  --model next | llava15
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

import convbench_uniform_common as UCC  # noqa: E402  (the uniform harness; its own tables are not used)
import final_ws_convbench_common as FWC  # noqa: E402
import llava_next_main_status as STATUS  # noqa: E402
from mmimpress import gpu_copy as GC  # noqa: E402
from mmimpress import impress_official  # noqa: E402

C = FWC.C
E = FWC.load_with_common("_final_ws_convbench_runner", "217_eval_convbench_main.py")       # the ConvBench runner
F = E.load_script("_final_ws_convbench_mtgqa_arms", "287_eval_final_ws_mtgqa.py")          # the arm table of the MT-GQA runs
G, UC = F.G, F.UC                                                                         # scripts/276 (README 62), ours_uniform_common
GiB = 1 << 30
FREE_SPACE_FACTOR = E.FREE_SPACE_FACTOR
WS, MAIN = GC.WORKER_STREAM, GC.MAIN_THREAD
PUBLIC_COMMIT = G.PUBLIC_COMMIT


def role_arms(model):
    """role -> (backend arm, its entry of scripts/287's arm table): the arm at the same position of the table."""
    specs = F.ARMS[FWC.MODEL_KEY[model]]
    assert len(specs) == len(FWC.ROLE_ORDER)
    out = {}
    for role, (arm, s) in zip(FWC.ROLE_ORDER, specs.items()):
        assert s["method"] == FWC.METHOD_OF[role], (role, arm)
        out[role] = (arm, s)
    for fam, r in FWC.ROLES.items():
        for part, role in r.items():
            arm, s = out[role]
            assert s["family"] == fam, (role, arm)
            want = {"final": (WS, fam == "hyperinfer", False), "repeat": (WS, fam == "hyperinfer", False), "nan": (WS, fam == "hyperinfer", True),
                    "main_thread": (MAIN, False, False), "gpuconv": (MAIN, True, False), "reference": (MAIN, False, False)}[part]
            assert (s["gpu_copy"], s["convert_on_gpu"], s["nan"]) == want, (role, arm)
    return out


class Requests(G.Backend):
    """``dispatch`` of scripts/276 (and, below it, ``dispatch`` / ``hyper_request`` of scripts/225 and ``hyper_hit`` of
    scripts/228), bound to one model's harness module.  The parents' ``__init__`` (the MT-GQA phase tables, status and
    audit) is not run: those methods read only ``SRC``, ``_stored_request``, ``spec`` and ``_cache_write``."""

    def __init__(self, src, spec):      # noqa: D401  (deliberately does not call the parents)
        from mmimpress.serve import PrefixCache
        self.SRC = src
        self._stored_request = src.stored_request
        self.spec = spec
        self._cache_write = PrefixCache.write


class Backend(E.Backend):
    """The backend of scripts/217 on the uniform harness, with this run's roles; stored requests go through
    scripts/276's dispatcher."""

    def __init__(self, model):
        with UCC.installed(model):      # scripts/217 loads the harness by name; here that name is the uniform copy
            super().__init__(model)
        mod, names = UCC.uniform_harness(model)
        key = FWC.MODEL_KEY[model]
        B = self.B
        assert B is mod and self.vector_source == UC.VECTOR_SOURCE[key] and names["ours"] == UC.OURS[key]
        assert self.arms[C.RECOMP] == F.RECOMP and self.arms[C.FULL] == F.FULL and self.arms[C.OURS] == names["ours"]
        self.names, self.ours_kind = names, names["kind"]
        table = role_arms(model)
        self.spec = {arm: s for arm, s in table.values()}
        hs = F.H228.HYPER_ARMS[F.HYPER]
        # the HyperInfer arm entry scripts/225 adds to the harness' arm table (same fields, same values; as scripts/231)
        B.ARMS[F.HYPER] = {"family": "hyperinfer", "kind": B.NEW_KIND, "async": hs["kv_prefetch"] != "sync", "display": hs["display"],
                           "ratio": float(impress_official.KEEP_RATIO)}
        for arm, s in self.spec.items():      # as scripts/276: an arm uses the entry of the existing arm it is based on
            base = B.ARMS[s["base"]]
            assert base["family"] == s["family"], arm
            if s["family"] != "recompute":
                assert base["async"] is True, arm
            if arm not in B.ARMS:
                B.ARMS[arm] = dict(base, display=s["display"])
            assert {k: v for k, v in B.ARMS[arm].items() if k != "display"} == {k: v for k, v in base.items() if k != "display"}, arm
            if s["base"] in B.READAHEAD:
                B.READAHEAD[arm] = B.READAHEAD[s["base"]]
            if s["family"] == "hyperinfer":
                assert F.H228.HYPER_ARMS[arm]["kv_prefetch"] == "async" and F.H228.HYPER_ARMS[arm]["nan"] == s["nan"], arm
        assert B.READAHEAD["max_ahead"] is None
        self.arms = {role: arm for role, (arm, s) in table.items()}
        assert self.family(FWC.FULL_WS) == "fullload" and self.kind(FWC.FULL_WS) == "raster"
        assert self.family(FWC.HYPER_FINAL) == "hyperinfer" and self.kind(FWC.HYPER_FINAL) == B.NEW_KIND
        assert self.family(FWC.OURS_WS) == "ours" and self.kind(FWC.OURS_WS) == self.ours_kind
        assert self.kind(C.RECOMP) == "none"
        self.requests = Requests(B, self.spec)

    def load(self):
        warm = super().load()
        GC.copier_for(self.runner.model.device)
        self.host_classes = GC.warm_host_allocator()
        return warm

    def stored(self, ctx, factory, role, image_id, store_path):
        arm = self.arms[role]
        s = self.spec[arm]
        result, diag = self.requests.dispatch(self.runner, self.servers, ctx, factory, arm, image_id, store_path)
        g, rec = result.get("gpu_copy_stats") or {}, result.get("gpu_copy_arm") or {}
        moves = s["gpu_copy"] == WS
        if (result.get("gpu_copy") != s["gpu_copy"] or g.get("mode") != (WS if moves else MAIN) or rec.get("convert_on_gpu") != s["convert_on_gpu"]
                or bool(rec.get("gpu_converted_writes")) != s["convert_on_gpu"] or rec.get("debug_nan") != s["nan"]
                or (moves and g.get("retired") != g.get("uploads"))):
            raise AssertionError(f"the request did not run with the copy rule of its arm ({arm})")
        return result, diag

    def describe(self):
        out = super().describe()
        out["gpu_copy_arms"] = {role: dict(self.spec[arm], backend_arm=arm) for role, arm in self.arms.items()}
        return out


# ------------------------------------------------------------------- rows
_runner_make_row = E.make_row


def make_row(be, phase, role, turn, order, prompt, result, input_tokens, hit, geometry):
    """The row of scripts/217 plus (as scripts/231): tokens after the image, and for the HyperInfer arms the compact
    per-layer record."""
    row = _runner_make_row(be, phase, role, turn, order, prompt, result, input_tokens, hit, geometry)
    row["result"]["cap_reached"] = row["cap_reached"]      # the harness compares with its own cap (16)
    if hit:
        row["suffix_tokens"] = int(input_tokens) - int(geometry["prefix_len"])
        if be.family(role) == "hyperinfer":
            log = result["layer_log"]
            row["impress"] = {"fb": [int(x["mode"] == "fallback") for x in log], "sim": [x["sim"] for x in log],
                              "kc": [x["k_chunks"] for x in log], "vc": [x["v_chunks"] for x in log],
                              "nc": (int(geometry["v_token_num"]) + 63) // 64}
    return row


E.make_row = make_row      # the private copy of scripts/217 (this process only)


# ------------------------------------------------------- the recorded runs
def recorded_costs(model, index):
    """Per conversation, from the earlier records: bytes the store builds wrote and seconds the requests took."""
    out = {}
    for conv in index:
        cid = conv["conversation_id"]
        main = C.read_gz_json(FWC.doc_path(FWC.MAIN_RUN, model, "main", cid))
        hyper = C.read_gz_json(FWC.doc_path(FWC.HYPER_RUN, model, "main", cid))
        ours = C.read_gz_json(FWC.doc_path(FWC.UNIFORM_RUN, model, "main", cid))
        store_s = lambda s: (float(s["service_persistence_ms"]) + float(s.get("activation_ms") or 0.0)) / 1000      # noqa: E731
        e2e = lambda doc, role: sum(x["request_e2e_ms"] for x in doc["rows"] if x["role"] == role and x["status"] == "ok") / 1000      # noqa: E731
        (hk, hs), = hyper["stores"].items()
        (ok, os_), = ours["stores"].items()
        full = main["stores"]["raster"]
        main_e2e = sum(e2e(main, r) for r in (C.RECOMP, C.FULL, C.IMP, C.OURS))
        out[cid] = {"write": {"fullload": int(full["os_write_bytes"]), "hyperinfer": int(hs["os_write_bytes"]), "ours": int(os_["os_write_bytes"])},
                    "disk": {"fullload": int(main["store_bytes_on_disk"]["raster"]), "hyperinfer": int(hyper["store_bytes_on_disk"][hk]),
                             "ours": int(ours["store_bytes_on_disk"][ok])},
                    "store_s": {"fullload": store_s(full), "hyperinfer": store_s(hs), "ours": store_s(os_)},
                    "e2e_s": {"ReComp": e2e(main, C.RECOMP), "FullLoad": e2e(main, C.FULL), "HyperInfer": e2e(hyper, "hyperinfer"), "Ours": e2e(ours, C.OURS)},
                    "other_s_per_request": max(0.0, float(main["seconds"]) - main_e2e - sum(store_s(s) for s in main["stores"].values())) / 12}
    return out


def phase_estimate(costs, cids, roles):
    """(bytes written, seconds) a phase is expected to take: every arm = the recorded request seconds of its method;
    per conversation one FullLoad store, one IMPRESS-layout store and one Ours store."""
    writes = seconds = 0.0
    for cid in cids:
        c = costs[cid]
        writes += sum(c["write"].values())
        seconds += sum(c["store_s"].values()) + sum(c["e2e_s"][FWC.METHOD_OF[r]] + 3 * c["other_s_per_request"] for r in roles)
    return int(writes), float(seconds)


# ---------------------------------------------------------------- freeze
def freeze(res):
    import transformers
    res = Path(res)
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX) and C.CONTRACT.is_file()
    if (res / "config.json").exists():
        raise FileExistsError("config.json exists: the run is already frozen")
    index, index_sha = C.load_index()
    Gm = E.gen_module()
    now = C.source_hashes()
    earlier_cfg = {name: json.loads((run / "config.json").read_text()) for name, run in
                   (("convbench_main", FWC.MAIN_RUN), ("convbench_hyperinfer", FWC.HYPER_RUN), ("convbench_uniform", FWC.UNIFORM_RUN))}
    changed = {name: sorted(k for k, v in cfg["source_sha256"].items() if not C.REPORT_SCRIPT.match(k) and now.get(k) != v)
               for name, cfg in earlier_cfg.items()}
    assert not any(changed.values()), ("a source file frozen by an earlier run changed", changed)
    for name, cfg in earlier_cfg.items():
        env = cfg["environment"]
        assert (transformers.__version__, torch.__version__, np.__version__, sys.executable) == (
            env["transformers"], env["torch"], env["numpy"], env["executable"]), f"not the environment of {name}"
        assert cfg["index_sha256"] == index_sha
    main_cfg, uni_cfg = earlier_cfg["convbench_main"], earlier_cfg["convbench_uniform"]
    assert C.sha(C.ALIGN_DOC) == main_cfg["alignment_doc_sha256"]
    assert Gm.NOMINAL_CAP == C.MAX_NEW
    models, costs = {}, {}
    for model in C.MODELS:
        for run in (FWC.MAIN_RUN, FWC.HYPER_RUN, FWC.UNIFORM_RUN):
            assert (run / model / "main" / "DONE.json").exists(), (run, model)
        assert (FWC.MAIN_RUN / "judge" / model / "DONE").exists() and (FWC.UNIFORM_RUN / "judge" / model / "DONE").exists()
        be = Backend(model)
        d = be.describe()
        old, uni = main_cfg["models"][model], uni_cfg["models"][model]
        for k in ("model_id", "revision", "server_args", "impress"):
            assert d[k] == old[k] == uni[k], (model, k)
        assert d["vector"] == uni["vector"], model
        # the arms of this run are the arms of the earlier records (store kind, family, ratio, read-ahead), run under a copy rule
        for role, (arm, s) in role_arms(model).items():
            if s["family"] == "recompute":
                continue
            base_role = {"fullload": C.FULL, "ours": C.OURS}.get(s["family"])
            if base_role:
                ref = (old if s["family"] == "fullload" else uni)["arms"][base_role]
                mine = d["arms"][role]
                assert {k: v for k, v in mine.items() if k != "backend_arm"} == {k: v for k, v in ref.items() if k != "backend_arm"}, (model, role)
                assert s["base"] == ref["backend_arm"], (model, role)
                assert d["readahead"].get(arm, "none") == (old if s["family"] == "fullload" else uni)["readahead"].get(ref["backend_arm"], "none"), (model, role)
        docs = be.docs()
        key = FWC.MODEL_KEY[model]
        assert list(docs) == [UC.VECTOR[key]] and docs[UC.VECTOR[key]]["layer_keep_ratios"] == [UC.RATIO] * UC.NUM_LAYERS
        models[model] = dict(d, label=FWC.MODEL_LABEL[model], render_after_image=Gm.OFFICIAL_RENDER[model][0], render_after_eos=Gm.OFFICIAL_RENDER[model][1],
                             ours_arms=dict(be.names), final={m: r for m, r in FWC.FINAL.items()},
                             earlier_records={m: {"run": str(run.relative_to(ROOT)), "role": role} for m, (run, role) in FWC.EARLIER.items()},
                             earlier_judgments={m: {"run": str(run.relative_to(ROOT)), "role": role} for m, (run, role) in FWC.EARLIER_JUDGE.items()})
        costs[model] = recorded_costs(model, index)
    bundle = max(sum(c["disk"].values()) + c["disk"]["hyperinfer"] for m in C.MODELS for c in costs[m].values())
    hyper_cfg = json.loads((ROOT / "runs/mt_gqa_hyperinfer_v2_20261125T034057Z/config.json").read_text())
    config = {
        "schema": C.SCHEMA, "frozen_utc": C.utc(), "contract": str(C.CONTRACT.relative_to(ROOT)), "contract_sha256": C.sha(C.CONTRACT),
        "alignment_doc_sha256": C.sha(C.ALIGN_DOC), "index_sha256": index_sha,
        "earlier_runs": {name: {"run": str(run.relative_to(ROOT)), "config_sha256": C.sha(run / "config.json")} for name, run in
                         (("convbench_main", FWC.MAIN_RUN), ("convbench_hyperinfer", FWC.HYPER_RUN), ("convbench_uniform", FWC.UNIFORM_RUN))},
        "frozen_files_of_earlier_runs_changed": changed,
        "final_configuration": {"gpu_copy": WS, "conversion": "every float16 -> bfloat16 conversion on the GPU", "store_dtype": "float16 (unchanged)",
                                "public_commit": PUBLIC_COMMIT, "module": "mmimpress/gpu_copy.py", "module_sha256": C.sha(ROOT / "mmimpress/gpu_copy.py"),
                                "dispatch": "scripts/276_eval_gpu_copy_llava.py Backend.dispatch (README 62)",
                                "arm_table": "scripts/287_eval_final_ws_mtgqa.py arm_specs (the MT-GQA runs of this work)"},
        "hyperinfer": {"module_sha256": C.sha(ROOT / "mmimpress/hyperinfer_v2.py"), "module_sha256_of_the_mt_gqa_run": hyper_cfg["hyperinfer"]["module_sha256"],
                       "arms": {a: dict(v) for a, v in F.H228.HYPER_ARMS.items() if a in {arm for m in C.MODELS for arm, s in role_arms(m).values()}}},
        "models": models, "model_order": list(C.MODELS),
        "phase_roles": FWC.PHASE_ROLES, "display": FWC.DISPLAY, "roles": FWC.ROLES, "method_of_role": FWC.METHOD_OF,
        "generation": main_cfg["generation"],
        "judge": {"cap": C.JUDGE_CAP, "script": "scripts/292_final_ws_convbench_judge.py (the functions of scripts/219 and scripts/214)", "view": "capN",
                  "rule": "a stage judgment whose judge input (the official prompt built from this run's answers) is identical to the judge input of "
                          "the recorded judgment of the same conversation, method and stage uses the recorded judgment; every other stage is judged "
                          "with the frozen judge of docs/convbench_baseline_alignment.md and an empty cache of this run"},
        "statistics": {"unit": "conversation", "resamples": FWC.FC.RESAMPLES, "seed": FWC.FC.SEED, "ci": 0.95},
        "phases": {"gate": {"ordinals": list(C.GATE_ORDINALS), "roles": FWC.GATE_ROLES},
                   "pilot": {"ordinals": list(C.PILOT_ORDINALS), "roles": FWC.PILOT_ROLES},
                   "main": {"ordinals": "0..576 (index order)", "roles": FWC.MAIN_ROLES}},
        "conversation_ids": {"gate": [index[o]["conversation_id"] for o in C.GATE_ORDINALS],
                             "pilot": [index[o]["conversation_id"] for o in C.PILOT_ORDINALS]},
        "arm_rotation": "arm order of a conversation = the phase's arm list rotated by (index ordinal % number of arms)",
        "expected_requests": {"gate_per_model": 4 * 3 * len(FWC.GATE_ROLES), "pilot_per_model": 40 * 3 * len(FWC.PILOT_ROLES),
                              "main_per_model": C.N_CONV * 3 * len(FWC.MAIN_ROLES)},
        "failure_policy": main_cfg["failure_policy"],
        "storage": {"largest_bundle_bytes_bound": int(bundle), "free_space_factor": FREE_SPACE_FACTOR, "required_free_bytes": int(FREE_SPACE_FACTOR * bundle),
                    "bound": "the FullLoad store, the IMPRESS-layout store (while it is rewritten: twice) and the Ours store of one conversation, "
                             "sizes from the earlier records",
                    "policy": "one live conversation; its stores are deleted when it is committed", "deletion_scope": "results/<run>/scratch only"},
        "source_sha256": now,
        "environment": {"python": sys.version, "executable": sys.executable, "torch": torch.__version__, "transformers": transformers.__version__,
                        "numpy": np.__version__},
    }
    C.atomic_json(res / "config.json", config)
    shutil.copy2(C.CONTRACT, res / "CONTRACT.md")
    (res / "vectors").mkdir(exist_ok=True)
    for model in C.MODELS:
        src = UC.VECTOR_SOURCE[FWC.MODEL_KEY[model]]
        shutil.copyfile(src, res / "vectors" / src.name)
    print(json.dumps({"freeze": "PASS", "run": str(res), "source_files": len(now)}), flush=True)


# ---------------------------------------------------------------- prerun
def prerun(res):
    """The estimate written before any measurement: <res>/prerun.json (expected hours and device writes per model)."""
    res = Path(res)
    config = FWC.verify_freeze(res)
    index, _ = C.load_index()
    out = {"written_before_any_measurement_utc": C.utc(), "run": res.name, "rehearsal_limit": C.dev_limit(res) or None, "models": {}}
    for model in C.MODELS:
        costs = recorded_costs(model, index)
        ids = {ph: [c["conversation_id"] for c in C.phase_conversations(res, model, ph, index)] for ph in FWC.PHASES}
        est = {ph: phase_estimate(costs, ids[ph], FWC.PHASE_ROLES[ph]) for ph in ids}
        seconds = {ph: e[1] + 120 for ph, e in est.items()}      # + model loading
        writes = {ph: e[0] for ph, e in est.items()}
        out["models"][model] = {
            "label": FWC.MODEL_LABEL[model],
            "expected_requests": {ph: len(ids[ph]) * 3 * len(FWC.PHASE_ROLES[ph]) for ph in ids},
            "expected_ssd_write": {"bytes": dict(writes, total=int(sum(writes.values()))), "total_tb": sum(writes.values()) / 1e12},
            "expected_duration": {"seconds": seconds, "phase_hours": {ph: s / 3600 for ph, s in seconds.items()},
                                  "judge_hours_upper_bound": 3 * E.ALIGN_JUDGE_SECONDS_PER_ANSWER_SET / 3600 * len(ids["main"]) / C.N_CONV,
                                  "total_hours_without_judge": (sum(seconds.values()) + 900) / 3600}}
    free = shutil.disk_usage(res).free
    required = int(config["storage"]["required_free_bytes"])
    out.update({
        "expected_ssd_write_note": "per conversation, in every phase: the bytes the store builds wrote in the earlier records of the same conversation "
                                   "(the FullLoad store, the IMPRESS-layout store HyperInfer reads -- written, then rewritten in the reordered layout -- "
                                   "and the Ours packed store).  Rows, status files and the judge cache are not included.  No write-saving design and "
                                   "no write-based stop (instruction)",
        "expected_duration_basis": "per conversation: the recorded request seconds of each arm's method in the earlier records, the recorded store "
                                   "writing and activation seconds and the main experiment's remaining seconds per request; tests and checks add "
                                   "about 15 min per model.  The judge runs only for stage judgments whose input differs from the recorded one: "
                                   "between 0 h and the upper bound (three full answer sets, 3.6 h each)",
        "free_space": {"free_bytes": free, "free_gib": free / GiB, "required_free_bytes": required, "ok": free >= required},
        "status": "PASS" if free >= required else "BLOCKED", "smart": STATUS.smart_snapshot(), "ssd_temperature_at_prerun": STATUS.ssd_temperature()})
    C.atomic_json(res / "prerun.json", out)
    C.atomic_json(res / "prerun_receipt.json", {"status": out["status"], "prerun_sha256": C.sha(res / "prerun.json"),
                                                "config_sha256": config["_file_sha256"], "at_utc": C.utc()})
    total_tb = sum(m["expected_ssd_write"]["total_tb"] for m in out["models"].values())
    total_h = sum(m["expected_duration"]["total_hours_without_judge"] for m in out["models"].values())
    STATUS.update(C.res_rel(res), expected_ssd_write_tb=round(total_tb, 3), expected_total_hours=round(total_h, 1), prerun=out["status"])
    print(json.dumps({"prerun": out["status"], "expected_ssd_write_tb": round(total_tb, 3), "hours_without_judge": round(total_h, 1),
                      "free_gib": round(free / GiB, 1)}), flush=True)
    return out


# ------------------------------------------------------------------ main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True, help="results/final_ws_convbench_<UTC>")
    p.add_argument("--stage", choices=("freeze", "prerun") + FWC.PHASES, required=True)
    p.add_argument("--model", choices=C.MODELS)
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
    config = FWC.verify_freeze(res)
    receipt = C.read_json(res / "prerun_receipt.json") or {}
    if receipt.get("status") != "PASS" or receipt.get("config_sha256") != config["_file_sha256"]:
        raise RuntimeError("PRERUN_NOT_PASSED")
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
