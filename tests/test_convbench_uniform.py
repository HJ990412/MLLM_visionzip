"""CPU contracts of the ConvBench run that measures Ours with the uniform 25 % layer budget
(docs/convbench_uniform_contract.md; scripts/convbench_uniform_common.py, scripts 260 - 264, scripts/run_convbench_uniform.sh).

No model is loaded and nothing is written outside a temporary directory.  What is pinned:

* the run's tables live in a private copy of ``convbench_main_common``; the module other code imports is untouched;
* the uniform harness is its own copy: the harness module scripts/217 caches keeps the earlier vector, the backend of this
  run serves the uniform arms only;
* the store evidence of gates 1 and 2 on synthetic stores written by the real packed writer;
* gates 1, 2, 4 and 5 on conversation documents built from the main experiment's recorded rows (pass, and every kind of
  violation is found), gate 3's reading of the question-independence record, gate 7's comparison rule;
* the report on a small synthetic run (pairing by conversation and turn, quality from the judge records);
* the driver, the shell wrapper and the contract.

Every script module loaded here is removed from ``sys.modules`` again at the end.
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_STATE = {}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def setUpModule():
    _STATE["modules"] = dict(sys.modules)
    _STATE["env"] = {k: os.environ.get(k) for k in ("CONVBENCH_MAIN_DEV_LIMIT",)}
    X = _STATE["X"] = _load("_test_convbench_uniform_eval", "260_eval_convbench_uniform.py")
    _STATE["V"] = _load("_test_convbench_uniform_gates", "261_validate_convbench_uniform.py")
    _STATE["J"] = _load("_test_convbench_uniform_judge", "262_convbench_uniform_judge.py")
    _STATE["D"] = _load("_test_convbench_uniform_driver", "264_convbench_uniform_driver.py")
    _STATE["UCC"], _STATE["UC"], _STATE["C"] = X.UCC, X.UC, X.C
    _STATE["tmp"] = tempfile.TemporaryDirectory()
    _STATE["index"] = X.C.load_index()[0]


def tearDownModule():
    # only the repository's scripts are unloaded (other test files load the same scripts under the same private names);
    # library modules imported on the way stay loaded: importing them a second time in one process is not safe
    before = _STATE.pop("modules")
    scripts = str(ROOT / "scripts") + os.sep
    for name in list(sys.modules):
        if name in before and sys.modules[name] is not before[name]:
            sys.modules[name] = before[name]
        elif name not in before and str(getattr(sys.modules[name], "__file__", None) or "").startswith(scripts):
            del sys.modules[name]
    for k, v in _STATE.pop("env").items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    _STATE["tmp"].cleanup()
    _STATE.clear()


def _evidence(status="PASS", rows=True):
    out = {"kind": "packedorig_U25", "vector": "U25", "identity_ok": True, "layout_sha256": "L", "packed_sha256": "P",
           "counts": {"N": 576, "k": 144, "rows_total": 4608, "distinct_counts": [144], "status": status}}
    if rows:
        out["rows_vs_fullload_store"] = {"status": "PASS", "kv_rows_compared": 9216, "kv_rows_different": 0, "separator_rows_compared": 0,
                                         "separator_rows_different": 0}
    return out


def _docs(model, ordinals, roles, rows=True):
    """Conversation documents of this run built from the main experiment's record: FullLoad = the recorded FullLoad rows,
    every Ours arm = the recorded Ours rows (same total budget, so the same bytes), with passing store evidence."""
    UCC, C, index = _STATE["UCC"], _STATE["C"], _STATE["index"]
    out = {}
    for o in ordinals:
        conv = index[o]
        rec = C.rows_by_key(UCC.recorded_doc(model, conv["conversation_id"]))
        new = []
        for role in roles:
            src = C.FULL if role == C.FULL else C.OURS
            for t in (1, 2, 3):
                new.append(dict(copy.deepcopy(rec[(src, t)]), role=role))
        out[conv["conversation_id"]] = {"conversation_id": conv["conversation_id"], "rows": new, "failures": [], "stores": {},
                                        "geometry": {"n_spatial": 576}, "committed_at_utc": "2026-11-30T00:00:00Z", "uniform_store": _evidence(rows=rows)}
    return out


class Tables(unittest.TestCase):
    def test_private_copy_and_untouched_module(self):
        import convbench_main_common as REAL
        UCC, C = _STATE["UCC"], _STATE["C"]
        self.assertIsNot(REAL, C)
        self.assertEqual((REAL.RUN_PREFIX, REAL.SCHEMA), ("convbench_main_", "convbench-main-v1"))
        self.assertEqual(REAL.MAIN_ROLES, ["recomp", "fullload", "impress", "ours"])
        self.assertEqual(len(REAL.GATE_ROLES), 9)
        self.assertEqual((C.RUN_PREFIX, C.SCHEMA), ("convbench_uniform_", "convbench-uniform-v1"))
        self.assertEqual(C.CONTRACT, ROOT / "docs/convbench_uniform_contract.md")
        self.assertIs(C.PHASE_ROLES, UCC.PHASE_ROLES)

    def test_phases(self):
        UCC, C = _STATE["UCC"], _STATE["C"]
        self.assertEqual(UCC.PHASE_ROLES, {"gate": ["fullload", "ours_sync", "ours", "ours_repeat"], "pilot": ["fullload", "ours_sync", "ours", "ours_repeat"],
                                           "overflow": ["ours"], "main": ["ours"]})
        self.assertEqual(C.MAIN_ROLES, ["ours"])
        self.assertEqual((len(C.GATE_ORDINALS), len(C.PILOT_ORDINALS), C.N_CONV), (4, 40, 577))
        self.assertEqual(C.rotate(UCC.GATE_ROLES, 5), ["ours_sync", "ours", "ours_repeat", "fullload"])

    def test_recorded_runs(self):
        UCC, index = _STATE["UCC"], _STATE["index"]
        self.assertEqual(UCC.MAIN_RUN.name, "convbench_main_20261122T103401Z")
        self.assertEqual(UCC.HYPER_RUN.name, "convbench_hyperinfer_20261125T131424Z")
        for model in UCC.MODELS:
            rows = UCC.recorded_rows(model, index[7]["conversation_id"])
            self.assertEqual({k[0] for k in rows}, set(UCC.RECORDED))
            self.assertEqual(len(rows), 15)
            self.assertIn("PYR", rows[(UCC.PYR, 2)]["backend_arm"])
            self.assertEqual(len({tuple(UCC.tokens(rows[(n, 1)])) for n in UCC.RECORDED}), 1)


class Swap(unittest.TestCase):
    def test_uniform_backend_and_isolation(self):
        X, UCC, UC, C = _STATE["X"], _STATE["UCC"], _STATE["UC"], _STATE["C"]
        for model in C.MODELS:
            key = UCC.MODEL_KEY[model]
            old = X.E.Backend(model)                    # the runner's own backend: the harness it caches
            be = X.Backend(model)
            self.assertIsNot(be.B, old.B)
            self.assertIs(sys.modules[UCC.RUNNER_HARNESS_NAME[model]], old.B)
            self.assertEqual(old.B.VECTOR, UC.PYR_VECTOR[key])
            self.assertNotIn(UC.OURS[key], old.B.ARMS)
            self.assertEqual(old.arms[C.OURS], UC.PYR_OURS[key])
            self.assertEqual(be.B.VECTOR, UC.VECTOR[key])
            self.assertEqual(be.vector_source, UC.VECTOR_SOURCE[key])
            self.assertEqual(be.arms, {C.FULL: "fullload_async", C.OURS_SYNC: UC.OURS_SYNC[key], C.OURS: UC.OURS[key], C.OURS_REPEAT: UC.OURS_REPEAT[key]})
            self.assertEqual({r: be.kind(r) for r in be.arms}, {C.FULL: "raster", C.OURS_SYNC: UC.ORIG_KIND[key], C.OURS: UC.ORIG_KIND[key],
                                                                C.OURS_REPEAT: UC.ORIG_KIND[key]})
            self.assertEqual((be.B.DATASET, be.B.SCHEMA), ("ConvBench", "convbench-uniform-v1"))
            d = be.describe()
            self.assertEqual(d["vector"]["id"], UC.VECTOR[key])
            self.assertEqual(d["vector"]["file_sha256"], UC.VECTOR_FILE_SHA[key])
            docs = be.docs()
            self.assertEqual(list(docs), [UC.VECTOR[key]])
            self.assertEqual(docs[UC.VECTOR[key]]["layer_keep_ratios"], [0.25] * 32)
            again = X.Backend(model)
            self.assertIs(again.B, be.B)

    def test_freeze_checks_pass_in_the_run_environment(self):
        import transformers
        X, UCC = _STATE["X"], _STATE["UCC"]
        env = json.loads((UCC.MAIN_RUN / "config.json").read_text())["environment"]
        if (transformers.__version__, torch.__version__, np.__version__, sys.executable) != (env["transformers"], env["torch"], env["numpy"], env["executable"]):
            self.skipTest("not the environment of the main experiment (the freeze asserts it)")
        models, changed, _, _, _ = X.freeze_checks()
        self.assertEqual(changed, {"convbench_main": [], "convbench_hyperinfer": []})
        for model, d in models.items():
            self.assertEqual(set(d["arms"]), set(UCC.RUN_ROLES))
            self.assertEqual(d["hyperinfer_quality_source"], {"identity_status": "IDENTICAL", "judge_needed": False})

    def test_estimates_follow_the_record(self):
        X, UCC, C, index = _STATE["X"], _STATE["UCC"], _STATE["C"], _STATE["index"]
        conv = index[72]
        costs = X.recorded_costs("llava15", [conv])
        c = costs[conv["conversation_id"]]
        self.assertGreater(c["write_ours"], 0)
        self.assertGreater(c["write_fullload"], c["write_ours"])
        w_main, s_main = X.phase_estimate(costs, list(costs), UCC.PHASE_ROLES["main"])
        self.assertEqual(w_main, c["write_ours"])
        w_gate, s_gate = X.phase_estimate(costs, list(costs), UCC.PHASE_ROLES["gate"], qindep=True)
        self.assertEqual(w_gate, 4 * c["write_ours"] + c["write_fullload"])
        self.assertGreater(s_gate, s_main)


def _layers(L, H, hd, seq, seed):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(1, H, seq, hd, generator=g), torch.randn(1, H, seq, hd, generator=g)) for _ in range(L)]


class _FakeBackend:
    ours_kind = "packedorig_U"
    names = {"vector": "U"}


class StoreEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from mmimpress.packed_store import write_packed_store
        UC, C = _STATE["UC"], _STATE["C"]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.scratch = Path(cls.tmp.name) / "conv"
        v_start, v_num, newline = 3, 21, [6, 13, 20]
        content = [i for i in range(v_num) if i not in newline]
        order = [int(i) for i in np.random.default_rng(3).permutation(content)] + newline
        layers = _layers(32, 2, 4, v_start + v_num + 4, seed=5)
        extra = {"image_input_sha256": "img", "dataset": "ConvBench", "run_schema": C.SCHEMA}
        write_packed_store(cls.scratch / "packedorig_U", layers, v_start, v_num, list(range(v_start + v_num)), newline, extra=extra,
                           stored_to_original=order, layer_budget=UC.load_vector("next"), row_order="original")
        raster = cls.scratch / "raster"
        raster.mkdir()
        for li, (k, v) in enumerate(layers):
            (raster / f"layer_{li:02d}").mkdir()
            for name, t in (("k", k), ("v", v)):
                block = t[0, :, v_start:v_start + v_num].permute(1, 0, 2).to(torch.float16).contiguous()
                (raster / f"layer_{li:02d}" / f"{name}.bin").write_bytes(block.numpy().tobytes())
        (raster / "meta.json").write_text(json.dumps({
            "v_token_start": v_start, "v_token_num": v_num, "num_layers": 32, "num_heads": 2, "head_dim": 4, "dtype": "float16", "newline_idx": newline,
            "n_spatial": v_num - len(newline), "prefix_input_ids": list(range(v_start + v_num)), "image_input_sha256": "img", "reordered": False,
            "physical_layout": "raster"}))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_evidence_of_a_gate_conversation(self):
        X = _STATE["X"]
        ev = X.store_evidence(_FakeBackend(), self.scratch)
        self.assertEqual(ev["counts"]["status"], "PASS")
        self.assertEqual((ev["counts"]["N"], ev["counts"]["k"], ev["counts"]["rows_total"]), (18, 5, 160))
        self.assertTrue(ev["identity_ok"])
        self.assertEqual(ev["rows_vs_fullload_store"]["status"], "PASS")
        self.assertEqual(ev["rows_vs_fullload_store"]["kv_rows_compared"], 320)
        self.assertEqual(len(ev["layout_sha256"]), 64)

    def test_main_conversation_has_no_fullload_store(self):
        import shutil
        X = _STATE["X"]
        only = Path(self.tmp.name) / "main_conv"
        shutil.copytree(self.scratch / "packedorig_U", only / "packedorig_U")
        ev = X.store_evidence(_FakeBackend(), only)
        self.assertEqual(ev["counts"]["status"], "PASS")
        self.assertNotIn("rows_vs_fullload_store", ev)

    def test_missing_store_is_recorded(self):
        X = _STATE["X"]
        ev = X.store_evidence(_FakeBackend(), Path(self.tmp.name) / "nothing")
        self.assertEqual(ev["status"], "MISSING")

    def test_layout_digest_ignores_values(self):
        UCC = _STATE["UCC"]
        meta = json.loads((self.scratch / "packedorig_U" / "meta.json").read_text())
        other = dict(meta, packed_sha256="x", source_dialog_id="y")
        self.assertEqual(UCC.layout_sha256(meta), UCC.layout_sha256(other))
        moved = dict(meta, stored_original_indices=list(reversed(meta["stored_original_indices"])))
        self.assertNotEqual(UCC.layout_sha256(meta), UCC.layout_sha256(moved))


class Gates(unittest.TestCase):
    MODEL = "llava15"

    def setUp(self):
        C, UCC = _STATE["C"], _STATE["UCC"]
        self.docs = _docs(self.MODEL, C.GATE_ORDINALS, UCC.GATE_ROLES)
        self.cid = next(iter(self.docs))

    def row(self, role, turn):
        return next(r for r in self.docs[self.cid]["rows"] if r["role"] == role and r["turn_id"] == turn)

    def test_documents_from_the_record_pass(self):
        V, UCC, C = _STATE["V"], _STATE["UCC"], _STATE["C"]
        g1 = V.gate1_budget(self.MODEL, self.docs)
        self.assertTrue(g1["ok"]); self.assertEqual((g1["conversations_pass"], g1["followup_requests"], g1["byte_mismatches"]), (4, 8, 0))
        g2 = V.gate2_rows(self.docs)
        self.assertTrue(g2["ok"]); self.assertEqual(g2["kv_rows_compared"], 4 * 9216)
        self.assertTrue(V.compare(self.docs, C.OURS, C.OURS_SYNC, fields=V.BYTE_FIELDS)["ok"])
        rep = V.compare(self.docs, C.OURS_REPEAT, C.OURS, fields=V.REPEAT_FIELDS)
        self.assertTrue(rep["ok"]); self.assertEqual((rep["requests"], rep["followup_requests"]), (12, 8))
        g5 = V.gate5_turn1(self.MODEL, self.docs, UCC.GATE_ROLES)
        self.assertTrue(g5["ok"]); self.assertEqual((g5["conversations"], g5["missing_earlier_records"]), (4, 0))

    def test_gate1_finds_wrong_counts_bytes_and_identity(self):
        V, C = _STATE["V"], _STATE["C"]
        self.docs[self.cid]["uniform_store"] = _evidence(status="FAIL")
        self.assertFalse(V.gate1_budget(self.MODEL, self.docs)["ok"])
        self.docs[self.cid]["uniform_store"] = dict(_evidence(), identity_ok=False)
        self.assertFalse(V.gate1_budget(self.MODEL, self.docs)["ok"])
        self.docs[self.cid]["uniform_store"] = _evidence()
        self.assertTrue(V.gate1_budget(self.MODEL, self.docs)["ok"])
        self.row(C.OURS, 3)["ssd_read_bytes"] += 8192
        g1 = V.gate1_budget(self.MODEL, self.docs)
        self.assertFalse(g1["ok"]); self.assertEqual(g1["byte_mismatches"], 1)
        del self.docs[self.cid]["uniform_store"]
        self.assertEqual(V.gate1_budget(self.MODEL, self.docs)["conversations_pass"], 3)

    def test_gate2_needs_the_comparison_of_every_conversation(self):
        V = _STATE["V"]
        self.docs[self.cid]["uniform_store"]["rows_vs_fullload_store"]["status"] = "FAIL"
        self.assertFalse(V.gate2_rows(self.docs)["ok"])
        self.docs[self.cid]["uniform_store"] = _evidence(rows=False)
        g2 = V.gate2_rows(self.docs)
        self.assertFalse(g2["ok"]); self.assertEqual(g2["conversations_pass"], 3)

    def test_gate4_finds_token_byte_and_failed_requests(self):
        V, C = _STATE["V"], _STATE["C"]
        self.row(C.OURS_SYNC, 2)["generated_token_ids"][0] += 1
        out = V.compare(self.docs, C.OURS, C.OURS_SYNC, fields=V.BYTE_FIELDS)
        self.assertFalse(out["ok"]); self.assertEqual(out["mismatches"], 1)
        self.row(C.OURS_REPEAT, 3)["read_calls"] += 1
        self.assertEqual(V.compare(self.docs, C.OURS_REPEAT, C.OURS, fields=V.REPEAT_FIELDS)["mismatches"], 1)
        self.row(C.OURS_REPEAT, 1)["status"] = "failed"
        self.assertEqual(V.compare(self.docs, C.OURS_REPEAT, C.OURS, fields=V.REPEAT_FIELDS)["mismatches"], 2)

    def test_gate5_finds_a_turn1_difference_in_any_arm(self):
        V, UCC, C = _STATE["V"], _STATE["UCC"], _STATE["C"]
        self.row(C.FULL, 1)["generated_token_ids"][-1] += 1
        g5 = V.gate5_turn1(self.MODEL, self.docs, UCC.GATE_ROLES)
        self.assertFalse(g5["ok"]); self.assertEqual(g5["mismatches"], 1)
        self.assertIsNotNone(g5["first_mismatches"][0]["this_run"][C.FULL]["first_difference"])

    def test_gate3_reads_the_question_independence_record(self):
        V, C = _STATE["V"], _STATE["C"]
        res = Path(_STATE["tmp"].name) / "gate3"
        config = {"_file_sha256": "cfg"}
        self.assertFalse(V.gate3_question(res, self.MODEL, "gate", self.docs, config)["ok"])
        item = lambda cid, status="PASS": {"conversation_id": cid, "status": status, "index_tables_row_counts_byte_table_equal": status == "PASS",      # noqa: E731
                                           "layout_equal_to_committed_store": True, "metadata_keys_that_differ": ["packed_sha256"], "prompt_tokens": [60, 60, 70],
                                           "reported_payload": {"packed_sha256": ["a", "a", "b"], "committed_packed_sha256": "a",
                                                                "pairs": [{"equal_prompt_length": True, "payload_equal": True},
                                                                          {"equal_prompt_length": False, "payload_equal": False},
                                                                          {"equal_prompt_length": False, "payload_equal": False}]}}
        doc = {"conversations": [item(c) for c in self.docs], "config_sha256": "cfg"}
        C.atomic_json(res / "gates" / self.MODEL / "qindep_gate_evidence.json", doc)
        g3 = V.gate3_question(res, self.MODEL, "gate", self.docs, config)
        self.assertTrue(g3["ok"])
        self.assertEqual(g3["payload_summary"], {"question_pairs": 12, "equal_prompt_length_pairs": 4, "equal_prompt_length_pairs_with_equal_payload": 4,
                                                 "different_prompt_length_pairs": 8, "different_prompt_length_pairs_with_equal_payload": 0,
                                                 "first_question_payload_equal_to_committed_store": 4})
        self.assertFalse(V.gate3_question(res, self.MODEL, "gate", self.docs, {"_file_sha256": "other freeze"})["ok"])
        doc["conversations"][1] = item(doc["conversations"][1]["conversation_id"], "FAIL")
        C.atomic_json(res / "gates" / self.MODEL / "qindep_gate_evidence.json", doc)
        self.assertFalse(V.gate3_question(res, self.MODEL, "gate", self.docs, config)["ok"])
        doc["conversations"] = doc["conversations"][:3]
        C.atomic_json(res / "gates" / self.MODEL / "qindep_gate_evidence.json", doc)
        self.assertFalse(V.gate3_question(res, self.MODEL, "gate", self.docs, config)["ok"])

    def test_pilot_table_reports_the_fullload_rerun(self):
        V, C, UCC = _STATE["V"], _STATE["C"], _STATE["UCC"]
        for d in self.docs.values():
            for r in d["rows"]:
                if r["role"] == C.FULL:
                    r["ttft_ms"] *= 1.1
        table = V.pilot_table(self.MODEL, self.docs)
        fl = table["fullload_this_session_over_recorded"]
        self.assertAlmostEqual(fl["followup_ttft_ratio"]["ratio"], 1.1, places=9)
        self.assertEqual((fl["tokens_equal"], fl["requests"]), (12, 12))
        self.assertAlmostEqual(table["ours_vs_recorded"][UCC.PYR]["ttft_ratio"]["ratio"], 1.0, places=9)
        self.assertEqual(table["ours_vs_recorded"][UCC.PYR]["followup_tokens_equal"], 8)
        self.assertIn("FullLoad (이번 세션)", table["methods"])

    def test_baseline_failures_are_the_sets_of_the_mt_gqa_gates(self):
        V = _STATE["V"]
        text = (ROOT / "scripts/253_validate_ours_uniform_mtgqa.py").read_text()
        for names in V.BASELINE_FAILURES.values():
            for name in names:
                self.assertIn(name, text)
        self.assertEqual({k: len(v) for k, v in V.BASELINE_FAILURES.items()}, {"4": 5, "5": 5})


class Stages(unittest.TestCase):
    """The gate stages and the admission on a synthetic run directory (documents from the record, no model)."""

    MODEL = "llava15"

    def build(self, name, spoil=None):
        V, UCC, C = _STATE["V"], _STATE["UCC"], _STATE["C"]
        res = Path(_STATE["tmp"].name) / name
        config = {"_file_sha256": "cfg"}
        for scale, ordinals in (("gate", C.GATE_ORDINALS), ("pilot", C.PILOT_ORDINALS)):
            docs = _docs(self.MODEL, ordinals, UCC.PHASE_ROLES[scale])
            if spoil and scale == spoil[0]:
                spoil[1](docs)
            for cid, doc in docs.items():
                C.atomic_gz_json(C.conv_path(res, self.MODEL, scale, cid), doc)
            C.atomic_json(C.phase_dir(res, self.MODEL, scale) / "DONE.json", {"status": "COMPLETE"})
            items = [{"conversation_id": cid, "status": "PASS", "index_tables_row_counts_byte_table_equal": True, "layout_equal_to_committed_store": True,
                      "metadata_keys_that_differ": [], "prompt_tokens": [1, 1, 1],
                      "reported_payload": {"packed_sha256": ["a"] * 3, "committed_packed_sha256": "a", "pairs": []}} for cid in docs]
            C.atomic_json(res / "gates" / self.MODEL / f"qindep_{scale}_evidence.json", {"conversations": items, "config_sha256": "cfg"})
        V.write_once(V.gate_path(res, None, "tests"), {"status": "PASS", "suites": []}, config)
        V.write_once(V.gate_path(res, None, "judge_check"), {"status": "PASS", "models": {m: {"status": "PASS"} for m in C.MODELS}}, config)
        return res, config

    def test_everything_passes_and_is_recorded_once(self):
        V, C = _STATE["V"], _STATE["C"]
        res, config = self.build("convbench_uniform_stage_pass")
        g = V.stage_gate(res, config, self.MODEL, "gate")
        self.assertEqual((g["status"], g["failed"], g["conversations"], g["requests"]), ("PASS", [], 4, 48))
        self.assertNotIn("pilot_table", g)
        with self.assertRaises(FileExistsError):
            V.stage_gate(res, config, self.MODEL, "gate")
        p = V.stage_gate(res, config, self.MODEL, "pilot")
        self.assertEqual((p["status"], p["conversations"], p["requests"]), ("PASS", 40, 480))
        self.assertEqual(p["pilot_table"]["conversations"], 40)
        V.stage_overflow_select(res, config, self.MODEL)
        sel = C.read_json(C.model_dir(res, self.MODEL) / "overflow_selection.json")
        self.assertTrue(sel["needed"]); self.assertEqual(len(sel["ordinals"]), 2)
        admit = V.stage_admit(res, config, self.MODEL)
        self.assertEqual(admit["status"], "PASS")
        self.assertEqual(set(admit["parts"].values()), {"PASS"})
        other = V.stage_admit(res, config, "next")      # nothing of the other model exists
        self.assertEqual(other["status"], "FAIL")

    def test_one_wrong_token_in_the_pilot_blocks_the_admission(self):
        V, C = _STATE["V"], _STATE["C"]

        def spoil(docs):
            row = next(r for r in next(iter(docs.values()))["rows"] if r["role"] == C.OURS_REPEAT and r["turn_id"] == 3)
            row["generated_token_ids"][0] += 1
        res, config = self.build("convbench_uniform_stage_fail", spoil=("pilot", spoil))
        self.assertEqual(V.stage_gate(res, config, self.MODEL, "gate")["status"], "PASS")
        p = V.stage_gate(res, config, self.MODEL, "pilot")
        self.assertEqual((p["status"], p["failed"]), ("FAIL", ["gate4_repeat"]))
        admit = V.stage_admit(res, config, self.MODEL)
        self.assertEqual(admit["status"], "FAIL")
        self.assertEqual(admit["parts"]["gates_1_to_5_on_pilot_40"], "FAIL")
        self.assertEqual(admit["failed_gates"][0]["gate"], "gate4_repeat")

    def test_a_failed_request_fails_the_phase_and_a_stale_gate_does_not_count(self):
        V, C = _STATE["V"], _STATE["C"]

        def spoil(docs):
            doc = next(iter(docs.values()))
            doc["failures"].append({"conversation_id": doc["conversation_id"], "method": "Ours", "turn_id": 2, "stage": "request", "error_type": "X", "error": "x"})
        res, config = self.build("convbench_uniform_stage_failed_request", spoil=("gate", spoil))
        g = V.stage_gate(res, config, self.MODEL, "gate")
        self.assertEqual((g["status"], g["failed"]), ("FAIL", ["no_failed_request"]))
        res2, config2 = self.build("convbench_uniform_stage_stale")
        V.stage_gate(res2, config2, self.MODEL, "gate"); V.stage_gate(res2, config2, self.MODEL, "pilot")
        admit = V.stage_admit(res2, {"_file_sha256": "another freeze"}, self.MODEL)
        self.assertEqual(admit["status"], "FAIL")
        self.assertEqual(set(admit["parts"].values()), {"MISSING"})


class JudgeCheck(unittest.TestCase):
    def test_conversations_are_the_first_pilot_conversations(self):
        J, C, index = _STATE["J"], _STATE["C"], _STATE["index"]
        convs = J.check_conversations(Path("results/convbench_uniform_20261130T000000Z"), index)
        self.assertEqual([c["ordinal"] for c in convs], list(C.PILOT_ORDINALS)[:8])

    def test_recorded_judgments_are_plain_judgments(self):
        J, C, UCC, index = _STATE["J"], _STATE["C"], _STATE["UCC"], _STATE["index"]
        for model in C.MODELS:
            for conv in J.check_conversations(Path("results/convbench_uniform_20261130T000000Z"), index):
                old = J.recorded_judgments(model, conv["source_row_index"])
                self.assertEqual(set(old), {"_first_turn", "_second_turn", "_third_turn"})
                self.assertTrue(all(o["action"] == "judge" and isinstance(o["raw_response"], str) for o in old.values()))
                rows = C.rows_by_key(UCC.recorded_doc(model, conv["conversation_id"]))
                self.assertTrue(all(UCC.ok(rows[(UCC.OURS, t)]) for t in (1, 2, 3)))

    def test_comparison_is_character_for_character(self):
        J, index = _STATE["J"], _STATE["index"]
        conv = J.check_conversations(Path("results/convbench_uniform_20261130T000000Z"), index)[0]
        old = J.recorded_judgments("next", conv["source_row_index"])["_second_turn"]
        same, diff = J.compare_stage(old, dict(old))
        self.assertTrue(same); self.assertIsNone(diff)
        changed = dict(old, raw_response=old["raw_response"][:-1] + ("!" if old["raw_response"][-1] != "!" else "?"))
        same, diff = J.compare_stage(old, changed)
        self.assertFalse(same)
        self.assertEqual(diff["equal"]["judgment_text"], False)
        self.assertEqual(diff["equal"]["winner"], True)
        self.assertEqual(diff["first_differing_character"], len(old["raw_response"]) - 1)
        same, diff = J.compare_stage(old, dict(old, winner="A" if old["winner"] != "A" else "B"))
        self.assertFalse(same)


class Report(unittest.TestCase):
    def test_report_on_a_small_run(self):
        UCC, C, index = _STATE["UCC"], _STATE["C"], _STATE["index"]
        R = _load("_test_convbench_uniform_report", "263_report_convbench_uniform.py")
        res = Path(_STATE["tmp"].name) / "convbench_uniform_dev_report"
        os.environ["CONVBENCH_MAIN_DEV_LIMIT"] = "2"
        try:
            C.atomic_json(res / "config.json", {"contract_sha256": "c" * 64})
            for model in C.MODELS:
                docs = _docs(model, [0, 1, 2], UCC.MAIN_ROLES, rows=False)
                for cid, doc in docs.items():
                    C.atomic_gz_json(C.conv_path(res, model, "main", cid), doc)
                C.atomic_json(C.phase_dir(res, model, "main") / "DONE.json", {"status": "COMPLETE"})
                ids = set(docs)
                recs = [r for r in C.read_jsonl(UCC.MAIN_RUN / "judge" / model / "judge_raw.jsonl") if r["role"] == C.OURS and r["conversation_id"] in ids]
                self.assertEqual(len(recs), 9)
                out = res / "judge" / model
                out.mkdir(parents=True)
                (out / "judge_raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
                C.atomic_json(out / "summary.json", {"denominator": 3, "conversations": 3, "judged_now": 9, "extractions_now": 0, "cache_hits": 0,
                                                     "roles": {C.OURS: {"S1": 1.0, "S2": 2.0, "S3": 3.0, "Avg": 2.0, "unresolved": {}, "generation_failed": {}}}})
                (out / "DONE").write_text("x\n")
            built = R.build(res)
            for model in C.MODELS:
                r = built["models"][model]
                self.assertTrue(r["main_done"])
                self.assertEqual((r["conversations"], r["requests"]), (3, 9))
                self.assertEqual(r["arms"]["Ours"]["requests"], 6)
                self.assertEqual(r["arms"]["ReComp"]["requests"], 2 * 577)
                self.assertEqual(r["arms"]["HyperInfer"]["scores"], r["arms"]["IMPRESS"]["scores"])
                p = r["paired"][UCC.PYR]      # the synthetic Ours rows are the recorded Ours rows
                self.assertAlmostEqual(p["ttft_ratio"]["ratio"], 1.0, places=12)
                self.assertEqual((p["followup_tokens_equal"], p["followup_requests"], p["conversations"]), (6, 6, 3))
                self.assertEqual(r["paired"]["FullLoad"]["conversations"], 3)
                q = r["paired"][UCC.PYR]["quality_diff_pp"]
                self.assertEqual(q["clusters"], 577)
                self.assertLessEqual(q["diff"], 0.0)      # conversations that were not judged count as zero wins (denominator 577)
            text = R.render(res, built)
            for needle in ("## LLaVA-NeXT-7b", "## LLaVA-1.5-7b", "| ReComp |", "| HyperInfer |", "| Ours |", "날짜가 다른 실행끼리의 비교", "부록. 참고 행", "GO/NO-GO 판정은 없다"):
                self.assertIn(needle, text)
            table = text.split("### 1. 결과 표")[1].split("### 2.")[0]
            self.assertNotIn("기존 Ours", table)
            R.write_csv(res, built)
            arms = (res / "arms.csv").read_text().strip().splitlines()
            paired = (res / "paired.csv").read_text().strip().splitlines()
            self.assertEqual(len(arms), 1 + 2 * 6)
            self.assertEqual(len(paired), 1 + 2 * 5 * 3)
            self.assertEqual(sum("appendix" in line for line in arms), 2)
            R.write_summary(res, built)
            summary = json.loads((res / "summary.json").read_text())
            self.assertEqual(set(summary["models"]), set(C.MODELS))
            self.assertEqual(set(summary["models"]["next"]["arms"]), {"ReComp", "FullLoad", "IMPRESS", "HyperInfer", "Ours", UCC.PYR})
            self.assertAlmostEqual(summary["models"]["next"]["arms"]["Ours"]["scores"]["Avg"], 2.0)
        finally:
            os.environ.pop("CONVBENCH_MAIN_DEV_LIMIT", None)

    def test_report_without_a_main_phase_shows_the_gates(self):
        C = _STATE["C"]
        R = _load("_test_convbench_uniform_report", "263_report_convbench_uniform.py")
        res = Path(_STATE["tmp"].name) / "convbench_uniform_dev_nomain"
        C.atomic_json(res / "config.json", {"contract_sha256": "c" * 64})
        C.atomic_json(res / "gates" / "next" / "admission.json", {"status": "FAIL", "parts": {}, "failed_gates": []})
        built = R.build(res)
        text = R.render(res, built)
        self.assertIn("본실험(main)을 실행하지 않았거나 끝나지 않았다. admission: **FAIL**", text)
        self.assertFalse(any(built["models"][m]["main_done"] for m in C.MODELS))


class Driver(unittest.TestCase):
    def test_wrapper(self):
        script = ROOT / "scripts/run_convbench_uniform.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(script)]).returncode, 0)
        out = subprocess.run(["bash", str(script), "results/convbench_main_x"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 2)
        text = script.read_text()
        for needle in ('"${CONVBENCH_UNIFORM_DETACHED:-0}" != "1"', "setsid nohup", "flock -n 9", "264_convbench_uniform_driver.py", 'exec >> "$RES/driver.log"'):
            self.assertIn(needle, text)
        chain = (ROOT / "scripts/run_ours_uniform_chain.sh").read_text()
        self.assertIn("CONVBENCH_UNIFORM_DETACHED=1", chain)

    def test_plan_and_exit_codes(self):
        D, C = _STATE["D"], _STATE["C"]
        d = D.Driver(Path(_STATE["tmp"].name) / "convbench_uniform_dev_driver")
        self.assertEqual(d.plan(), ["tests", "judge_check", "gate:next", "pilot:next", "main:next", "judge:next",
                                    "gate:llava15", "pilot:llava15", "main:llava15", "judge:llava15", "posthoc", "report"])
        self.assertEqual(C.MODELS, ("next", "llava15"))
        text = (ROOT / "scripts/264_convbench_uniform_driver.py").read_text()
        self.assertIn('if outcome[model] != "complete":\n                break', text)      # nothing further is measured after a gate failure
        self.assertIn("0 if complete else (2 if gate_failed and not hard_error else 1)", text)

    def test_contract(self):
        UC, C = _STATE["UC"], _STATE["C"]
        text = C.CONTRACT.read_text()
        for needle in (UC.VECTOR_FILE_SHA["next"], UC.VECTOR_FILE_SHA["l15"], "ceil(0.25·N)", "convbench_main_20261122T103401Z",
                       "convbench_hyperinfer_20261125T131424Z", "글자까지 같다", "| 7 | 판정기 재현 |"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
