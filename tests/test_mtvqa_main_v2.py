"""CPU contracts of the MT-VQA(25k) main experiment v2
(docs/mtvqa_main_v2_contract.md; scripts 249 / 250 / 251, scripts/run_mtvqa_main_v2.sh).

No model is loaded and nothing is written outside a temporary directory.  What is pinned:

* the per-model arm / phase tables and request counts of the contract (LLaVA-1.5: HyperInfer + Ours in main,
  LLaVA-NeXT: ReComp + FullLoad + HyperInfer + Ours; IMPRESS only in gate / dev);
* the backend: the harness's arm table holds every arm, the row builder adds the official VQA score,
  the store metadata carries the MT-VQA dataset identity, the per-model tables do not leak between models;
* the per-image audit on synthetic rows (ReComp reads nothing, Ours reads the packed file only, the VQA
  score / annotation / prompt / official token checks);
* the MT-VQA prompt goes through the official rendering and gives the original-LLaVA ids (real tokenizers);
* the store-size estimates, the bootstrap helpers, the report's pairing, and the driver.

Every module loaded here is removed from ``sys.modules`` again at the end (other test files load the same
scripts under the same private names).
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mmimpress import mt_gqa_tokens as TOK  # noqa: E402
from mmimpress.mtvqa25k.scorer import independent_score  # noqa: E402

NEXT_SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--llava-hf--llava-v1.6-vicuna-7b-hf/snapshots/c916e6cdcd760b4cecd1dd4907f84ac649f93b23"
L15_SNAPSHOT = Path.home() / ".cache/huggingface/hub/models--llava-hf--llava-1.5-7b-hf/snapshots/b234b804b114d9e37bb655e11cbbb5f5e971b7a9"
SMOKE = ROOT / "runs/mt_vqa_v2_reconstructed_25k_v3_20261021T100500Z/llava/smoke/manifest.json"

_STATE = {}


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def setUpModule():
    _STATE["modules"] = dict(sys.modules)
    _STATE["E"] = _load("_test_mtvqa_main_v2_eval", "249_eval_mtvqa_main_v2.py")
    _STATE["tmp"] = tempfile.TemporaryDirectory()
    top = Path(_STATE["tmp"].name) / "runs" / "mtvqa_main_v2_dev_test"
    E = _STATE["E"]
    _STATE["B"] = {m: E.Backend(m, top) for m in E.MODELS}


def tearDownModule():
    before = _STATE.pop("modules")
    for name in list(sys.modules):
        if name not in before:
            del sys.modules[name]
        elif sys.modules[name] is not before[name]:
            sys.modules[name] = before[name]
    _STATE["tmp"].cleanup()
    _STATE.clear()


def _smoke_dialogues():
    return json.loads(SMOKE.read_text())["dialogues"]


class Tables(unittest.TestCase):
    def test_request_counts_of_the_contract(self):
        E = _STATE["E"]
        self.assertEqual(E.EXPECTED_REQUESTS, {"next": {"gate": 108, "dev": 1080, "main": 300000}, "l15": {"gate": 96, "dev": 960, "main": 150000}})
        self.assertEqual(sum(sum(v.values()) for v in E.EXPECTED_REQUESTS.values()), 452244)
        self.assertIn("452,244", (ROOT / "docs/mtvqa_main_v2_contract.md").read_text())

    def test_main_arms_and_impress_only_in_gate_and_dev(self):
        E = _STATE["E"]
        self.assertEqual(E.MODELS, ("l15", "next"))
        self.assertEqual(E.PHASE_METHODS["next"]["main"], ["recompute", "fullload_async", "hyperinfer_async", E.OURS["next"]])
        self.assertEqual(E.PHASE_METHODS["l15"]["main"], ["hyperinfer_async", E.OURS["l15"]])
        for m in E.MODELS:
            self.assertNotIn("impress_official_async", E.PHASE_METHODS[m]["main"])
            for ph in ("gate", "dev"):
                arms = E.PHASE_METHODS[m][ph]
                for a in ("impress_official_async", "fullload_async", E.OURS[m], E.OURS_REPEAT[m], "hyperinfer_off", "hyperinfer_async",
                          "hyperinfer_async_repeat", "hyperinfer_async_nan"):
                    self.assertIn(a, arms)
                self.assertEqual("recompute" in arms, m == "next")
                self.assertEqual(len(arms), 9 if m == "next" else 8)

    def test_ours_ids_are_the_original_row_order_arms(self):
        E = _STATE["E"]
        self.assertEqual(E.OURS, {"next": "ours_origorder_kv25_PYR-beta-raw_packed_async", "l15": "llava15_kv_PYR-b20_origorder_packed_async"})
        self.assertNotEqual(E.OURS["l15"], "llava15_kv_PYR-b20_packed_async")      # the 2026-11-18 (importance order) arm
        self.assertEqual(E.L15_REUSED, ("recompute", "fullload_async", "impress_official_async"))


class BackendTests(unittest.TestCase):
    def test_harness_holds_every_arm_and_the_store_kinds(self):
        E, B = _STATE["E"], _STATE["B"]
        for m in E.MODELS:
            arms = B[m].SRC.ARMS
            for a in E.model_methods(m):
                self.assertIn(a, arms)
            for a in ("hyperinfer_async", "hyperinfer_off", "hyperinfer_async_repeat", "hyperinfer_async_nan"):
                self.assertEqual(arms[a]["kind"], B[m].NEW_KIND)
            kinds = B[m].M.store_kinds(E.PHASE_METHODS[m]["main"])
            want = ["raster", "impress_official", "packedorig_PYR-beta-raw"] if m == "next" else ["impress_official", "packedorig_PYR-b20"]
            self.assertEqual(sorted(kinds), sorted(want))
            # in main, HyperInfer is the only arm of the IMPRESS-layout store: it builds that store
            self.assertEqual([a for a in E.PHASE_METHODS[m]["main"] if arms[a]["kind"] == "impress_official"], ["hyperinfer_async"])

    def test_dataset_identity_row_builder_and_audit_are_replaced(self):
        E, B = _STATE["E"], _STATE["B"]
        for m in E.MODELS:
            M = B[m].M
            self.assertEqual(M.DATASET, "MT-VQA-v2-reconstructed-25k")
            self.assertEqual(M.SCHEMA, E.SCHEMA)
            self.assertEqual(M.make_row, B[m].make_row)
            self.assertEqual(M.audit_image_rows, B[m].audit)
        self.assertEqual(B["next"].M.N.DATASET, "MT-VQA-v2-reconstructed-25k")
        self.assertEqual(B["next"].M.N.SCHEMA, E.SCHEMA)

    def test_per_model_tables_do_not_leak(self):
        E, B = _STATE["E"], _STATE["B"]
        self.assertEqual(B["l15"].M.PHASE_METHODS, E.PHASE_METHODS["l15"])
        self.assertEqual(B["next"].M.PHASE_METHODS, E.PHASE_METHODS["next"])
        self.assertEqual(B["next"].M.EXPECTED_REQUESTS, E.EXPECTED_REQUESTS["next"])

    def test_row_builder_adds_the_official_vqa_score(self):
        E, B = _STATE["E"], _STATE["B"]
        d = _smoke_dialogues()[0]
        q = d["turns"][1]
        unanimous = {"question_id": 7, "answer_type": "yes/no", "question_type": "is",
                     "answers": [{"answer_id": i + 1, "answer": "no"} for i in range(10)]}
        q = dict(q, annotation=unanimous, answers=["no"] * 10)
        dialog = dict(d, turns=[d["turns"][0], q, d["turns"][2]])

        class Tok:
            eos_token_id = 2

            def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
                return "No"

        class Runner:
            class processor:
                tokenizer = Tok()

        backend = B["l15"]
        saved = backend.base_make_row
        backend.base_make_row = lambda *a, **k: {"prediction": "No", "score": 1.0, "dataset": "x", "result": {"generated_token_ids": [3]}}
        try:
            row = backend.make_row(Runner(), None, None, None, dialog=dialog, turn=2)
        finally:
            backend.base_make_row = saved
        self.assertEqual(row["dataset"], "MT-VQA-v2-reconstructed-25k")
        self.assertEqual(row["score"], 0.0)                     # official scorer: unanimous GT, prediction not normalized
        self.assertEqual(row["annotation"], unanimous)
        self.assertEqual(E.lower_score("No", unanimous), 1.0)    # the report's case-insensitive auxiliary score


class AuditTests(unittest.TestCase):
    """Backend.audit on synthetic rows of one dialogue (no store artifacts)."""

    def setUp(self):
        E = _STATE["E"]
        self.E, self.B = E, _STATE["B"]["next"]
        self.d = _smoke_dialogues()[0]
        self.methods = ["recompute", "fullload_async", E.OURS["next"]]
        self.manifest = {"dialogues": [self.d], "phase_dialogue_ids": {"gate": [self.d["dialog_id"]]}}
        self.config = {"phases": {"gate": {"methods": self.methods}}, "_file_sha256": "c", "_manifest_sha256": "m"}

    def rows(self):
        E, d, rows = self.E, self.d, []
        for m in self.methods:
            generated = {}
            for t in (1, 2, 3):
                q = d["turns"][t - 1]
                pred = "yes"
                pixel = t == 1 or m == "recompute"
                r = {"dialog_id": d["dialog_id"], "method_id": m, "turn_id": t, "image_id": d["image_id"], "phase": "gate",
                     "question_id": str(q["question_id"]), "gold": q["answers"], "dataset": E.DATASET, "schema_version": E.SCHEMA,
                     "annotation": q["annotation"], "scorer_answer": pred, "prediction": pred,
                     "score": independent_score(pred, q["annotation"])["vqa_score"],
                     "prompt": self.B.prompt(self.methods, d, t, m, generated), "tokenization": "official", "official_token_ids_match": True,
                     "config_sha256": "c", "manifest_sha256": "m", "generated_token_ids": [1, 2], "logical_request_id": f"{m}:{t}",
                     "physical_execution_id": f"p:{m}:{t}", "result": {"vision_forward_count": int(pixel)},
                     "probe_read_bytes": 0, "k_read_bytes": 0, "v_read_bytes": 0, "packed_read_bytes": 0, "ssd_read_bytes": 0,
                     "ssd_preads": 0, "pread_calls": 0, "preadv_calls": 0, "source_store": None, "geometry": {"num_layers": 32}}
                if not pixel:
                    r["source_store"] = {"kind": "x"}
                    if m == "fullload_async":
                        r.update(k_read_bytes=1000, v_read_bytes=1000, ssd_read_bytes=2000, ssd_preads=64, pread_calls=64)
                    else:
                        r.update(packed_read_bytes=3000, ssd_read_bytes=3000, ssd_preads=33, preadv_calls=33)
                rows.append(r); generated[t] = r
        return rows

    def run_audit(self, rows):
        return self.B.audit(rows, self.manifest, self.config, "gate", self.d["image_id"])

    def checks(self, rows):
        return {f["check"] for f in self.run_audit(rows)["failures"]}

    def find(self, rows, m, t):
        return next(r for r in rows if r["method_id"] == m and r["turn_id"] == t)

    def test_valid_rows_pass(self):
        out = self.run_audit(self.rows())
        self.assertEqual(out["status"], "PASS", out["failures"])
        self.assertTrue(out["t1_tokens_identical_across_arms"])

    def test_recomp_reads_nothing_in_every_turn(self):
        rows = self.rows()
        self.find(rows, "recompute", 3).update(ssd_read_bytes=10, ssd_preads=1, pread_calls=1)
        self.assertIn("pixel_request_reads_nothing", self.checks(rows))

    def test_ours_followup_reads_only_the_packed_file(self):
        rows = self.rows()
        self.find(rows, self.E.OURS["next"], 2).update(probe_read_bytes=5, ssd_read_bytes=3005)
        self.assertIn("ours_followup_reads_the_packed_file_only", self.checks(rows))
        rows = self.rows()
        self.find(rows, self.E.OURS["next"], 3).update(pread_calls=1, ssd_preads=34)
        self.assertIn("ours_followup_reads_the_packed_file_only", self.checks(rows))

    def test_score_annotation_prompt_and_tokens(self):
        rows = self.rows(); self.find(rows, "fullload_async", 2)["score"] = 0.123
        self.assertIn("official_vqa_score_recalculation", self.checks(rows))
        rows = self.rows(); self.find(rows, "fullload_async", 2)["annotation"] = {"answers": []}
        self.assertIn("official_annotation", self.checks(rows))
        rows = self.rows(); self.find(rows, "recompute", 2)["prompt"] += " "
        self.assertIn("prompt_history", self.checks(rows))
        rows = self.rows(); self.find(rows, "recompute", 1)["tokenization"] = "legacy"
        self.assertIn("official_token_ids", self.checks(rows))
        rows = self.rows(); self.find(rows, "recompute", 1)["dataset"] = "MT-GQA-reconstructed"
        self.assertIn("identity", self.checks(rows))

    def test_missing_or_duplicated_request(self):
        rows = self.rows()
        self.assertIn("request_set", self.checks(rows[:-1]))
        self.assertIn("request_set", self.checks(rows + rows[-1:]))

    def test_t1_mismatch_is_recorded_not_failed(self):
        rows = self.rows()
        self.find(rows, "fullload_async", 1)["generated_token_ids"] = [9]
        out = self.run_audit(rows)
        self.assertFalse(out["t1_tokens_identical_across_arms"])


def _transformers_major():
    import transformers
    return int(transformers.__version__.split(".")[0])


class TokenTests(unittest.TestCase):
    @unittest.skipUnless(NEXT_SNAPSHOT.is_dir() and L15_SNAPSHOT.is_dir(), "pinned tokenizer snapshots missing")
    @unittest.skipUnless(_transformers_major() == 4, "the slow legacy tokenizer of the original procedure needs transformers 4.x (the run environment)")
    def test_mtvqa_prompts_official_ids(self):
        E, B = _STATE["E"], _STATE["B"]
        fast, slow, image = TOK.load_tokenizers(str(NEXT_SNAPSHOT))
        f15, s15, i15 = TOK.load_tokenizers(str(L15_SNAPSHOT))
        methods = E.PHASE_METHODS["next"]["main"]
        for d in _smoke_dialogues():
            generated = {}
            for t in (1, 2, 3):
                prompt = B["next"].prompt(methods, d, t, methods[0], generated)
                self.assertTrue(TOK.compare(fast, slow, image, prompt, TOK.TOKENIZATION_OFFICIAL)["match"], prompt)
                legacy = TOK.compare(fast, slow, image, prompt, TOK.TOKENIZATION_LEGACY)
                self.assertEqual(len(legacy["official_ids"]) - len(legacy["path_ids"]), 1)
                p15 = B["l15"].prompt(E.PHASE_METHODS["l15"]["main"], d, t, E.PHASE_METHODS["l15"]["main"][0],
                                      {k: dict(v, method_id=E.PHASE_METHODS["l15"]["main"][0]) for k, v in generated.items()})
                self.assertEqual(TOK.collapse_image(f15(p15).input_ids, i15), TOK.official_token_ids(s15, p15))
                generated[t] = {"method_id": methods[0], "dialog_id": d["dialog_id"], "prediction": ["Yes", "two", "Red."][t - 1],
                                "logical_request_id": "x", "physical_execution_id": "y"}


class StorageTests(unittest.TestCase):
    def test_l15_store_sizes_are_scripts_206(self):
        E, B = _STATE["E"], _STATE["B"]
        s = E.l15_store_bytes(B["l15"].M)
        full = 2 * 32 * 576 * 8192 + 32 * 576 * 3 * 128 * 2 + 32 * 3 * 576 * 4 + (2 << 20)
        self.assertEqual(s["raster"], full)
        self.assertEqual(s["packedorig_PYR-b20"], 75_497_472 + (2 << 20))
        per_main_image = 2 * s["impress_official"] + s["packedorig_PYR-b20"]
        self.assertAlmostEqual(per_main_image * 25000 / 1e12, 17.9, delta=0.1)

    def test_next_kind_writes_sum_to_store_bytes_written(self):
        B = _STATE["B"]
        N = B["next"].M.N
        b = N.store_bytes(2304, 48)
        kinds = {"raster": b["raster"], "impress_official": b["written"] - b["raster"] - b[N.ORIG_KIND], N.ORIG_KIND: b[N.ORIG_KIND]}
        self.assertEqual(sum(kinds.values()), b["written"])
        self.assertGreater(kinds["impress_official"], b["impress_official"])      # written, then rewritten


class StatsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.V = _load("_test_mtvqa_main_v2_validate", "250_validate_mtvqa_main_v2.py")
        cls.R = _load("_test_mtvqa_main_v2_report", "251_report_mtvqa_main_v2.py")

    def test_resamples_are_deterministic_and_complete(self):
        a = np.concatenate(list(self.V.cluster_resamples(30)))
        b = np.concatenate(list(self.V.cluster_resamples(30)))
        self.assertEqual(a.shape, (10000, 30))
        self.assertTrue((a == b).all())

    def test_ratio_and_difference(self):
        per = np.array([[2.0, 1.0], [4.0, 2.0], [6.0, 3.0]])
        r = self.V.paired_ratio(per)
        self.assertAlmostEqual(r["ratio"], 2.0)
        self.assertAlmostEqual(r["ci_low"], 2.0); self.assertAlmostEqual(r["ci_high"], 2.0)
        per = np.array([[1.0, 0.0, 2.0], [2.0, 1.0, 2.0], [0.0, 0.0, 2.0]])
        d = self.V.paired_diff(per)
        self.assertAlmostEqual(d["diff"], (3.0 - 1.0) / 6.0)
        self.assertLessEqual(d["ci_low"], d["diff"]); self.assertGreaterEqual(d["ci_high"], d["diff"])

    def test_report_pairs_the_common_dialogues(self):
        R = self.R
        cells = {"A": {}, "B": {}}
        for i in range(6):
            for t in (1, 2, 3):
                cells["A"][(f"d{i}", t)] = {"image": f"i{i}", "score": 1.0, "lower": 1.0, "ttft": 2.0, "bytes": 0, "reads": 0, "tok": "a", "h": None}
                if i < 4:
                    cells["B"][(f"d{i}", t)] = {"image": f"i{i}", "score": 0.0, "lower": 1.0, "ttft": 1.0, "bytes": 0, "reads": 0, "tok": "a", "h": None}
        self.assertEqual(R.restrict_common(cells, ["A", "B"]), 4)
        self.assertEqual(len(cells["A"]), 12)
        out, n = R.bootstrap("l15", cells, ["A", "B"], [("A", "B")], [("A", "B")])
        self.assertEqual(n, 4)
        self.assertAlmostEqual(out["d:A:B:score"]["value"], 100.0)
        self.assertAlmostEqual(out["d:A:B:lower"]["value"], 0.0)
        self.assertAlmostEqual(out["r:A:B:ttft"]["value"], 2.0)


class DriverTests(unittest.TestCase):
    def test_driver(self):
        path = ROOT / "scripts/run_mtvqa_main_v2.sh"
        text = path.read_text()
        self.assertEqual(subprocess.run(["bash", "-n", str(path)]).returncode, 0)
        for s in ("setsid nohup", "flock -n 9", 'MODELS="l15 next"', "249_eval_mtvqa_main_v2.py", "250_validate_mtvqa_main_v2.py",
                  "251_report_mtvqa_main_v2.py", "--smart before", "--smart after", "check tokens --stage tokens", "/envs/mllm_ft/bin/python"):
            self.assertIn(s, text)
        self.assertNotIn("read -p", text)
        self.assertTrue(path.stat().st_mode & 0o111)


if __name__ == "__main__":
    unittest.main()
