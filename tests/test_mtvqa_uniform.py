"""CPU contracts of the MT-VQA(25k) run with the uniform Ours
(docs/mtvqa_uniform_contract.md; scripts/mtvqa_uniform_common.py, scripts 255 / 256, scripts/run_mtvqa_uniform.sh).

No model is loaded and nothing is written outside a temporary directory.  What is pinned:

* the per-model arm / phase tables and request counts of the contract; no PyramidKV-style arm in any phase;
* the configured private copy of scripts/249: run identity, the backend applies the uniform swap before
  scripts/249 checks its arms, the per-model tables do not leak, the vector documents copied into a run
  are the existing uniform files;
* the uniform gates on synthetic rows / evidence (layer budget and bytes, rows against the FullLoad store,
  turn-1 tokens against earlier records, HyperInfer tokens against the recorded IMPRESS);
* the earlier records the gates read exist with the fields they need; the driver and the contract.

Every module loaded here is removed from ``sys.modules`` again at the end.
"""
from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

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
    import mtvqa_uniform_common as MC
    import ours_uniform_common as UC
    _STATE["MC"], _STATE["UC"] = MC, UC
    _STATE["E"] = _load("_test_mtvqa_uniform_eval", "255_eval_mtvqa_uniform.py")
    _STATE["V"] = _load("_test_mtvqa_uniform_gates", "256_validate_mtvqa_uniform.py")
    _STATE["tmp"] = tempfile.TemporaryDirectory()
    top = Path(_STATE["tmp"].name) / "runs" / "mtvqa_uniform_dev_test"
    _STATE["top"] = top
    _STATE["B"] = {m: _STATE["E"].Backend(m, top) for m in MC.MODELS}


def tearDownModule():
    before = _STATE.pop("modules")
    for name in list(sys.modules):
        if name not in before:
            del sys.modules[name]
        elif sys.modules[name] is not before[name]:
            sys.modules[name] = before[name]
    _STATE["tmp"].cleanup()
    _STATE.clear()


class Tables(unittest.TestCase):
    def test_request_counts_of_the_contract(self):
        MC = _STATE["MC"]
        self.assertEqual(MC.EXPECTED_REQUESTS, {"l15": {"gate": 108, "dev": 1080, "main": 150000}, "next": {"gate": 120, "dev": 1200, "main": 300000}})

    def test_main_arms(self):
        MC, UC = _STATE["MC"], _STATE["UC"]
        self.assertEqual(MC.PHASE_METHODS["l15"]["main"], ["hyperinfer_async", UC.OURS["l15"]])
        self.assertEqual(MC.PHASE_METHODS["next"]["main"], ["recompute", "fullload_async", "hyperinfer_async", UC.OURS["next"]])
        for m in MC.MODELS:
            self.assertNotIn("impress_official_async", MC.PHASE_METHODS[m]["main"])
            for ph in ("gate", "dev"):
                arms = MC.PHASE_METHODS[m][ph]
                for a in ("fullload_async", "impress_official_async", UC.OURS_SYNC[m], UC.OURS[m], UC.OURS_REPEAT[m],
                          "hyperinfer_off", "hyperinfer_async", "hyperinfer_async_repeat", "hyperinfer_async_nan"):
                    self.assertIn(a, arms)
                self.assertEqual("recompute" in arms, m == "next")
            for ph in MC.PHASES:
                self.assertFalse(any("PYR" in a for a in MC.PHASE_METHODS[m][ph]))

    def test_private_copy_is_configured(self):
        MC, X = _STATE["MC"], _STATE["E"].X
        self.assertEqual((X.SCHEMA, X.RUN_PREFIX, X.DRIVER), ("mtvqa-uniform-v1", "mtvqa_uniform_", "scripts/run_mtvqa_uniform.sh"))
        self.assertEqual(X.CONTRACT, ROOT / "docs/mtvqa_uniform_contract.md")
        self.assertEqual(X.PHASE_METHODS, MC.PHASE_METHODS)
        self.assertEqual(X.EXPECTED_REQUESTS, MC.EXPECTED_REQUESTS)
        self.assertEqual(X.E1.SCHEMA, "mtvqa-uniform-v1")
        self.assertIs(X.Backend, _STATE["E"].Backend)
        V = _STATE["V"]
        self.assertEqual(V.E.PHASE_METHODS, MC.PHASE_METHODS)
        self.assertEqual(V.E.OURS, MC.OURS)
        self.assertIsNot(V.E, X)

    def test_the_module_other_code_imports_is_untouched(self):
        plain = _load("_test_mtvqa_uniform_plain249", "249_eval_mtvqa_main_v2.py")
        self.assertEqual(plain.RUN_PREFIX, "mtvqa_main_v2_")
        self.assertIn("PYR", plain.OURS["next"])
        self.assertFalse(getattr(plain.E1.Backend, "_uniform_swap", False))


class BackendChecks(unittest.TestCase):
    def test_swap_and_arms(self):
        MC, UC = _STATE["MC"], _STATE["UC"]
        for m, B in _STATE["B"].items():
            self.assertEqual(B.names["vector"], UC.VECTOR[m])
            self.assertEqual(B.kind, UC.ORIG_KIND[m])
            self.assertEqual(B.M.VECTOR, UC.VECTOR[m])
            arms = B.SRC.ARMS
            for a in MC.PHASE_METHODS[m]["gate"]:
                self.assertIn(a, arms)
            self.assertEqual(arms[UC.OURS[m]], {"family": "ours", "kind": UC.ORIG_KIND[m], "async": True, "display": "Ours"})
            self.assertEqual(arms[UC.OURS_SYNC[m]]["async"], False)
            self.assertEqual(B.M.DATASET, "MT-VQA-v2-reconstructed-25k")
            self.assertEqual(B.M.SCHEMA, "mtvqa-uniform-v1")
            kinds = B.M.store_kinds(MC.PHASE_METHODS[m]["main"])
            self.assertIn(UC.ORIG_KIND[m], kinds)
            self.assertEqual("raster" in kinds, m == "next")

    def test_tables_do_not_leak_between_models(self):
        MC = _STATE["MC"]
        for m, B in _STATE["B"].items():
            self.assertEqual(B.M.PHASE_METHODS, MC.PHASE_METHODS[m])
            self.assertEqual(B.M.EXPECTED_REQUESTS, MC.EXPECTED_REQUESTS[m])

    def test_copy_vectors_are_the_existing_uniform_files(self):
        UC, X = _STATE["UC"], _STATE["E"].X
        top = Path(_STATE["tmp"].name) / "copy_vectors"
        top.mkdir()
        # the entries store repository-relative paths, so the copy is made under the repository's scratch-free temp name
        import shutil
        work = ROOT / "runs" / "._test_mtvqa_uniform_vectors"
        if work.exists():
            shutil.rmtree(work)
        work.mkdir()
        try:
            out = X.copy_vectors(work, _STATE["B"])
            for m in ("l15", "next"):
                self.assertEqual(out[m]["vector"], UC.VECTOR[m])
                self.assertEqual(UC.sha(work / "vectors" / out[m]["file"]), UC.VECTOR_FILE_SHA[m])
                self.assertEqual(out[m]["layer_budgets"][UC.VECTOR[m]]["layer_keep_ratios"], [0.25] * 32)
            self.assertEqual(out["l15"]["rows_per_layer_N576"], [144] * 32)
        finally:
            shutil.rmtree(work)

    def test_store_sizes_equal_the_earlier_ours(self):
        X, UC = _STATE["E"].X, _STATE["UC"]
        s = X.l15_store_bytes(_STATE["B"]["l15"].M)
        self.assertEqual(s[UC.ORIG_KIND["l15"]], 75_497_472 + (2 << 20))
        N = _STATE["B"]["next"].M.N
        b = N.store_bytes(2400, 38)
        self.assertIn(UC.ORIG_KIND["next"], b)
        self.assertGreater(b[UC.ORIG_KIND["next"]], 2 * 32 * 600 * 8192)


def _row(method, d, t, toks, **kw):
    return dict({"method_id": method, "dialog_id": d, "turn_id": t, "generated_token_ids": list(toks), "ssd_read_bytes": 0, "image_id": "img"}, **kw)


class Gates(unittest.TestCase):
    def test_u1_budget_and_bytes(self):
        V, UC = _STATE["V"], _STATE["UC"]
        ours = UC.OURS["l15"]
        keys = [("d", 1), ("d", 2), ("d", 3)]
        rows = {(ours, "d", t): _row(ours, "d", t, [1], ssd_read_bytes=0 if t == 1 else 100) for t in (1, 2, 3)}
        pyr = {("d", t): {"ssd_read_bytes": 100} for t in (2, 3)}
        ev = {"img": {"counts": {"status": "PASS", "N": 576, "k": 144}}}
        self.assertEqual(V.u1_budget(ev, rows, keys, pyr, ours)["status"], "PASS")
        pyr[("d", 3)]["ssd_read_bytes"] = 101
        out = V.u1_budget(ev, rows, keys, pyr, ours)
        self.assertEqual((out["status"], out["byte_mismatches"]), ("FAIL", 1))
        self.assertEqual(V.u1_budget({"img": {"counts": {"status": "FAIL"}}}, rows, keys, {("d", t): {"ssd_read_bytes": 100} for t in (2, 3)}, ours)["status"], "FAIL")
        self.assertEqual(V.u1_budget({"img": None}, rows, keys, {("d", t): {"ssd_read_bytes": 100} for t in (2, 3)}, ours)["status"], "FAIL")

    def test_u2_rows(self):
        V = _STATE["V"]
        good = {"status": "PASS", "kv_rows_compared": 10, "kv_rows_different": 0}
        self.assertEqual(V.u2_rows({"a": {"rows_vs_fullload_store": good}})["status"], "PASS")
        self.assertEqual(V.u2_rows({"a": {"rows_vs_fullload_store": good}, "b": {"counts": {}}})["status"], "FAIL")      # an image without the comparison
        self.assertEqual(V.u2_rows({"a": {"rows_vs_fullload_store": dict(good, status="FAIL", kv_rows_different=1)}})["status"], "FAIL")

    def test_u5_turn1(self):
        V = _STATE["V"]
        keys = [("d", 1), ("d", 2)]
        rows = {(m, "d", 1): _row(m, "d", 1, [5, 2]) for m in ("a", "b")}
        earlier = {"ReComp": {("d", 1): {"generated_token_ids": [5, 2]}}}
        self.assertEqual(V.u5_turn1(rows, keys, ["a", "b"], earlier, ["ReComp"])["status"], "PASS")
        self.assertEqual(V.u5_turn1(rows, keys, ["a", "b"], earlier, [])["status"], "PASS")
        earlier["ReComp"][("d", 1)]["generated_token_ids"] = [5, 3]
        self.assertEqual(V.u5_turn1(rows, keys, ["a", "b"], earlier, ["ReComp"])["status"], "FAIL")
        self.assertEqual(V.u5_turn1(rows, keys, ["a", "b"], {"ReComp": {}}, ["ReComp"])["status"], "FAIL")       # a missing record is not a pass
        rows[("b", "d", 1)]["generated_token_ids"] = [9]
        self.assertEqual(V.u5_turn1(rows, keys, ["a", "b"], earlier, [])["status"], "FAIL")

    def test_h6_recorded_impress(self):
        V = _STATE["V"]
        keys = [("d", 1), ("d", 2)]
        rows = {(V.HYPER, "d", t): _row(V.HYPER, "d", t, [t]) for t in (1, 2)}
        old = {("d", t): {"generated_token_ids": [t]} for t in (1, 2)}
        self.assertEqual(V.h6_recorded_impress(rows, keys, old)["status"], "PASS")
        old[("d", 2)]["generated_token_ids"] = [7]
        self.assertEqual(V.h6_recorded_impress(rows, keys, old)["mismatches"], 1)

    def test_admission_needs_every_step_of_this_freeze(self):
        V = _STATE["V"]
        top = Path(_STATE["tmp"].name) / "runs" / "mtvqa_uniform_dev_admit"
        (top / "gates").mkdir(parents=True)
        config = {"_file_sha256": "abc"}
        for name in ("tests", "tokens", "next_gate", "next_dev", "l15_gate"):
            (top / "gates" / f"{name}.json").write_text(json.dumps({"status": "PASS", "config_sha256": "abc"}))
        self.assertEqual(V.stage_admit(top, "next", config)["status"], "PASS")
        self.assertEqual(V.stage_admit(top, "l15", config)["status"], "FAIL")                 # l15_dev is missing
        (top / "gates" / "l15_dev.json").write_text(json.dumps({"status": "PASS", "config_sha256": "another freeze"}))
        self.assertEqual(V.stage_admit(top, "l15", config)["status"], "FAIL")


class EarlierRecords(unittest.TestCase):
    def test_reference_runs_exist(self):
        MC, V = _STATE["MC"], _STATE["V"]
        self.assertTrue((V.E.L15_REF_RUN / "main_execution_complete.json").exists())
        self.assertTrue((MC.NEXT_PYR_RUN / "llava" / "main" / "main" / "images").is_dir())
        self.assertTrue((MC.STOPPED_RUN / "STATUS_STOPPED.json").exists())

    def test_one_image_of_each_earlier_record(self):
        MC, V = _STATE["MC"], _STATE["V"]
        image = sorted(p.name for p in (MC.NEXT_PYR_RUN / "llava" / "main" / "main" / "images").iterdir())[0]
        cells = V.earlier_rows("next", [image])["Ours(PYR)"]
        self.assertEqual(sorted(t for _, t in cells), [1, 2, 3])
        self.assertTrue(all(r["ssd_read_bytes"] > 0 for (d, t), r in cells.items() if t > 1))
        old = V.earlier_rows("l15", [image])
        self.assertEqual(sorted(old), ["FullLoad", "IMPRESS", "Ours(PYR)", "ReComp"])
        for name, c in old.items():
            self.assertEqual(sorted(t for _, t in c), [1, 2, 3], name)
        self.assertTrue(all(r["ssd_read_bytes"] == 75_497_472 for (d, t), r in old["Ours(PYR)"].items() if t > 1))


class Driver(unittest.TestCase):
    def test_driver(self):
        script = ROOT / "scripts/run_mtvqa_uniform.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(script)]).returncode, 0)
        out = subprocess.run(["bash", str(script), "runs/mtvqa_main_v2_x"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 2)
        text = script.read_text()
        for needle in ("MTVQA_UNIFORM_DETACHED", "255_eval_mtvqa_uniform.py", "256_validate_mtvqa_uniform.py", "--stage qindep", "--stage tokens",
                       "--stage admit", "--stage posthoc", 'MODELS="l15 next"', "no further measurement is started"):
            self.assertIn(needle, text)
        self.assertNotIn("249_eval_mtvqa_main_v2.py", text)

    def test_chain_runner(self):
        script = ROOT / "scripts/run_ours_uniform_chain.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(script)]).returncode, 0)
        self.assertIn("MTVQA_UNIFORM_DETACHED=1", script.read_text())

    def test_contract(self):
        MC, UC = _STATE["MC"], _STATE["UC"]
        text = MC.CONTRACT.read_text()
        for needle in ("ceil(0.25·N)", "tokenization=\"official\"", "runs/llava15_mtvqa_impress_code_20261118T053221Z", "STATUS_STOPPED.json",
                       UC.VECTOR_SOURCE["next"].name, UC.VECTOR_SOURCE["l15"].name, "150,000", "300,000"):
            self.assertIn(needle, text)


if __name__ == "__main__":
    unittest.main()
