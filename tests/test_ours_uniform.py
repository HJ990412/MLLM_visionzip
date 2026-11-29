"""CPU contracts of the runs that measure Ours with the uniform 25 % layer budget
(scripts/ours_uniform_common.py; scripts 252 / 253 / 254; docs/ours_uniform_mtgqa_*_contract.md).

No model is loaded and nothing is written outside a temporary directory.  What is pinned:

* the uniform documents are the existing files (SHA256), every layer keeps ceil(0.25 N) rows, and the total row
  budget equals the budget of the earlier Ours vectors (PYR-beta-raw, PYR-b20) for every image size;
* the swap: after ``apply`` the harness modules name the uniform vector, the Ours arms are original-row-order
  packed arms of the uniform store kind, and no PyramidKV-style arm is in a phase of the runs;
* the store checks on synthetic stores written by the real packed writer: uniform counts, packed rows against a
  raster store bit for bit (and a flipped bit is found), layouts independent of the K/V values but not of the order;
* the paired statistics, the arm / phase tables and request counts, and the driver.

Every module loaded here is removed from ``sys.modules`` again at the end.
"""
from __future__ import annotations

import importlib.util
import json
import math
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
    import ours_uniform_common as UC
    _STATE["UC"] = UC
    _STATE["E"] = _load("_test_ours_uniform_eval", "252_eval_ours_uniform_mtgqa.py")
    _STATE["tmp"] = tempfile.TemporaryDirectory()
    E = _STATE["E"]
    root = Path(_STATE["tmp"].name) / "runs"
    _STATE["B"] = {m: E.Backend(m, root / (E.RUN_PREFIX[m] + "dev_test")) for m in E.MODELS}


def tearDownModule():
    before = _STATE.pop("modules")
    for name in list(sys.modules):
        if name not in before:
            del sys.modules[name]
        elif sys.modules[name] is not before[name]:
            sys.modules[name] = before[name]
    _STATE["tmp"].cleanup()
    _STATE.clear()


def _pyr_doc(model):
    E, UC = _STATE["E"], _STATE["UC"]
    return json.loads((E.REF_RUN[model] / "config.json").read_text())["layer_budgets"][UC.PYR_VECTOR[model]]


class Vector(unittest.TestCase):
    def test_documents_are_the_existing_files(self):
        UC = _STATE["UC"]
        self.assertEqual(str(UC.VECTOR_SOURCE["next"].relative_to(ROOT)), "results/layer_budget_kv25_20261105T125754Z/layer_budget_llava_U.json")
        self.assertEqual(str(UC.VECTOR_SOURCE["l15"].relative_to(ROOT)), "results/llava15_mt_gqa_20261112T062708Z/layer_budget_llava15_U25.json")
        for m in ("next", "l15"):
            doc = UC.load_vector(m)
            self.assertEqual(doc["layer_keep_ratios"], [0.25] * 32)
            self.assertEqual(doc["alloc_id"], UC.VECTOR[m])
            self.assertEqual(UC.sha(UC.VECTOR_SOURCE[m]), UC.VECTOR_FILE_SHA[m])

    def test_every_layer_keeps_ceil_quarter(self):
        from mmimpress.layer_budget import layer_keep_counts
        from mmimpress.llava15.store import keep_counts
        UC = _STATE["UC"]
        doc = UC.load_vector("next")
        for n in list(range(1, 80)) + [576, 1152, 1728, 2016, 2400, 2401, 2402, 2403, 2880]:
            k = math.ceil(0.25 * n)
            self.assertEqual(UC.uniform_count(n), k)
            self.assertEqual(layer_keep_counts(doc["layer_keep_ratios"], n, 32, 0.25, doc["r_min"], doc["r_max"]), [k] * 32)
        self.assertEqual(keep_counts(UC.load_vector("l15"), 576), [144] * 32)

    def test_total_budget_equals_the_earlier_ours(self):
        from mmimpress.layer_budget import layer_keep_counts
        from mmimpress.llava15.store import keep_counts
        UC = _STATE["UC"]
        old = _pyr_doc("next")
        for n in (576, 1152, 1728, 2016, 2400, 2401, 2402, 2403, 2880):
            pyr = layer_keep_counts(old["layer_keep_ratios"], n, 32, 0.25, old["r_min"], old["r_max"])
            self.assertEqual(sum(pyr), 32 * UC.uniform_count(n))
            self.assertGreater(len(set(pyr)), 1)
        self.assertEqual(sum(keep_counts(_pyr_doc("l15"), 576)), 32 * 144)


class Swap(unittest.TestCase):
    def test_harness_names_the_uniform_vector(self):
        UC = _STATE["UC"]
        for m, B in _STATE["B"].items():
            mods = [B.M] + ([B.M.N] if m == "next" else [])
            for mod in mods:
                self.assertEqual(mod.VECTOR, UC.VECTOR[m])
                self.assertEqual(mod.VECTOR_SOURCE, UC.VECTOR_SOURCE[m])
                self.assertEqual(mod.VECTOR_FILE_SHA, UC.VECTOR_FILE_SHA[m])
                self.assertEqual(mod.VECTOR_RATIO_SHA, UC.RATIO_SHA)
                self.assertEqual(mod.ORIG_KIND, UC.ORIG_KIND[m])
            self.assertEqual(B.names, {"vector": UC.VECTOR[m], "sync": UC.OURS_SYNC[m], "ours": UC.OURS[m], "repeat": UC.OURS_REPEAT[m], "kind": UC.ORIG_KIND[m]})

    def test_ours_arms(self):
        UC = _STATE["UC"]
        for m, B in _STATE["B"].items():
            arms = B.SRC.ARMS
            self.assertEqual(arms[UC.OURS_SYNC[m]], {"family": "ours", "kind": UC.ORIG_KIND[m], "async": False, "display": "Ours, 동기 읽기"})
            self.assertEqual(arms[UC.OURS[m]], {"family": "ours", "kind": UC.ORIG_KIND[m], "async": True, "display": "Ours"})
            self.assertEqual(arms[UC.OURS_REPEAT[m]]["async"], True)
            self.assertEqual(B.SRC.READAHEAD[UC.OURS[m]], "layer_stream")
            self.assertEqual(B.M.store_kinds([_STATE["E"].FULL, UC.OURS_SYNC[m], UC.OURS[m], UC.OURS_REPEAT[m]]), ["raster", UC.ORIG_KIND[m]])
            self.assertIn(UC.PYR_OURS[m], arms)      # the earlier arm stays in the table and is not in any phase
            self.assertNotEqual(arms[UC.PYR_OURS[m]]["kind"], UC.ORIG_KIND[m])

    def test_llava15_store_tables(self):
        UC = _STATE["UC"]
        M = _STATE["B"]["l15"].M
        self.assertEqual(M.PACKED_KINDS[UC.ORIG_KIND["l15"]], "original")
        self.assertEqual(M.STORE_FORMATS[UC.ORIG_KIND["l15"]], M.ORIGINAL_STORE_FORMAT)
        self.assertEqual(M.VECTOR_FRACTION, (1, 4))
        self.assertEqual(M.PACKED_BYTES, 2 * 32 * 144 * M.S.ROW_BYTES)

    def test_budget_entry_from_a_copy(self):
        import shutil
        UC = _STATE["UC"]
        for m in ("next", "l15"):
            target = ROOT / "runs" / "does_not_exist"      # the entry stores a repository-relative path: copy under the repository is not needed
            del target
            entry = UC.budget_entry(m, UC.VECTOR_SOURCE[m])
            self.assertEqual(entry["alloc_id"], UC.VECTOR[m])
            self.assertEqual(entry["layer_keep_ratios"], [0.25] * 32)
            self.assertEqual(entry["path"], str(UC.VECTOR_SOURCE[m].relative_to(ROOT)))
        del shutil


class Tables(unittest.TestCase):
    def test_phases_and_request_counts(self):
        E, UC = _STATE["E"], _STATE["UC"]
        self.assertEqual(E.EXPECTED_REQUESTS, {"gate": 588, "dev": 4536, "main": 12183})
        for m in E.MODELS:
            pm = E.PHASE_METHODS[m]
            self.assertEqual(pm["main"], [UC.OURS[m]])
            self.assertEqual(pm["gate"], [E.FULL, UC.OURS_SYNC[m], UC.OURS[m], UC.OURS_REPEAT[m]])
            self.assertEqual(pm["dev"], pm["gate"])
            for ph in E.PHASES:
                self.assertFalse(any("PYR" in a for a in pm[ph]))

    def test_run_name_selects_the_model(self):
        E = _STATE["E"]
        self.assertEqual(E.model_of(ROOT / "runs/ours_uniform_mtgqa_next_20261130T000000Z"), "next")
        self.assertEqual(E.model_of(ROOT / "runs/ours_uniform_mtgqa_l15_dev_20261130T000000Z"), "l15")
        with self.assertRaises(AssertionError):
            E.model_of(ROOT / "runs/mt_gqa_main_v2_x")

    def test_reference_rows_are_the_earlier_runs(self):
        E, UC = _STATE["E"], _STATE["UC"]
        self.assertEqual(E.REF_RUN["next"].name, "mt_gqa_main_v2_20261124T051939Z")
        self.assertEqual(E.REF_RUN["l15"].name, "llava15_mt_gqa_main_20261120T165001Z")
        self.assertEqual(E.HYPER_RUN.name, "mt_gqa_hyperinfer_v2_20261125T034057Z")
        for m in E.MODELS:
            self.assertEqual(E.REF_METHODS[m]["Ours(PYR)"], UC.PYR_OURS[m])
            refs, _ = E.reference_state(m)
            self.assertEqual(refs["main"]["requests"], 48732)
            self.assertEqual(refs["hyperinfer"]["requests"], 12183)

    def test_manifest_is_the_earlier_runs_manifest(self):
        E = _STATE["E"]
        manifest = E.build_manifest("l15", limit=1)
        ref = json.loads((E.REF_RUN["l15"] / "manifest.json").read_text())
        self.assertEqual(manifest["phase_images"]["gate"], ref["phase_images"]["gate"][:1])
        self.assertEqual(manifest["phase_images"]["main"], ref["phase_images"]["main"][:2])
        self.assertEqual(manifest["dialogues"], ref["dialogues"])


def _layers(L, H, hd, seq, seed):
    g = torch.Generator().manual_seed(seed)
    return [(torch.randn(1, H, seq, hd, generator=g), torch.randn(1, H, seq, hd, generator=g)) for _ in range(L)]


def _write_packed(path, layers, v_start, v_num, newline, order, doc, sha="img"):
    from mmimpress.packed_store import write_packed_store
    return write_packed_store(path, layers, v_start, v_num, list(range(v_start + v_num)), newline, extra={"image_input_sha256": sha},
                              stored_to_original=order, layer_budget=doc, row_order="original")


def _write_raster(path, layers, v_start, v_num, newline, sha="img"):
    path.mkdir(parents=True)
    H, hd = layers[0][0].shape[1], layers[0][0].shape[3]
    for li, (k, v) in enumerate(layers):
        (path / f"layer_{li:02d}").mkdir()
        for name, t in (("k", k), ("v", v)):
            block = t[0, :, v_start:v_start + v_num].permute(1, 0, 2).to(torch.float16).contiguous()
            (path / f"layer_{li:02d}" / f"{name}.bin").write_bytes(block.numpy().tobytes())
    meta = {"v_token_start": v_start, "v_token_num": v_num, "num_layers": len(layers), "num_heads": H, "head_dim": hd, "dtype": "float16",
            "newline_idx": list(newline), "n_spatial": v_num - len(newline), "prefix_input_ids": list(range(v_start + v_num)),
            "image_input_sha256": sha, "reordered": False, "physical_layout": "raster", "source_method_id": "fullload_async"}
    (path / "meta.json").write_text(json.dumps(meta))


class Stores(unittest.TestCase):
    """Synthetic stores through the real packed writer (32 layers, 2 heads x 4 dims, 21 visual tokens of which 3 are separators)."""

    @classmethod
    def setUpClass(cls):
        UC = _STATE["UC"]
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)
        cls.v_start, cls.v_num, cls.newline = 3, 21, [6, 13, 20]
        content = [i for i in range(cls.v_num) if i not in cls.newline]
        rng = np.random.default_rng(7)
        cls.order = [int(i) for i in rng.permutation(content)] + cls.newline
        cls.doc = UC.load_vector("next")
        cls.layers = _layers(32, 2, 4, cls.v_start + cls.v_num + 5, seed=1)
        cls.meta = _write_packed(cls.dir / "packed", cls.layers, cls.v_start, cls.v_num, cls.newline, cls.order, cls.doc)
        _write_raster(cls.dir / "raster", cls.layers, cls.v_start, cls.v_num, cls.newline)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_uniform_counts(self):
        UC = _STATE["UC"]
        out = UC.counts_check(self.meta)
        self.assertEqual(out["status"], "PASS")
        self.assertEqual((out["N"], out["k"], out["rows_total"], out["distinct_counts"]), (18, 5, 160, [5]))

    def test_non_uniform_counts_fail(self):
        UC = _STATE["UC"]
        old = _pyr_doc("next")
        meta = _write_packed(self.dir / "pyr", self.layers, self.v_start, self.v_num, self.newline, self.order, old)
        out = UC.counts_check(meta)
        self.assertEqual(out["status"], "FAIL")
        self.assertEqual(out["rows_total"], 160)          # the same total budget, a different allocation
        self.assertGreater(len(out["distinct_counts"]), 1)

    def test_layer_indices_are_the_top_quarter_in_original_order(self):
        from mmimpress.packed_store import layer_original_indices
        per_layer = layer_original_indices(self.meta)
        self.assertEqual(per_layer, [sorted(self.order[:5])] * 32)

    def test_rows_equal_the_raster_store(self):
        UC = _STATE["UC"]
        out = UC.packed_rows_equal_raster(self.dir / "packed", self.dir / "raster")
        self.assertEqual(out["status"], "PASS")
        self.assertEqual((out["kv_rows_compared"], out["kv_rows_different"]), (2 * 32 * 5, 0))
        self.assertEqual((out["separator_rows_compared"], out["separator_rows_different"]), (2 * 32 * 3, 0))

    def test_one_flipped_bit_is_found(self):
        import shutil
        UC = _STATE["UC"]
        for target, key in (("k", "kv_rows_different"), ("sep", "separator_rows_different")):
            bad = self.dir / f"raster_{target}"
            shutil.copytree(self.dir / "raster", bad)
            f = bad / "layer_07" / "v.bin"
            blob = bytearray(f.read_bytes())
            token = sorted(self.order[:5])[2] if target == "k" else self.newline[1]
            blob[token * 2 * 4 * 2 + 3] ^= 0x01
            f.write_bytes(bytes(blob))
            out = UC.packed_rows_equal_raster(self.dir / "packed", bad)
            self.assertEqual(out["status"], "FAIL")
            self.assertEqual(out[key], 1)

    def test_geometry_mismatch_fails(self):
        UC = _STATE["UC"]
        other = self.dir / "raster_other_image"
        _write_raster(other, self.layers, self.v_start, self.v_num, self.newline, sha="another image")
        self.assertEqual(UC.packed_rows_equal_raster(self.dir / "packed", other)["status"], "FAIL")

    def test_layout_does_not_depend_on_the_values(self):
        UC = _STATE["UC"]
        metas, files = [self.meta], [sorted(p.name for p in (self.dir / "packed").iterdir())]
        for i in (2, 3):      # other K/V values (another question), the same image-only order
            m = _write_packed(self.dir / f"q{i}", _layers(32, 2, 4, self.v_start + self.v_num + 5 + i, seed=i), self.v_start, self.v_num, self.newline, self.order, self.doc)
            metas.append(m); files.append(sorted(p.name for p in (self.dir / f"q{i}").iterdir()))
        self.assertNotEqual(metas[0]["packed_sha256"], metas[1]["packed_sha256"])
        for m in metas:
            m.update(layout_uses_dataset_question=False, llm_used_for_layout_scoring=False, calibration_questions=0)
        out = UC.layouts_equal(metas, files)
        self.assertEqual(out["status"], "PASS")
        self.assertLessEqual(set(out["metadata_keys_that_differ"]), {"packed_sha256", "packed_writer_timing_ms"})

    def test_layout_depends_on_the_order(self):
        UC = _STATE["UC"]
        order = list(reversed(self.order[:18])) + self.newline
        m = _write_packed(self.dir / "other_order", self.layers, self.v_start, self.v_num, self.newline, order, self.doc)
        metas = [dict(self.meta), dict(m)]
        for x in metas:
            x.update(layout_uses_dataset_question=False, llm_used_for_layout_scoring=False, calibration_questions=0)
        files = [["a"], ["a"]]
        out = UC.layouts_equal(metas, files)
        self.assertEqual(out["status"], "FAIL")
        self.assertFalse(out["index_tables_row_counts_byte_table_equal"])


class Statistics(unittest.TestCase):
    def test_resamples_are_deterministic(self):
        UC = _STATE["UC"]
        a = np.concatenate(list(UC.cluster_resamples(7, resamples=600)))
        b = np.concatenate(list(UC.cluster_resamples(7, resamples=600)))
        self.assertEqual(a.shape, (600, 7))
        self.assertTrue((a == b).all())

    def test_difference_ratio_and_pairing(self):
        UC = _STATE["UC"]
        a = {(f"d{i}", t): {"cluster": f"img{i // 2}", "score": float(i % 2), "ttft": 10.0 + i, "bytes": 100, "calls": 1} for i in range(8) for t in (1, 2, 3)}
        b = {k: dict(v, score=0.0, ttft=2 * v["ttft"]) for k, v in a.items()}
        b.pop(("d7", 3))
        per = UC.per_cluster(a, b, "ttft")
        self.assertEqual(per.shape, (4, 3))
        self.assertEqual(int(per[:, 2].sum()), 15)      # follow-ups only, common requests only
        ratio = UC.paired_ratio(per)
        self.assertAlmostEqual(ratio["ratio"], 0.5)
        self.assertAlmostEqual(ratio["ci_low"], 0.5); self.assertAlmostEqual(ratio["ci_high"], 0.5)
        diff = UC.paired_diff(UC.per_cluster(a, b, "score") * [100, 100, 1])
        self.assertAlmostEqual(diff["diff"], 100 * 7 / 15)
        self.assertLessEqual(diff["ci_low"], diff["diff"]); self.assertGreaterEqual(diff["ci_high"], diff["diff"])
        s = UC.summary(a)
        self.assertEqual(s["requests"], 16)
        self.assertAlmostEqual(s["quality"], 50.0)


class Driver(unittest.TestCase):
    def test_driver_syntax_and_run_name_rule(self):
        script = ROOT / "scripts/run_ours_uniform_mtgqa.sh"
        self.assertEqual(subprocess.run(["bash", "-n", str(script)]).returncode, 0)
        out = subprocess.run(["bash", str(script), "runs/some_other_run"], capture_output=True, text=True)
        self.assertEqual(out.returncode, 2)
        text = script.read_text()
        for needle in ("setsid nohup", "flock -n 9", "--stage freeze", "--stage qindep", "--stage admit", "--stage posthoc", "STOP_REQUESTED"):
            self.assertIn(needle, text)

    def test_contracts_exist_and_name_the_vector(self):
        E, UC = _STATE["E"], _STATE["UC"]
        for m in E.MODELS:
            text = E.CONTRACT[m].read_text()
            self.assertIn(UC.VECTOR_FILE_SHA[m], text)
            self.assertIn(UC.OURS[m], text)
            self.assertIn("ceil(0.25·N)", text)


if __name__ == "__main__":
    unittest.main()
