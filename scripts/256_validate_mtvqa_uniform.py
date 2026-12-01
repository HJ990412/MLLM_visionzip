#!/usr/bin/env python3
"""Gates of the MT-VQA run with the uniform Ours (contract docs/mtvqa_uniform_contract.md, section 6).

  --stage tests                the existing test suites, both environments (no new failure); the new test file
  --stage tokens               LLaVA-NeXT: the 25,000 T1 prompts give the original-LLaVA ids (judged); follow-ups by proxy history (reported)
  --stage gate  --model M      every gate below on the 4 gate images
  --stage dev   --model M      the same on the 40 pilot images + the pilot table (reported)
  --stage admit --model M      PASS iff tests, (LLaVA-NeXT: tokens,) gate and dev of that model are PASS for this freeze
  --stage posthoc              after the main phases (reported)

Gates of a model (every request / image of the phase; no tolerance)
  U1  layer budget: k_l = ceil(0.25 N) in every layer; an Ours follow-up reads the bytes the earlier Ours (PyramidKV-style) read for the same request
  U2  every K / V row of the Ours store is bit-identical to the same token's row in the FullLoad store of the same image
  U3  question independence of the Ours store (index tables, row counts, byte layout)
  U4  Ours synchronous == asynchronous; Ours executed twice equal
  U5  turn-1 generated tokens: identical across every arm of the session; LLaVA-1.5: also equal to the 2026-11-18 records
      (ReComp, FullLoad, IMPRESS, Ours)
  H1-H5  HyperInfer: output == IMPRESS of the session, prefetch off == IMPRESS, unread KV never used, repeat, no read started after
      the stop (the checks of scripts/250 = the MT-GQA HyperInfer run); LLaVA-1.5: HyperInfer tokens == the 2026-11-18 IMPRESS record
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mtvqa_uniform_common as MC  # noqa: E402
import ours_uniform_common as UC  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V = load_script("_mtvqa_uniform_gates250", "250_validate_mtvqa_main_v2.py")      # row readers, comparisons, HyperInfer checks, tokens stage
E = V.E                                                                           # the private copy of scripts/249 that scripts/250 holds
MC.configure(E)
V229, V1 = V.V229, V.V1
compare, tokens, committed_rows, receipt, frozen = V.compare, V.tokens, V.committed_rows, V.receipt, V.frozen
FULL, IMPRESS, HYPER, HYPER_OFF, HYPER_REPEAT, HYPER_NAN, RECOMP = V.FULL, V.IMPRESS, V.HYPER, V.HYPER_OFF, V.HYPER_REPEAT, V.HYPER_NAN, V.RECOMP
SHOW = UC.SHOW
NEW_TESTS = ("test_ours_uniform.py", "test_mtvqa_uniform.py")
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")
BYTE_FIELDS = ("ssd_read_bytes", "packed_read_bytes")
# failing before this work: measured 2026-11-29 (UTC) with the repository as it was, before any file of this work existed
BASELINE_FAILURES = {
    "4": {"setUpClass (test_glm46v_runner.NativeProcessorRunnerTests)",
          "test_actual_native_adjacent_pair_partial_rope_keeps_tail_bits (test_glm46v_validation.GlmValidationTests)",
          "test_actual_native_sdpa_hook_preserves_output_and_qk_score (test_glm46v_vision.GlmVisionTests)",
          "test_earlier_runs_frozen_files_are_unchanged (test_convbench_hyperinfer.Harness)",
          "test_freeze_checks_pass (test_convbench_hyperinfer.Harness)"},
    "5": {"test_earlier_runs_frozen_files_are_unchanged (test_convbench_hyperinfer.Harness)",
          "test_official_token_check_on_both_tokenizers (test_convbench_main.FrozenSettings)",
          "test_real_tiny_clip_matches_full_penultimate_attention (test_visdial_turn1_piggyback_core.VisionForwardCaptureTests)",
          "test_reference_checks_pass_and_source_is_unchanged (test_convbench_main.ReferenceHarness)",
          "test_single_stock_forward_capture_equals_dense_visionzip_formula (test_qwen25_vision.StockVisionCaptureTests)"},
}


# ------------------------------------------------------- earlier records
def earlier_rows(model, images):
    """Earlier records of the same images: {name: {(dialog, turn): row}}.  LLaVA-1.5: the 2026-11-18 main rows (four methods);
    LLaVA-NeXT: the 2026-11-14 PYR-beta-raw Ours rows only (legacy token ids: used for the bytes of gate U1, never for tokens)."""
    out = {}
    if model == "l15":
        names = {"ReComp": RECOMP, "FullLoad": FULL, "IMPRESS": IMPRESS, "Ours(PYR)": MC.L15_PYR_OURS}
        rows = committed_rows(E.L15_REF_RUN, "main", set(images))
        for name, arm in names.items():
            out[name] = {(d, t): r for (m, d, t), r in rows.items() if m == arm}
    else:
        from mmimpress.mtvqa25k_packed import reference as REF
        cells = {}
        for image in images:
            folder = MC.NEXT_PYR_RUN / "llava" / "main" / "main" / "images" / image
            for r in REF.committed_raw(folder)[0]:
                if r["method_id"] == MC.NEXT_PYR_OURS:
                    cells[(r["dialog_id"], r["turn_id"])] = r
        out["Ours(PYR)"] = cells
    return out


def store_evidence(sub, phase, images):
    out = {}
    for cp in sorted((sub / phase / "images").glob("*/COMMITTED.json")):
        if cp.parent.name in images:
            p = cp.parent / json.loads(cp.read_text())["attempt_id"] / "uniform_store_check.json"
            out[cp.parent.name] = json.loads(p.read_text()) if p.exists() else None
    return {i: out.get(i) for i in images}


def u1_budget(evidence, rows, keys, pyr, ours):
    images = [{"image_id": i, **((ev or {}).get("counts") or {"status": "MISSING"})} for i, ev in evidence.items()]
    bad, n = [], 0
    for d, t in keys:
        if t == 1:
            continue
        n += 1
        new, old = rows[(ours, d, t)], pyr.get((d, t))
        if old is None or new["ssd_read_bytes"] != old["ssd_read_bytes"] or new["ssd_read_bytes"] <= 0:
            bad.append({"dialog_id": d, "turn_id": t, "this_run_bytes": new["ssd_read_bytes"], "earlier_ours_bytes": None if old is None else old["ssd_read_bytes"]})
    ok = images and all(x["status"] == "PASS" for x in images) and not bad
    return {"criterion": "every image: k_l = ceil(0.25 N) in all 32 layers, rows sum to 32 ceil(0.25 N) (store metadata, read back); every Ours follow-up: "
                         "SSD bytes read == the bytes the earlier Ours (PyramidKV-style allocation) read for the same dialogue and turn",
            "images": images, "image_count": len(images), "images_pass": sum(x["status"] == "PASS" for x in images),
            "followup_requests": n, "byte_mismatches": len(bad), "first_byte_mismatches": bad[:SHOW], "status": "PASS" if ok else "FAIL"}


def u2_rows(evidence):
    images = [{"image_id": i, **((ev or {}).get("rows_vs_fullload_store") or {"status": "MISSING"})} for i, ev in evidence.items()]
    ok = images and all(x["status"] == "PASS" for x in images)
    return {"criterion": "every image: every K row and V row of the Ours store (and its separator rows) is bit-identical to the row of the same token "
                         "in the FullLoad store of the same image; both read back from disk after the image's requests",
            "images": images, "image_count": len(images), "images_pass": sum(x["status"] == "PASS" for x in images),
            "kv_rows_compared": sum(x.get("kv_rows_compared", 0) for x in images), "kv_rows_different": sum(x.get("kv_rows_different", 0) for x in images),
            "separator_rows_compared": sum(x.get("separator_rows_compared", 0) for x in images),
            "separator_rows_different": sum(x.get("separator_rows_different", 0) for x in images), "status": "PASS" if ok else "FAIL"}


def u3_question(top, model, phase, manifest, config):
    path = MC.qindep_path(top, model, phase)
    if not path.exists():
        return {"status": "FAIL", "reason": "the question-independence stage has no record"}
    doc = json.loads(path.read_text())
    images = doc["images"]
    pairs = [p for im in images for p in im["reported_payload"]["pairs"]]
    same = [p for p in pairs if p["equal_prompt_length"]]; other = [p for p in pairs if not p["equal_prompt_length"]]
    ok = (doc["config_sha256"] == config["_file_sha256"] and [im["image_id"] for im in images] == manifest["phase_images"][phase]
          and all(im["status"] == "PASS" for im in images))
    return {"criterion": "every image: the Ours stores built from the image's three questions hold the same per-layer index tables, row counts, byte table, "
                         "file set and metadata (except the record of the capturing request and the payload digest), and the layout of the committed store",
            "reported_not_judged": "the K/V payload bytes (they depend on the token length of the capturing prompt; every store type)",
            "image_count": len(images), "images_pass": sum(im["status"] == "PASS" for im in images),
            "payload_summary": {"question_pairs": len(pairs), "equal_prompt_length_pairs": len(same),
                                "equal_prompt_length_pairs_with_equal_payload": sum(p["payload_equal"] for p in same),
                                "different_prompt_length_pairs": len(other),
                                "different_prompt_length_pairs_with_equal_payload": sum(p["payload_equal"] for p in other)},
            "status": "PASS" if ok else "FAIL"}


def u5_turn1(rows, keys, methods, earlier, judged_names):
    bad, n, missing = [], 0, 0
    for d, t in keys:
        if t != 1:
            continue
        n += 1
        mine = {m: tuple(tokens(rows[(m, d, 1)])) for m in methods}
        old = {name: (tuple(tokens(earlier[name][(d, 1)])) if (d, 1) in earlier[name] else None) for name in judged_names}
        missing += sum(v is None for v in old.values())
        if len(set(mine.values()) | set(old.values())) != 1:
            bad.append({"dialog_id": d, "this_run": {m: list(v) for m, v in mine.items()}, "earlier": {k: (None if v is None else list(v)) for k, v in old.items()}})
    crit = "every dialogue: the turn-1 generated tokens of every arm of this phase are identical"
    if judged_names:
        crit += " and equal the turn-1 tokens of the 2026-11-18 records (" + ", ".join(judged_names) + ")"
    return {"criterion": crit, "dialogues": n, "arms": list(methods), "earlier_records": list(judged_names), "missing_earlier_records": missing,
            "mismatches": len(bad), "first_mismatches": bad[:SHOW], "status": "PASS" if n and not bad and not missing else "FAIL"}


def h6_recorded_impress(rows, keys, impress_old):
    bad = [{"dialog_id": d, "turn_id": t} for d, t in keys if (d, t) not in impress_old or tokens(rows[(HYPER, d, t)]) != tokens(impress_old[(d, t)])]
    return {"criterion": "LLaVA-1.5: HyperInfer's generated tokens (T1, T2, T3) equal the tokens the 2026-11-18 run recorded for IMPRESS, same dialogue and turn",
            "requests": len(keys), "mismatches": len(bad), "first_mismatches": bad[:SHOW], "status": "PASS" if keys and not bad else "FAIL"}


def v3_recomp_report(top, rows, keys):
    """LLaVA-NeXT (reported): ReComp's turn-1 tokens of this run against the v3 record (legacy token ids, so equality is not required)."""
    path = top / "reference" / "v3_turn1_tokens.json"
    if not path.exists():
        return {"status": "REPORTED", "note": "no v3 turn-1 record in this run's reference folder"}
    v3 = json.loads(path.read_text())
    n = same = 0
    for d, t in keys:
        if t != 1:
            continue
        r = rows[(RECOMP, d, 1)]
        old = v3.get(r["image_id"])
        if old is None:
            continue
        old = old.get("generated_token_ids", old) if isinstance(old, dict) else old
        n += 1; same += list(old) == list(tokens(r))
    return {"status": "REPORTED", "dialogues_with_a_v3_record": n, "turn1_tokens_equal_to_v3": same,
            "note": "the v3 record (2026-10) was produced with the legacy token ids (one token fewer after <image>); not a gate"}


def judge(top, model, phase, config):
    manifest, keys, execution = V.phase_state(top, model, phase, config)
    name = f"{model}_{phase}"
    if execution["status"] != "PASS":
        return receipt(top, name, {"status": "FAIL", "model": model, "phase": phase, "execution": execution, "failed": ["execution"]}, config)
    sub = top / E.MODEL_DIR[model]
    rows = committed_rows(sub, phase)
    methods = config["models"][model]["phases"][phase]["methods"]
    ours, sync, repeat = MC.OURS[model], MC.OURS_SYNC[model], MC.OURS_REPEAT[model]
    images = manifest["phase_images"][phase]
    earlier = earlier_rows(model, images)
    evidence = store_evidence(sub, phase, images)
    off = compare(rows, HYPER_OFF, IMPRESS, keys, fields=V.BYTE_FIELDS + V.CALL_FIELDS)
    gates = {
        "U1_layer_budget": u1_budget(evidence, rows, keys, earlier["Ours(PYR)"], ours),
        "U2_rows_equal_fullload_store": u2_rows(evidence),
        "U3_question_independent": u3_question(top, model, phase, manifest, config),
        "U4_sync_equals_async": dict(compare(rows, ours, sync, keys, fields=BYTE_FIELDS),
                                     criterion="Ours: generated tokens (T1-T3) and bytes read (all, packed) identical between the asynchronous and the synchronous arm"),
        "U4_repeat": dict(compare(rows, repeat, ours, keys, fields=V.OURS_FIELDS),
                          criterion="Ours executed a second time: generated tokens, bytes read (all, packed) and read call counts (all, preadv) equal"),
        "U5_turn1_tokens": u5_turn1(rows, keys, methods, earlier, ["ReComp", "FullLoad", "IMPRESS", "Ours(PYR)"] if model == "l15" else []),
        "H1_hyperinfer_equals_impress": dict(compare(rows, HYPER, IMPRESS, keys, selection=True),
                                             criterion="generated tokens (T1-T3) and per-layer used sets (T2-T3) equal the IMPRESS arm of the same session"),
        "H2_prefetch_off_equals_impress": dict(off, criterion="prefetch off: generated tokens, read bytes (all, probe, K, V) and read call counts equal IMPRESS"),
        "H3_unread_rows_not_used": V229.nan_guard(rows, keys),
        "H4_hyperinfer_repeat": dict(compare(rows, HYPER_REPEAT, HYPER, keys),
                                     criterion="the same request executed a second time: generated tokens equal (the prefetched amount may differ)"),
        "H5_no_read_started_after_stop": V229.stop_check(rows, keys),
    }
    if model == "l15":
        gates["H6_hyperinfer_tokens_equal_recorded_impress"] = h6_recorded_impress(rows, keys, earlier["IMPRESS"])
    extra = {}
    if model == "next":
        extra["recomp_turn1_vs_v3"] = v3_recomp_report(top, rows, keys)
    if phase == "dev":
        extra["dev_table"] = V.dev_table(top, model, rows, keys, manifest, config)
        if model == "l15":
            ref = committed_rows(E.L15_REF_RUN, "main", set(images))
            extra["continuity_with_20261118"] = V.continuity_1118(rows, keys, ref, manifest)
    failed = [k for k, g in gates.items() if g["status"] != "PASS"]
    return receipt(top, name, {"status": "PASS" if not failed else "FAIL", "model": model, "phase": phase, "execution": execution,
                               "requests": len(rows), "gates": gates, "failed": failed, **extra}, config)


# ------------------------------------------------------------------- tests
def run_suite(python):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "PYTHONDONTWRITEBYTECODE": "1"}
    version = subprocess.run([python, "-c", "import sys, transformers, torch; print(sys.version.split()[0], transformers.__version__, torch.__version__)"],
                             capture_output=True, text=True, cwd=ROOT).stdout.split()
    p = subprocess.run([python, "-m", "unittest", "discover", "-s", "tests"], capture_output=True, text=True, cwd=ROOT, env=env)
    text = p.stdout + p.stderr
    failed = sorted(set(m.group(2) for m in re.finditer(r"^(ERROR|FAIL): (.+)$", text, re.M)))
    ran = re.search(r"^Ran (\d+) tests", text, re.M)
    baseline = BASELINE_FAILURES.get(version[1].split(".")[0], set()) if len(version) > 1 else set()
    new = [f for f in failed if f not in baseline]
    return {"python": python, "python_version": version[0] if version else None, "transformers": version[1] if len(version) > 1 else None,
            "torch": version[2] if len(version) > 2 else None, "ran": int(ran.group(1)) if ran else None, "failed": failed,
            "baseline_failures_for_this_environment": sorted(baseline), "new_failures": new,
            "status": "PASS" if ran and not new else "FAIL", "tail": text[-1500:]}


def stage_tests(top, config):
    suites = [run_suite(sys.executable), run_suite(PY_CROSS)]
    new = []
    for name in NEW_TESTS:
        p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", name], capture_output=True, text=True, cwd=ROOT)
        ran = re.search(r"^Ran (\d+) tests", p.stdout + p.stderr, re.M)
        new.append({"file": f"tests/{name}", "ran": int(ran.group(1)) if ran else None, "ok": p.returncode == 0 and bool(ran)})
    ok = all(r["status"] == "PASS" for r in suites) and all(n["ok"] for n in new)
    return receipt(top, "tests", {
        "gate": "tests", "status": "PASS" if ok else "FAIL", "suites": suites, "new_unit_tests": new,
        "failed": [] if ok else [f for r in suites for f in r["new_failures"]] + [n["file"] for n in new if not n["ok"]],
        "criterion": "no failing test other than the failures that existed before this work (per environment, measured 2026-11-29 before any file "
                     "of this work existed); tests/test_ours_uniform.py and tests/test_mtvqa_uniform.py pass"}, config)


def stage_admit(top, model, config):
    steps = {}
    need = ["tests"] + (["tokens"] if model == "next" else []) + [f"{model}_gate", f"{model}_dev"]
    for name in need:
        path = top / "gates" / f"{name}.json"
        doc = json.loads(path.read_text()) if path.exists() else {"status": "MISSING"}
        ok = doc.get("status") == "PASS" and doc.get("config_sha256") == config["_file_sha256"]
        steps[name] = {"status": doc.get("status"), "bound_to_this_freeze": doc.get("config_sha256") == config["_file_sha256"], "ok": ok, "failed": doc.get("failed")}
    status = "PASS" if all(s["ok"] for s in steps.values()) else "FAIL"
    return receipt(top, f"{model}_admission", {
        "status": status, "model": model, "steps": steps, "failed": [k for k, s in steps.items() if not s["ok"]],
        "rule": "the model's main phase starts only if the tests, its gate and dev judgments and, for LLaVA-NeXT, the tokens gate are PASS; "
                "TTFT and quality are not gates"}, config)


def stage_posthoc(top, config):
    """After the main phases; reported, not a gate: the layer budget of every committed main image, and files outside the run."""
    extra = {}
    for model in E.MODELS:
        sub = top / E.MODEL_DIR[model]
        if not (sub / "main_execution_complete.json").exists():
            continue
        n = ok = 0
        for cp in (sub / "main" / "images").glob("*/COMMITTED.json"):
            p = cp.parent / json.loads(cp.read_text())["attempt_id"] / "uniform_store_check.json"
            n += 1
            ok += p.exists() and json.loads(p.read_text()).get("counts", {}).get("status") == "PASS"
        extra[model] = {"main_images": n, "images_with_uniform_counts": int(ok)}
    doc = V1.stage_posthoc(top, config)
    out = json.loads((top / "gates" / "posthoc.json").read_text())
    out["uniform_counts_main"] = extra
    E.atomic_json(top / "gates" / "posthoc.json", out)
    return doc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=("tests", "tokens", "gate", "dev", "admit", "posthoc"), required=True)
    p.add_argument("--model", choices=E.MODELS)
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs" and top.name.startswith(MC.RUN_PREFIX)
    config = frozen(top)
    now = E.source_hashes()
    changed = sorted(k for k, v in config["source_sha256"].items() if now.get(k) != v)
    if changed and "_dev_" not in top.name:
        raise RuntimeError("FROZEN_SOURCE_CONFIG_MISMATCH: " + repr(changed[:10]))
    if args.stage == "tests":
        doc = stage_tests(top, config)
    elif args.stage == "tokens":
        doc = V.stage_tokens(top, config)
    elif args.stage in ("gate", "dev"):
        doc = judge(top, args.model, args.stage, config)
    elif args.stage == "admit":
        doc = stage_admit(top, args.model, config)
    else:
        doc = stage_posthoc(top, config)
    sys.exit(0 if doc["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
