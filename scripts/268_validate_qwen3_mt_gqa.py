#!/usr/bin/env python3
"""Gates of the Qwen3-VL-8B x MT-GQA run (docs/qwen3_mtgqa_contract.md, section 6).

  --stage tests    existing test suites, both environments: no failure that did not exist before
  --stage logic    tests/test_qwen3_port.py with the public HyperInfer checkout (selection logic)
  --stage gate     the per-request gates on the 4 gate images
  --stage dev      the same gates on the 40 DEV images
  --stage admit    PASS iff tests, logic, gate and dev are PASS for this freeze

Every stage writes runs/<run>/gates/<stage>.json once; a recorded result is not judged again.
A failing gate is recorded with its mismatches and the main phase is not started.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = load_script("_qwen3_eval", "267_eval_qwen3_mt_gqa.py")
RECOMP, FULL, HYPER, OURS = E.RECOMP, E.FULL, E.HYPER, E.OURS
IMPRESS, HYPER_OFF, HYPER_NAN, HYPER_REPEAT = E.IMPRESS, E.HYPER_OFF, E.HYPER_NAN, E.HYPER_REPEAT
HYPER_KEEP100, FULL_OFFICIAL, OURS_SYNC, OURS_REPEAT = E.HYPER_KEEP100, E.FULL_OFFICIAL, E.OURS_SYNC, E.OURS_REPEAT
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")
NEW_TEST = "tests.test_qwen3_port"
PUBLIC_REPO = os.environ.get("IMPRESS_OFFICIAL_REPO", "/home/dblab/hj/_external_ref/HyperInfer")
SHOW = 20
BASELINE = ROOT / "docs/qwen3_mtgqa_baseline_failures.json"      # failures of the existing suites that pre-date this work


def receipt(run, name, doc, config):
    path = run / "gates" / f"{name}.json"
    doc = dict(doc, config_sha256=config["_file_sha256"], written_at_utc=E.utc())
    E.atomic_json(path, doc)
    print(json.dumps({k: doc[k] for k in ("status", "failed") if k in doc}, ensure_ascii=False))
    return doc


def frozen(run):
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = E.sha(run / "config.json")
    return config


# ------------------------------------------------------------------- suites
def run_suite(python):
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
           "PYTHONDONTWRITEBYTECODE": "1"}
    v = subprocess.run([python, "-c", "import sys, transformers, torch; print(sys.version.split()[0], transformers.__version__, torch.__version__)"],
                       capture_output=True, text=True, cwd=ROOT, env=env).stdout.split()
    p = subprocess.run([python, "-m", "unittest", "discover", "-s", "tests"], capture_output=True, text=True, cwd=ROOT, env=env)
    text = p.stdout + p.stderr
    failed = sorted(set(m.group(2) for m in re.finditer(r"^(ERROR|FAIL): (.+)$", text, re.M)))
    ran = re.search(r"^Ran (\d+) tests", text, re.M)
    major = v[1].split(".")[0] if len(v) > 1 else ""
    known = json.loads(BASELINE.read_text())["failures"].get(major, [])
    new = [f for f in failed if f not in known]
    return {"python": python, "python_version": v[0] if v else None, "transformers": v[1] if len(v) > 1 else None,
            "torch": v[2] if len(v) > 2 else None, "ran": int(ran.group(1)) if ran else None, "failed": failed,
            "failures_that_existed_before_this_work": known, "new_failures": new,
            "status": "PASS" if ran and not new else "FAIL", "tail": text[-1200:]}


def stage_tests(run, config):
    suites = [run_suite(sys.executable), run_suite(PY_CROSS)]
    ok = all(s["status"] == "PASS" for s in suites)
    return receipt(run, "tests", {
        "gate": "existing_tests_no_new_failure", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [f for s in suites for f in s["new_failures"]],
        "criterion": "no failing test other than the ones listed in docs/qwen3_mtgqa_baseline_failures.json (recorded with the "
                     "suites run on the tree before any Qwen3 test existed); tests/test_qwen3_port.py is part of the suite of the "
                     "run environment (transformers 4.57.6)"}, config)


def stage_logic(run, config):
    from mmimpress import impress_official as io_
    env = {**os.environ, "IMPRESS_OFFICIAL_REPO": PUBLIC_REPO, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2", "CUDA_VISIBLE_DEVICES": ""}
    p = subprocess.run([sys.executable, "-m", "unittest", "-v", NEW_TEST], capture_output=True, text=True, cwd=ROOT, env=env)
    text = p.stdout + p.stderr
    ran = re.search(r"^Ran (\d+) tests", text, re.M)
    results = dict(re.findall(r"^(test_\w+) \(\S+\)\s*(?:\n.*?)?\.\.\. (\w+)", text, re.M))
    skipped = re.findall(r"\.\.\. skipped", text)
    head = subprocess.check_output(["git", "-C", PUBLIC_REPO, "rev-parse", "HEAD"], text=True).strip()
    q = subprocess.run([sys.executable, "-m", "unittest", "tests.test_impress_official.PublicEquivalenceTests", "tests.test_hyperinfer_v2"],
                       capture_output=True, text=True, cwd=ROOT, env=env)
    qran = re.search(r"^Ran (\d+) tests", q.stdout + q.stderr, re.M)
    ok = (p.returncode == 0 and bool(ran) and not skipped and head == io_.OFFICIAL_COMMIT
          and results.get("test_probe_path_selects_like_the_models_own_attention") == "ok" and q.returncode == 0)
    return receipt(run, "logic", {
        "gate": "selection_logic_equals_public_code", "status": "PASS" if ok else "FAIL", "failed": [] if ok else [NEW_TEST],
        "ran": int(ran.group(1)) if ran else None, "tests": results, "skipped": len(skipped), "public_checkout_head": head,
        "shared_function_tests": {"suites": "tests.test_impress_official.PublicEquivalenceTests + tests.test_hyperinfer_v2",
                                  "ran": int(qran.group(1)) if qran else None, "ok": q.returncode == 0},
        "what_is_compared": "the Qwen3 selector (query heads 0,1,2; KV head 0's key from the sidecar; q/k RMSNorm; MRoPE) against the "
                            "attention of the model's own arithmetic over the full KV (repeat_kv), and that matrix against the public "
                            "_sele_important_tokens; select_tokens / Jaccard / vote / order / prefetch job are the LLaVA port's functions, "
                            "compared with the public functions by tests/test_impress_official.py and tests/test_hyperinfer_v2.py",
        "tail": text[-2500:]}, config)


# -------------------------------------------------------------------- phase
def phase_rows(run, phase):
    rows, commits = {}, {}
    for cp in sorted((run / phase / "images").glob("*/COMMITTED.json")):
        commits[cp.parent.name] = json.loads(cp.read_text())
        for r in E.read_jsonl(cp.parent / "raw.jsonl.gz"):
            rows[(r["method"], r["dialog_id"], r["turn"])] = r
    return rows, commits


def compare(rows, keys, a, b, fields=(), digest=False, kv_bytes=False):
    """Requests of arm a against the same requests of arm b: generated tokens (+ fields)."""
    bad, n = [], 0
    for d, t in keys:
        ra, rb = rows[(a, d, t)], rows[(b, d, t)]
        n += 1
        diff = []
        if ra["generated_token_ids"] != rb["generated_token_ids"]:
            diff.append("tokens")
        if ra["history"] != rb["history"]:
            diff.append("history")
        for f in fields:
            if ra.get(f) != rb.get(f):
                diff.append(f)
        if digest and ra.get("selection_digest") != rb.get("selection_digest"):
            diff.append("selection")
        if kv_bytes:
            ka = sum(v["bytes"] for k, v in ra.get("io_per_kind", {}).items() if k in ("k", "v"))
            kb = sum(v["bytes"] for k, v in rb.get("io_per_kind", {}).items() if k in ("k", "v"))
            if ka != kb:
                diff.append("kv_bytes")
        if diff:
            bad.append({"dialog_id": d, "turn": t, "differs": diff})
    return {"a": a, "b": b, "requests": n, "mismatch_count": len(bad), "mismatches": bad[:SHOW],
            "status": "PASS" if n and not bad else "FAIL"}


def judge(run, phase, config):
    manifest = json.loads((run / "manifest.json").read_text())
    done = run / f"{phase}_complete.json"
    if not done.exists():
        raise SystemExit(f"{phase} is not complete")
    rows, commits = phase_rows(run, phase)
    methods = config["phases"][phase]["methods"]
    dialogs = manifest["phase_dialogue_ids"][phase]
    if len(rows) != manifest["expected_requests"][phase] or sorted(commits) != sorted(manifest["phase_images"][phase]):
        raise SystemExit("row set differs from the manifest")
    follow = [(d, t) for d in dialogs for t in (2, 3)]
    every = [(d, t) for d in dialogs for t in (1, 2, 3)]
    gates = {}

    # ---- consistency
    stores = [(img, kind, info) for img, c in commits.items() for kind, info in c["stores"].items()]
    bad = [[img, kind] for img, kind, info in stores if not info["readback_bit_equal_to_forward"]]
    gates["consistency_store_readback_equals_forward_kv"] = {
        "stores": len(stores), "mismatch_count": len(bad), "mismatches": bad[:SHOW], "status": "PASS" if stores and not bad else "FAIL",
        "criterion": "every store (FullLoad / IMPRESS-layout / Ours) read back from disk and assembled == the prefix K/V of the forward "
                     "of the same prompt that produced it, bit for bit"}
    same = sum(rows[(FULL, d, t)]["generated_token_ids"] == rows[(RECOMP, d, t)]["generated_token_ids"] for d, t in follow)
    same_hist = [(d, t) for d, t in follow if rows[(FULL, d, t)]["history"] == rows[(RECOMP, d, t)]["history"]]
    same2 = sum(rows[(FULL, d, t)]["generated_token_ids"] == rows[(RECOMP, d, t)]["generated_token_ids"] for d, t in same_hist)
    gates["consistency_fullload_vs_recomp_tokens"] = {
        "status": "REPORTED", "followup_requests": len(follow), "identical": int(same), "rate": same / len(follow),
        "followup_requests_with_identical_history": len(same_hist), "identical_given_identical_history": int(same2),
        "rate_given_identical_history": same2 / max(1, len(same_hist)),
        "note": "not a pass/fail criterion: the stored prefix K/V come from another forward (shorter suffix), and BF16 results of "
                "one prompt differ in the last bits between forwards of different length"}

    # ---- Ours
    packed = [(img, c["stores"]["packed"]) for img, c in commits.items()]
    bad = [img for img, s in packed if s["k_keep"] != s["k_expected"] or not s["k_per_layer_uniform"]]
    gates["ours_k_is_ceil_quarter_in_every_layer"] = {"images": len(packed), "mismatches": bad[:SHOW], "status": "PASS" if not bad else "FAIL"}
    bad = [img for img, c in commits.items() if c["ours_rows_equal_fullload_store"] is not True]
    gates["ours_rows_equal_fullload_store_rows"] = {"images": len(commits), "mismatches": bad[:SHOW], "status": "PASS" if not bad else "FAIL"}
    checks = [(img, c["ours_question_independent"]) for img, c in commits.items() if c["ours_question_independent"]]
    bad = [img for img, q in checks if not q["same_selection"]]
    gates["ours_selection_independent_of_question"] = {
        "images_checked": len(checks), "with_a_different_question": sum(bool(q["question_differs"]) for _, q in checks),
        "same_importance_bits": sum(bool(q["same_importance_bits"]) for _, q in checks), "mismatches": bad[:SHOW],
        "status": "PASS" if checks and not bad else "FAIL",
        "criterion": "the selection computed from the turn-1 forward of the image's second dialogue == the stored selection"}
    gates["ours_sync_equals_async"] = compare(rows, every, OURS_SYNC, OURS, fields=("ssd_read_bytes", "read_calls", "k_keep", "cache_rows"))
    gates["ours_repeat"] = compare(rows, every, OURS_REPEAT, OURS, fields=("ssd_read_bytes", "read_calls"))

    # ---- HyperInfer
    gates["hyperinfer_keep100_equals_fullload_loader_same_store"] = compare(rows, every, HYPER_KEEP100, FULL_OFFICIAL, kv_bytes=True)
    gates["hyperinfer_prefetch_off_equals_impress"] = compare(rows, every, HYPER_OFF, IMPRESS, digest=True,
                                                              fields=("ssd_read_bytes", "read_calls", "layer_sim", "layer_k_chunks"))
    gates["hyperinfer_output_equals_impress"] = compare(rows, every, HYPER, IMPRESS, digest=True, fields=("layer_sim",))
    gates["hyperinfer_repeat"] = compare(rows, every, HYPER_REPEAT, HYPER, digest=True)
    nan = compare(rows, every, HYPER_NAN, HYPER, digest=True)
    guards = [rows[(HYPER_NAN, d, t)]["unread_guard"] for d, t in follow]
    used = sum(g["unread_rows_used"] for g in guards)
    nonfinite = sum(bool(g["non_finite_layers"]) for g in guards)
    left = sum(g["unread_rows_left_nan"] > 0 for g in guards)
    gates["hyperinfer_unread_rows_not_used"] = dict(
        nan, requests_checked=len(guards), unread_rows_used=int(used), requests_with_non_finite_attention=int(nonfinite),
        requests_where_unread_rows_held_nan=int(left),
        status="PASS" if nan["status"] == "PASS" and guards and used == 0 and nonfinite == 0 and left > 0 else "FAIL",
        criterion="every visual row is NaN until it is read; no unmasked NaN row reached an attention call, every attention output "
                  "is finite, tokens == the normal HyperInfer request; rows that were never read did hold NaN in at least one request")
    late, jobs, after = 0, 0, 0
    for m in (HYPER, HYPER_REPEAT, HYPER_NAN, HYPER_KEEP100):
        for d, t in follow:
            h = rows[(m, d, t)]["hyperinfer"]
            late += h["late_starts"]
            jobs += h["jobs"]
            after += h["reads_done_after_stop"]
    gates["hyperinfer_no_read_starts_after_the_stop"] = {
        "jobs": int(jobs), "reads_started_after_stop": int(late), "reads_in_flight_at_stop_that_finished_after": int(after),
        "status": "PASS" if jobs and late == 0 and after <= jobs else "FAIL",
        "criterion": "no chunk read has a start decision later than the stop of its layer; at most the one read in flight ends after it"}

    # ---- turn 1
    def t1_same(arms):
        bad = [d for d in dialogs if len({tuple(rows[(m, d, 1)]["generated_token_ids"]) for m in arms}) != 1]
        return {"dialogues": len(dialogs), "arms": list(arms), "mismatch_count": len(bad), "mismatches": bad[:SHOW],
                "status": "PASS" if not bad else "FAIL"}
    gates["turn1_tokens_identical_four_methods"] = t1_same(E.MAIN_METHODS)
    gates["turn1_tokens_identical_all_arms"] = t1_same(methods)

    failed = [k for k, g in gates.items() if g["status"] == "FAIL"]
    return receipt(run, phase, {"status": "PASS" if not failed else "FAIL", "phase": phase, "requests": len(rows), "images": len(commits),
                                "gates": gates, "failed": failed}, config)


def stage_admit(run, config):
    steps = {}
    for name in ("tests", "logic", "gate", "dev"):
        path = run / "gates" / f"{name}.json"
        if not path.exists():
            steps[name] = "MISSING"
            continue
        doc = json.loads(path.read_text())
        steps[name] = doc["status"] if doc["config_sha256"] == config["_file_sha256"] else "OTHER_FREEZE"
    failed = [k for k, v in steps.items() if v != "PASS"]
    return receipt(run, "admission", {"status": "PASS" if not failed else "FAIL", "steps": steps, "failed": failed,
                                      "rule": "the main phase starts only if tests, logic, gate (4 images) and dev (40 images) are PASS"}, config)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--stage", required=True, choices=("tests", "logic", "gate", "dev", "admit"))
    a = ap.parse_args()
    run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
    config = frozen(run)
    name = "admission" if a.stage == "admit" else a.stage
    path = run / "gates" / f"{name}.json"
    if path.exists():
        doc = json.loads(path.read_text())
        print(json.dumps({"status": doc["status"], "recorded": True}))
    elif a.stage == "tests":
        doc = stage_tests(run, config)
    elif a.stage == "logic":
        doc = stage_logic(run, config)
    elif a.stage == "admit":
        doc = stage_admit(run, config)
    else:
        doc = judge(run, a.stage, config)
    sys.exit(0 if doc["status"] == "PASS" else 3)


if __name__ == "__main__":
    main()
