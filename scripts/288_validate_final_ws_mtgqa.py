#!/usr/bin/env python3
"""Gates and recorded comparisons of an MT-GQA run in the final configuration (scripts/287; contracts
docs/final_ws_mtgqa_l15_contract.md, docs/final_ws_mtgqa_next_contract.md, section 4).

  tests --run runs/final_ws_mtgqa_<model>_<UTC>                  existing suites, both environments (gate 5)
  gate  --run ... --phase gate|dev                               gates 0-4 of the 4-image phase / the DEV-40 pilot
  admit --run ...                                                the main phase is started only if this is PASS
  main  --run ...                                                after the main phase: counts against the earlier records
                                                                 (recorded, never a stop)

Exit status 0 = PASS (or RECORDED), 3 = FAIL.  A recorded result is not judged again.  Nothing here loads a model.
"""
from __future__ import annotations

import argparse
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

import numpy as np  # noqa: E402

import final_ws_common as FC  # noqa: E402

RUN_PREFIX = {"l15": "final_ws_mtgqa_l15_", "next": "final_ws_mtgqa_next_"}
BASELINE = ROOT / "docs/final_ws_baseline_failures.json"
WS, MAIN, SHOW = FC.WORKER_STREAM, FC.MAIN_THREAD, FC.SHOW
FAMILIES = ("fullload", "hyperinfer", "ours")
# The existing test that compares the read-call counts of two asynchronous HyperInfer requests depends on when the stop
# of the prefetch lands (docs/gpu_copy_contract.md, section 5, gate e): its failure is recorded, not counted, when the
# failing assertion is that comparison with equal read bytes.
TIMING_TEST = re.compile(r"^test_selection_and_output_are_the_same \(test_qwen3_v2\.NoGroupingTests\) "
                         r"\(kind='hyperinfer', thr=[^,]+, kv_prefetch='async'\)$")
TIMING_ASSERT = 'self.assertEqual((sa["bytes"], sa["preads"]), (sb["bytes"], sb["preads"]))'


def model_of(run):
    name = Path(run).name
    for m, prefix in RUN_PREFIX.items():
        if name.startswith(prefix):
            return m
    raise SystemExit(f"not a final_ws_mtgqa run: {name}")


def frozen(run):
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = FC.sha(run / "config.json")
    return config


def write(path, doc):
    FC.write_json(path, doc)
    print(json.dumps({k: doc[k] for k in ("status", "failed") if k in doc}, ensure_ascii=False))
    return doc


# -------------------------------------------------------------------- tests
def timing_dependent(name, text):
    if not TIMING_TEST.match(name):
        return False
    blocks = [b for b in text.split("=" * 70) if b.lstrip().startswith(f"FAIL: {name}\n")]
    return bool(blocks) and all(TIMING_ASSERT in b and "First differing element 1:" in b for b in blocks)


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
    timing = [x for x in failed if x not in known and timing_dependent(x, text)]
    new = [x for x in failed if x not in known and x not in timing]
    return {"python": python, "python_version": v[0] if v else None, "transformers": v[1] if len(v) > 1 else None,
            "torch": v[2] if len(v) > 2 else None, "ran": int(ran.group(1)) if ran else None, "failed": failed,
            "failures_that_existed_before_this_work": known, "timing_dependent_existing_test_failed": timing, "new_failures": new,
            "status": "PASS" if ran and not new else "FAIL", "tail": text[-1200:]}


def stage_tests(run, config):
    suites = [run_suite(FC.PY_RUN), run_suite(FC.PY_CROSS)]
    ok = all(s["status"] == "PASS" for s in suites)
    return write(run / "gates" / "tests.json", {
        "gate": "5: existing_tests_no_new_failure", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [x for s in suites for x in s["new_failures"]], "written_at_utc": FC.utc(),
        "config_sha256": config["_file_sha256"], "baseline": str(BASELINE.relative_to(ROOT)), "baseline_sha256": FC.sha(BASELINE),
        "criterion": "python -m unittest discover -s tests in both environments (transformers 4.57.6 and 5.13.1): no failing test other than "
                     "the ones listed in docs/final_ws_baseline_failures.json (the failures recorded on 2026-12-11 before any file of this work "
                     "existed).  The existing timing-dependent test (test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same, "
                     "kv_prefetch='async') is recorded, not counted, if the failing assertion is the read-call comparison with equal read bytes "
                     "(the rule of docs/gpu_copy_contract.md, section 5, gate e)"})


# -------------------------------------------------------------------- gates
def earlier_cells(cfg, images):
    """method -> {(dialog, turn): record} of the earlier main runs, for the given images."""
    out = {}
    for method, e in cfg["earlier_records"].items():
        recs, commits = FC.committed(ROOT / e["run"] / e["directory"], "main", set(images), {e["arm"]})
        assert sorted(commits) == sorted(images), (method, len(commits), len(images))
        out[method] = FC.of_method(recs, e["arm"])
    return out


def state(run, phase):
    model = model_of(run)
    config = frozen(run)
    cfg = config["models"][model]
    manifest = json.loads((run / "manifest.json").read_text())
    sub = run / cfg["directory"]
    done = FC.read_json(sub / f"{phase}_execution_complete.json")
    if not done or done.get("status") != "PASS":
        raise SystemExit(f"{phase} is not complete")
    recs, commits = FC.committed(sub, phase)
    if len(recs) != manifest["expected_requests"][phase] or sorted(commits) != sorted(manifest["phase_images"][phase]):
        raise SystemExit("row set differs from the manifest")
    return model, config, cfg, manifest, sub, recs, commits


def gate_checks(specs, roles, arm, old, dialogs, earlier_records):
    """Gates 0-4 of one phase.  ``arm``: arm -> {(dialogue, turn): record}; ``old``: method -> {(dialogue, turn): earlier record};
    ``dialogs``: the dialogue (conversation) ids of the phase.  -> (gates, recorded information).  Used by the MT-GQA, ConvBench
    and MT-VQA checks of the final-configuration runs."""
    follow = [(d, t) for d in dialogs for t in (2, 3)]
    gates = {}

    # ---- 0: every arm ran with its configuration
    bad, uploads, converted = [], {}, {}
    for a, s in specs.items():
        total = conv = 0
        for k in follow:
            r = arm[a][k]
            why = []
            if s["family"] == "recompute":
                if r["stored"] or r["bytes"] != 0 or r["gpu_copy"] is not None:
                    why.append("recompute_request_read_the_store")
            else:
                g, rec = r["gpu"] or {}, r["arm"] or {}
                moves = s["gpu_copy"] == WS
                if r["gpu_copy"] != s["gpu_copy"] or g.get("mode") != (WS if moves else MAIN):
                    why.append("copy_rule")
                if rec.get("convert_on_gpu") != s["convert_on_gpu"] or bool(rec.get("gpu_converted_writes")) != s["convert_on_gpu"] or rec.get("debug_nan") != s["nan"]:
                    why.append("conversion_or_debug_flag")
                conv += int(rec.get("gpu_converted_writes") or 0)
                if moves:
                    total += int(g.get("uploads", 0))
                    if g.get("retired") != g.get("uploads") or bool(g.get("debug_nan")) != bool(s["nan"]):
                        why.append("uploads_released_or_debug_flag")
                    if s["family"] == "hyperinfer":
                        if g.get("uploads") != r["hyper"]["prefetched_reads"] or g.get("upload_bytes") != r["hyper"]["prefetched_bytes"]:
                            why.append("uploads_are_the_prefetched_chunks")
                    elif g.get("uploads") != r["calls"] or g.get("upload_bytes") != r["bytes"] or r["bytes"] <= 0:
                        why.append("uploads_cover_every_read")
                elif g.get("uploads"):
                    why.append("upload_in_a_main_thread_request")
            if why:
                bad.append({"arm": a, "dialog_id": k[0], "turn": k[1], "differs": why})
        if s["family"] != "recompute":
            converted[a] = conv
            if s["gpu_copy"] == WS:
                uploads[a] = total
                if total <= 0:
                    bad.append({"arm": a, "differs": ["no_upload_in_the_phase"]})
    gates["0_every_arm_ran_with_its_configuration"] = {
        "requests": len(follow) * len(specs), "uploads_per_arm": uploads, "gpu_converted_writes_per_arm": converted,
        "mismatch_count": len(bad), "mismatches": bad[:SHOW], "status": "PASS" if not bad else "FAIL",
        "criterion": "worker_stream arms: mode worker_stream, every uploaded tensor released; FullLoad / Ours: uploads == read calls and upload "
                     "bytes == read bytes; HyperInfer: uploads == prefetched chunk reads and upload bytes == prefetched bytes, and the request "
                     "thread's own writes converted on the GPU; main_thread arms: no upload; GPU-conversion arms: the cache writes of the request "
                     "thread converted on the GPU; ReComp: nothing read from the store"}

    # ---- 1: generated tokens == the earlier main-run record of the same image, dialogue, turn and method
    per, n_bad = {}, 0
    for a, s in specs.items():
        c = FC.compare(arm[a], old[s["method"]], ("tokens",))
        per[a] = dict(c, method=s["method"], role=s["role"])
        n_bad += c["mismatch_count"] + c["missing_in_b"]
    gates["1_tokens_equal_the_earlier_main_run"] = {
        "arms": per, "requests": sum(p["requests"] for p in per.values()), "mismatch_count": n_bad,
        "status": "PASS" if all(p["status"] == "PASS" for p in per.values()) else "FAIL",
        "earlier_records": {m: f"{e['run']} ({e['arm']})" for m, e in earlier_records.items()},
        "criterion": "every request of the phase (all arms, T1-T3): generated token ids == the earlier main-run record of the same image, "
                     "dialogue, turn and method"}

    # ---- 2: read bytes == the earlier record
    per, n_bad = {}, 0
    for a, s in specs.items():
        if s["family"] == "recompute":
            continue
        fields = ("needed_kv_bytes", "probe_io") if s["family"] == "hyperinfer" else ("bytes",)
        c = FC.compare(arm[a], old[s["method"]], (), followup_fields=fields)
        calls = FC.compare(arm[a], old[s["method"]], (), followup_fields=("calls",))
        per[a] = dict(c, method=s["method"], role=s["role"], read_calls_differ_recorded=calls["mismatch_count"])
        n_bad += c["mismatch_count"] + c["missing_in_b"]
    gates["2_read_bytes_equal_the_earlier_main_run"] = {
        "arms": per, "mismatch_count": n_bad, "status": "PASS" if all(p["status"] == "PASS" for p in per.values()) else "FAIL",
        "criterion": "every follow-up request.  FullLoad and Ours arms: SSD bytes read == the earlier record.  HyperInfer arms: the K/V bytes "
                     "the selection needed (K/V read bytes - prefetched bytes that were not used) and the probe read (bytes, calls) == the earlier "
                     "record; HyperInfer's total bytes depend on when each layer's computation ended and are not compared"}

    # ---- 3: nothing is used before its copy completed
    for fam in FAMILIES:
        a, final = roles[fam]["nan"], roles[fam]["final"]
        cmp_nan = FC.compare(arm[a], arm[final], ("tokens", "digest") if fam == "hyperinfer" else ("tokens",))
        bad = []
        for k in follow:
            r = arm[a][k]
            g = r["gpu"] or {}
            why = []
            if not g.get("debug_nan"):
                why.append("uploads_were_not_nan_filled")
            if fam == "hyperinfer":
                if r["guard"] is None or not r["guard"]["clean"]:
                    why.append("guard")
            elif g.get("non_finite_cache_rows_after_request") != []:
                why.append("non_finite_cache_rows_after_request")
            if why:
                bad.append({"dialog_id": k[0], "turn": k[1], "differs": why})
        gates[f"3_{fam}_nan_before_copy"] = dict(
            cmp_nan, a=a, b=final, check_failures=len(bad), check_failure_examples=bad[:SHOW],
            status="PASS" if cmp_nan["status"] == "PASS" and not bad else "FAIL",
            criterion="every uploaded GPU tensor holds NaN (fill completed) before its copy is queued and the host buffer holds NaN before the "
                      "request: generated tokens" + (" and per-layer selection" if fam == "hyperinfer" else "") + " == the final arm in every "
                      "request; " + ("the unread-row guard is clean (no unread row used, every attention output finite)" if fam == "hyperinfer"
                                     else "no non-finite value in the visual rows of the cache after the request"))

    # ---- 4: two executions
    for fam in FAMILIES:
        a, final = roles[fam]["repeat"], roles[fam]["final"]
        if fam == "hyperinfer":
            c = FC.compare(arm[a], arm[final], ("tokens", "digest"), followup_fields=("needed_kv_bytes", "probe_io"))
            crit = "generated tokens, per-layer selection, needed K/V bytes and probe read equal in every request"
        else:
            c = FC.compare(arm[a], arm[final], ("tokens",), followup_fields=("bytes", "calls", "kinds"))
            crit = "generated tokens, read bytes and read calls (total and per kind) equal in every request"
        gates[f"4_{fam}_second_execution"] = dict(c, a=a, b=final, criterion=crit)

    # ---- recorded, not a gate
    t1_bad = [d for d in dialogs if len({tuple(arm[a][(d, 1)]["tokens"]) for a in specs}) != 1]
    info = {"turn1_tokens_identical_all_arms": {"dialogues": len(dialogs), "mismatch_count": len(t1_bad), "mismatches": t1_bad[:SHOW]},
            "preparation_before_the_timer_ms": {a: {"mean_ms": float(np.mean([arm[a][k]["prepare_ms"] or 0.0 for k in follow])),
                                                    "max_ms": float(max(arm[a][k]["prepare_ms"] or 0.0 for k in follow))}
                                                for a, s in specs.items() if s["family"] != "recompute"}}
    return gates, info


def judge(run, phase):
    model, config, cfg, manifest, sub, recs, commits = state(run, phase)
    specs, roles = cfg["gpu_copy_arms"], cfg["roles"]
    old = earlier_cells(cfg, manifest["phase_images"][phase])
    arm = {a: FC.of_method(recs, a) for a in specs}
    dialogs = manifest["phase_dialogue_ids"][phase]
    gates, info = gate_checks(specs, roles, arm, old, dialogs, cfg["earlier_records"])
    failed = [k for k, g in gates.items() if g["status"] == "FAIL"]
    return write(run / "gates" / f"{phase}.json", {
        "status": "PASS" if not failed else "FAIL", "phase": phase, "model": model, "label": cfg["label"], "requests": len(recs),
        "images": len(commits), "dialogues": len(dialogs), "gates": gates, "failed": failed, "recorded": info,
        "config_sha256": config["_file_sha256"], "contract_sha256": config["contract_sha256"], "written_at_utc": FC.utc()})


def stage_admit(run):
    config = frozen(run)
    parts = {name: FC.read_json(run / "gates" / f"{name}.json") for name in ("tests", "gate", "dev")}
    status = {name: (doc or {}).get("status", "MISSING") for name, doc in parts.items()}
    same = all(doc is not None and doc.get("config_sha256") == config["_file_sha256"] for doc in parts.values())
    ok = same and all(v == "PASS" for v in status.values())
    return write(run / "gates" / "admission.json", {
        "status": "PASS" if ok else "FAIL", "gates": status, "failed": [k for k, v in status.items() if v != "PASS"],
        "same_freeze": bool(same), "config_sha256": config["_file_sha256"], "written_at_utc": FC.utc(),
        "rule": "the main phase is started only if the existing tests, the 4-image gate and the DEV-40 pilot gate are all PASS for this freeze; "
                "a FAIL is reported and the main phase of this combination is not started"})


def stage_main(run):
    """After the main phase: counts against the earlier records.  Recorded; the main phase is never stopped by them."""
    model, config, cfg, manifest, sub, recs, commits = state(run, "main")
    old = earlier_cells(cfg, manifest["phase_images"]["main"])
    final = cfg["final"]
    out = {}
    for method, a in final.items():
        cells = FC.of_method(recs, a)
        tok = FC.token_mismatches(cells, old[method])
        fields = ("needed_kv_bytes", "probe_io") if method == "HyperInfer" else ("bytes",)
        byt = FC.compare(cells, old[method], (), followup_fields=fields)
        out[method] = {"arm": a, "requests": len(cells), "token_mismatches": tok, "read_bytes": {k: byt[k] for k in ("fields", "requests", "mismatch_count", "mismatches")}}
    dialogs = manifest["phase_dialogue_ids"]["main"]
    t1_bad = [d for d in dialogs if len({tuple(recs[(a, d, 1)]["tokens"]) for a in final.values()}) != 1]
    resumed = [json.loads(line) for line in (sub / "resume_log.jsonl").read_text().splitlines()] if (sub / "resume_log.jsonl").exists() else []
    abandoned = sorted(str(p.parent.relative_to(sub)) for p in (sub / "main" / "images").glob("*/*/ABANDONED.json"))
    validation = FC.read_json(sub / "main" / "validation.json", {})
    return write(run / "gates" / "main_comparison.json", {
        "status": "RECORDED", "model": model, "label": cfg["label"], "requests": len(recs), "expected_requests": manifest["expected_requests"]["main"],
        "images": len(commits), "methods": out,
        "turn1_tokens_identical_across_the_three_arms": {"dialogues": len(dialogs), "mismatch_count": len(t1_bad), "mismatches": t1_bad[:SHOW]},
        "execution": dict(FC.restarts(sub, "main"), resumes_inside_an_image=len(resumed),
                          rows_dropped_at_resume=int(sum(e.get("dropped_rows", 0) for e in resumed)), abandoned_attempts=abandoned,
                          failed_requests_in_committed_rows=0,
                          note="a request that fails aborts its image attempt; the image is measured again from its interrupted dialogue (or from "
                               "its first request) by the next process start, so no committed row is a failed request"),
        "phase_validation": {k: validation.get(k) for k in ("status", "requests", "independent_image_audit")},
        "config_sha256": config["_file_sha256"], "written_at_utc": FC.utc(),
        "note": "recorded, not a gate: the main phase is not stopped by a token mismatch (instruction); quality is computed from this run's answers"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tests", "gate", "admit", "main"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", choices=("gate", "dev"))
    a = ap.parse_args()
    run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
    model_of(run)
    name = {"tests": "tests", "gate": a.phase, "admit": "admission", "main": "main_comparison"}[a.cmd]
    path = run / "gates" / f"{name}.json"
    if path.exists():
        doc = json.loads(path.read_text())
        print(json.dumps({"status": doc["status"], "recorded": True}))
    elif a.cmd == "tests":
        doc = stage_tests(run, frozen(run))
    elif a.cmd == "gate":
        doc = judge(run, a.phase)
    elif a.cmd == "admit":
        doc = stage_admit(run)
    else:
        doc = stage_main(run)
    sys.exit(0 if doc["status"] in ("PASS", "RECORDED") else 3)


if __name__ == "__main__":
    main()
