#!/usr/bin/env python3
"""Gates and recorded comparisons of the ConvBench run in the final configuration (scripts/290; contract
docs/final_ws_convbench_contract.md, section 4).

  tests --res results/final_ws_convbench_<UTC>                   existing suites, both environments (gate 5; once per run)
  gate  --res ... --model M --scale gate|pilot                   gates 0-4 of the 4-conversation phase / the 40-conversation pilot
  admit --res ... --model M                                      the main phase of M is started only if this is PASS
  main  --res ... --model M                                      after the main phase: counts against the earlier records
                                                                 (recorded, never a stop)

The gate definitions are the ones of the MT-GQA runs of this work (scripts/288 ``gate_checks``), applied to conversations.
Exit status 0 = PASS (or RECORDED), 3 = FAIL.  A recorded result is not judged again.  Nothing here loads a model.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_convbench_common as FWC  # noqa: E402

C, FC = FWC.C, FWC.FC
SHOW = FC.SHOW


def load_288():
    name = "_final_ws_convbench_validate288"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/288_validate_final_ws_mtgqa.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V = load_288()


def write(path, doc):
    FC.write_json(path, doc)
    print(json.dumps({k: doc[k] for k in ("status", "failed") if k in doc}, ensure_ascii=False))
    return doc


def stage_tests(res, config):
    suites = [V.run_suite(FC.PY_RUN), V.run_suite(FC.PY_CROSS)]
    ok = all(s["status"] == "PASS" for s in suites)
    return write(res / "gates" / "tests.json", {
        "gate": "5: existing_tests_no_new_failure", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [x for s in suites for x in s["new_failures"]], "written_at_utc": FC.utc(),
        "config_sha256": config["_file_sha256"], "baseline": str(V.BASELINE.relative_to(ROOT)), "baseline_sha256": FC.sha(V.BASELINE),
        "criterion": "python -m unittest discover -s tests in both environments: no failing test other than the ones listed in "
                     "docs/final_ws_baseline_failures.json (the rule of scripts/288)"})


def phase_state(res, model, phase):
    config = FWC.verify_freeze(res)
    if not C.phase_complete(res, model, phase):
        raise SystemExit(f"the {phase} phase of {model} is not complete")
    index, _ = C.load_index()
    convs = [c["conversation_id"] for c in C.phase_conversations(res, model, phase, index)]
    cells, docs, failed = FWC.committed(res, model, phase, convs)
    if sorted(docs) != sorted(convs):
        raise SystemExit("committed conversations differ from the phase list")
    return config, convs, cells, docs, failed


def judge(res, model, scale):
    config, convs, cells, docs, failed = phase_state(res, model, scale)
    specs = config["models"][model]["gpu_copy_arms"]            # role -> the arm entry (family, copy rule, conversion, method)
    roles = FWC.PHASE_ROLES[scale]
    expected = len(convs) * 3 * len(roles)
    got = sum(len(cells.get(r, {})) for r in roles)
    gates = {"requests_completed": {
        "requests": expected, "completed": got, "mismatch_count": (expected - got) + len(failed), "failed_rows": len(failed), "examples": failed[:SHOW],
        "conversations_with_a_failed_request": sorted({x["conversation_id"] for x in failed})[:SHOW],
        "status": "PASS" if got == expected and not failed else "FAIL",
        "criterion": "every request of the phase completed (a failed request has no tokens to compare)"}}
    info = {}
    if gates["requests_completed"]["status"] == "PASS":
        old = FWC.earlier_cells(model, convs)
        arm = {r: cells[r] for r in roles}
        earlier = {m: {"run": str(run.relative_to(ROOT)), "arm": role} for m, (run, role) in FWC.EARLIER.items()}
        g, info = V.gate_checks({r: specs[r] for r in roles}, FWC.ROLES, arm, old, convs, earlier)
        gates.update(g)
    failed_gates = [k for k, g in gates.items() if g["status"] == "FAIL"]
    return write(res / "gates" / model / f"gate_{scale}.json", {
        "status": "PASS" if not failed_gates else "FAIL", "phase": scale, "model": model, "label": FWC.MODEL_LABEL[model],
        "requests": got, "conversations": len(convs), "gates": gates, "failed": failed_gates, "recorded": info,
        "config_sha256": config["_file_sha256"], "contract_sha256": config["contract_sha256"], "written_at_utc": FC.utc()})


def stage_admit(res, model):
    config = FWC.verify_freeze(res)
    parts = {"tests": FC.read_json(res / "gates" / "tests.json"), "gate": FC.read_json(res / "gates" / model / "gate_gate.json"),
             "pilot": FC.read_json(res / "gates" / model / "gate_pilot.json")}
    status = {name: (doc or {}).get("status", "MISSING") for name, doc in parts.items()}
    same = all(doc is not None and doc.get("config_sha256") == config["_file_sha256"] for doc in parts.values())
    ok = same and all(v == "PASS" for v in status.values())
    return write(res / "gates" / model / "admission.json", {
        "status": "PASS" if ok else "FAIL", "model": model, "gates": status, "failed": [k for k, v in status.items() if v != "PASS"],
        "same_freeze": bool(same), "config_sha256": config["_file_sha256"], "written_at_utc": FC.utc(),
        "rule": "the main phase of this model is started only if the existing tests, the 4-conversation gate and the 40-conversation pilot gate "
                "are all PASS for this freeze; a FAIL is reported and the main phase of this combination is not started"})


def stage_main(res, model):
    """After the main phase: counts against the earlier records.  Recorded; the main phase is never stopped by them."""
    config, convs, cells, docs, failed = phase_state(res, model, "main")
    old = FWC.earlier_cells(model, convs)
    out = {}
    for method, role in FWC.FINAL.items():
        mine = cells.get(role, {})
        tok = FC.token_mismatches(mine, old[method])
        fields = ("needed_kv_bytes", "probe_io") if method == "HyperInfer" else ("bytes",)
        byt = FC.compare(mine, old[method], (), followup_fields=fields)
        out[method] = {"role": role, "requests": len(mine), "token_mismatches": {k: v for k, v in tok.items() if k != "score_changed"},
                       "read_bytes": {k: byt[k] for k in ("fields", "requests", "mismatch_count", "mismatches")},
                       "conversations_with_all_three_answers_equal_to_the_earlier_record": int(sum(
                           all((c, t) in mine and (c, t) in old[method] and mine[(c, t)]["tokens"] == old[method][(c, t)]["tokens"] for t in (1, 2, 3))
                           for c in convs))}
    t1_bad = [c for c in convs if len({tuple(cells[r][(c, 1)]["tokens"]) for r in FWC.MAIN_ROLES if (c, 1) in cells.get(r, {})}) != 1]
    pdir = C.phase_dir(res, model, "main")
    resume = [e for e in C.read_jsonl(Path(res) / "resume_log.jsonl") if e.get("model") == model and e.get("phase") == "main"]
    starts = [e for e in C.read_jsonl(Path(res) / "process_log.jsonl") if e.get("model") == model and e.get("phase") == "main"]
    attempts = C.read_json(pdir / "attempts.json", {})
    done = C.read_json(pdir / "DONE.json", {})
    return write(res / "gates" / model / "main_comparison.json", {
        "status": "RECORDED", "model": model, "label": FWC.MODEL_LABEL[model], "requests": sum(len(cells.get(r, {})) for r in FWC.MAIN_ROLES),
        "expected_requests": len(convs) * 3 * len(FWC.MAIN_ROLES), "conversations": len(convs), "methods": out,
        "turn1_tokens_identical_across_the_three_arms": {"conversations": len(convs), "mismatch_count": len(t1_bad), "mismatches": t1_bad[:SHOW]},
        "execution": {"process_starts": len(starts), "restarts": max(0, len(starts) - 1),
                      "failed_requests_in_committed_rows": len(failed), "failed_request_examples": failed[:SHOW],
                      "conversations_with_a_failed_request": int(done.get("conversations_with_failed_requests") or 0),
                      "conversations_run_more_than_once": int(sum(1 for v in attempts.values() if int(v) > 1)),
                      "abandoned_attempts": [{k: e.get(k) for k in ("conversation_id", "mode", "attempt_abandoned", "rows_discarded", "at_utc")} for e in resume][:50],
                      "abandoned_attempt_count": len(resume),
                      "note": "scripts/217's rule: a conversation with a failed request is run once more from turn 1; a second failure is committed "
                              "with the failed request recorded (its later turns of that method are not executed)"},
        "config_sha256": config["_file_sha256"], "written_at_utc": FC.utc(),
        "note": "recorded, not a gate: the main phase is not stopped by a token mismatch (instruction); quality is computed from this run's answers"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tests", "gate", "admit", "main"))
    ap.add_argument("--res", required=True)
    ap.add_argument("--model", choices=C.MODELS)
    ap.add_argument("--scale", choices=("gate", "pilot"))
    a = ap.parse_args()
    res = (ROOT / a.res if not Path(a.res).is_absolute() else Path(a.res)).resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    if a.cmd != "tests" and a.model is None:
        ap.error("--model")
    path = {"tests": res / "gates" / "tests.json", "gate": res / "gates" / str(a.model) / f"gate_{a.scale}.json",
            "admit": res / "gates" / str(a.model) / "admission.json", "main": res / "gates" / str(a.model) / "main_comparison.json"}[a.cmd]
    if path.exists():
        doc = json.loads(path.read_text())
        print(json.dumps({"status": doc["status"], "recorded": True}))
    elif a.cmd == "tests":
        doc = stage_tests(res, FWC.verify_freeze(res))
    elif a.cmd == "gate":
        doc = judge(res, a.model, a.scale)
    elif a.cmd == "admit":
        doc = stage_admit(res, a.model)
    else:
        doc = stage_main(res, a.model)
    sys.exit(0 if doc["status"] in ("PASS", "RECORDED") else 3)


if __name__ == "__main__":
    main()
