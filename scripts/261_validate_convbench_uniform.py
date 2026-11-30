#!/usr/bin/env python3
"""Gates of the ConvBench run with the uniform Ours (contract docs/convbench_uniform_contract.md, section 6).

Reads committed conversations only; no model is loaded here (gate 3's evidence is written by scripts/260 --stage qindep,
gate 7 by scripts/262 --check).

  --stage tests                           gate 6: the existing test suites, both environments (no new failure); the new test file
  --stage gate  --model M --scale gate    gates 1-5 on the 4 gate conversations
  --stage gate  --model M --scale pilot   gates 1-5 on the 40 pilot conversations; the pilot table (reported: FullLoad measured again)
  --stage overflow-select --model M       recorded: does the pilot hold an Ours input above 4096 tokens? if not, pick 2 conversations
  --stage overflow-check  --model M       recorded: did the two extra conversations finish without a failed request?
  --stage admit --model M                 admission of the model's main phase: gates 1-7 all PASS (recorded once)
  --stage posthoc                         after everything (reported): gates 1 and 5 over the main phases; files outside this run unchanged

Gates (every one judged on every request / conversation of the phase; no tolerance)
  1  layer budget: k_l = ceil(0.25 N) in every layer, total 32 ceil(0.25 N); the bytes an Ours follow-up reads from the SSD equal
     the bytes the earlier Ours (PyramidKV-style allocation) read for the same conversation and turn in the main experiment
  2  every K and V row (and separator row) of the Ours store is bit-identical to the same token's row in the FullLoad store of
     the same conversation
  3  question independence: per-layer index tables, row counts and byte layout do not depend on the question
  4  Ours synchronous == asynchronous (generated tokens, bytes read); Ours executed twice: tokens, bytes and read calls equal
  5  turn-1 generated tokens equal the recorded turn-1 tokens of ReComp, FullLoad, IMPRESS, Ours (main experiment) and HyperInfer
  6  tests
  7  the judge reproduces recorded judgments character for character (scripts/262 --check)

Every result is written once to <res>/gates/...; a recorded result is never judged again and no criterion is changed
after the fact.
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

import convbench_uniform_common as UCC  # noqa: E402
import ours_uniform_common as UC  # noqa: E402

C = UCC.C
FULL, OURS, OURS_SYNC, OURS_REPEAT = UCC.FULL, UCC.OURS, UCC.OURS_SYNC, UCC.OURS_REPEAT
NEW_TEST = "test_convbench_uniform.py"
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")
BYTE_FIELDS = ("ssd_read_bytes", "packed_read_bytes")
REPEAT_FIELDS = ("ssd_read_bytes", "packed_read_bytes", "read_calls", "preadv_calls")
SHOW = UCC.SHOW
tokens, ok_row = UCC.tokens, UCC.ok
# failing before this work: the sets scripts/253 records (measured 2026-11-29 with the repository as it was before the uniform-Ours work)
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


def gate_path(res, model, name):
    return Path(res) / "gates" / (model or "") / f"{name}.json"


def write_once(path, doc, config):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"{path} already recorded; a gate result is not judged again")
    doc = dict(doc, config_sha256=config["_file_sha256"], at_utc=C.utc())
    C.atomic_json(path, doc)
    print(json.dumps({"gate_file": str(path), "status": doc.get("status")}, ensure_ascii=False), flush=True)
    return doc


def first_difference(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


# ----------------------------------------------------------------- gates
def gate1_budget(model, docs):
    """k_l in every layer (store metadata read back), and the bytes read against the recorded earlier Ours (same total budget)."""
    convs, bad, n = [], [], 0
    for cid, doc in docs.items():
        ev = doc.get("uniform_store") or {}
        c = ev.get("counts") or {"status": ev.get("status", "MISSING")}
        convs.append({"conversation_id": cid, "identity_ok": ev.get("identity_ok"), **c,
                      "status": "PASS" if c.get("status") == "PASS" and ev.get("identity_ok") is True else "FAIL"})
        by, ref = C.rows_by_key(doc), UCC.recorded_rows(model, cid)
        for t in (2, 3):
            n += 1
            new, old = by.get((OURS, t)), ref.get((UCC.PYR, t))
            if not ok_row(new) or not ok_row(old) or new["ssd_read_bytes"] != old["ssd_read_bytes"] or new["ssd_read_bytes"] <= 0:
                bad.append({"conversation_id": cid, "turn_id": t, "this_run_bytes": new.get("ssd_read_bytes") if ok_row(new) else None,
                            "earlier_ours_bytes": old.get("ssd_read_bytes") if ok_row(old) else None})
    good = bool(convs) and all(x["status"] == "PASS" for x in convs) and not bad
    return {"criterion": "every conversation: k_l = ceil(0.25 N) in all 32 layers and the rows sum to 32 ceil(0.25 N) (store metadata, read back; "
                         "the store names the uniform vector and the original row order); every Ours follow-up: SSD bytes read == the bytes the "
                         "earlier Ours (PyramidKV-style allocation) read for the same conversation and turn in the main experiment",
            "conversations": convs, "conversation_count": len(convs), "conversations_pass": sum(x["status"] == "PASS" for x in convs),
            "followup_requests": n, "byte_mismatches": len(bad), "first_byte_mismatches": bad[:SHOW], "ok": good}


def gate2_rows(docs):
    convs = []
    for cid, doc in docs.items():
        r = (doc.get("uniform_store") or {}).get("rows_vs_fullload_store") or {"status": "MISSING"}
        convs.append({"conversation_id": cid, **r})
    good = bool(convs) and all(x["status"] == "PASS" for x in convs)
    return {"criterion": "every conversation: every K row and V row of the Ours store (and its separator rows) is bit-identical to the row of the same "
                         "token in the FullLoad store of the same conversation; both stores read back from disk after the conversation's requests",
            "conversations": convs, "conversation_count": len(convs), "conversations_pass": sum(x["status"] == "PASS" for x in convs),
            "kv_rows_compared": sum(x.get("kv_rows_compared", 0) for x in convs), "kv_rows_different": sum(x.get("kv_rows_different", 0) for x in convs),
            "separator_rows_compared": sum(x.get("separator_rows_compared", 0) for x in convs),
            "separator_rows_different": sum(x.get("separator_rows_different", 0) for x in convs), "ok": good}


def gate3_question(res, model, scale, docs, config):
    criterion = ("every conversation: the Ours stores built from the conversation's three questions hold the same per-layer index tables, row "
                 "counts, byte table, file set and metadata (except the record of the capturing request and the payload digest), and the same "
                 "layout as the store the phase committed")
    doc = C.read_json(Path(res) / "gates" / model / f"qindep_{scale}_evidence.json")
    if doc is None:
        return {"criterion": criterion, "ok": False, "reason": "the question-independence stage has no record"}
    items = doc["conversations"]
    pairs = [p for it in items for p in it["reported_payload"]["pairs"]]
    same = [p for p in pairs if p["equal_prompt_length"]]
    other = [p for p in pairs if not p["equal_prompt_length"]]
    good = (doc["config_sha256"] == config["_file_sha256"] and [it["conversation_id"] for it in items] == list(docs)
            and bool(items) and all(it["status"] == "PASS" for it in items))
    return {"criterion": criterion,
            "reported_not_judged": "the K/V payload bytes (a turn-1 forward captures K/V that depend on the token length of its prompt; every store type)",
            "conversation_count": len(items), "conversations_pass": sum(it["status"] == "PASS" for it in items),
            "conversations": [{k: it[k] for k in ("conversation_id", "status", "index_tables_row_counts_byte_table_equal", "layout_equal_to_committed_store",
                                                  "metadata_keys_that_differ", "prompt_tokens")} for it in items],
            "payload_summary": {"question_pairs": len(pairs), "equal_prompt_length_pairs": len(same),
                                "equal_prompt_length_pairs_with_equal_payload": sum(p["payload_equal"] for p in same),
                                "different_prompt_length_pairs": len(other),
                                "different_prompt_length_pairs_with_equal_payload": sum(p["payload_equal"] for p in other),
                                "first_question_payload_equal_to_committed_store":
                                    sum(it["reported_payload"]["packed_sha256"][0] == it["reported_payload"]["committed_packed_sha256"] for it in items)},
            "ok": good}


def compare(docs, a, b, fields=()):
    """Requests of arm ``a`` against the same requests of arm ``b`` (same session): generated tokens of T1-T3 and, on T2-T3,
    the listed row fields.  A missing or failed request is a mismatch."""
    bad, n, followups = [], 0, 0
    for cid, doc in docs.items():
        by = C.rows_by_key(doc)
        for t in (1, 2, 3):
            ra, rb = by.get((a, t)), by.get((b, t))
            n += 1
            followups += t > 1
            if tokens(ra) is None or tokens(rb) is None:
                bad.append({"conversation_id": cid, "turn_id": t, "difference": ["missing or failed request"]})
                continue
            diff = []
            if tokens(ra) != tokens(rb):
                diff.append(f"tokens (lengths {len(tokens(ra))} / {len(tokens(rb))}, first difference at {first_difference(tokens(ra), tokens(rb))})")
            if t > 1:
                diff += [f"{f}: {ra[f]} != {rb[f]}" for f in fields if ra[f] != rb[f]]
            if diff:
                bad.append({"conversation_id": cid, "turn_id": t, "difference": diff})
    return {"a": a, "b": b, "requests": n, "followup_requests": followups, "mismatches": len(bad), "first_mismatches": bad[:SHOW],
            "compared": ["generated tokens (T1, T2, T3)"] + [f"{f} (T2, T3)" for f in fields], "ok": n > 0 and not bad}


def gate5_turn1(model, docs, roles):
    """Turn-1 tokens of every arm of this run against every earlier record of the same conversation."""
    bad, missing = [], 0
    for cid, doc in docs.items():
        by, ref = C.rows_by_key(doc), UCC.recorded_rows(model, cid)
        mine = {r: tokens(by.get((r, 1))) for r in roles}
        old = {name: tokens(ref.get((name, 1))) for name in UCC.RECORDED}
        missing += sum(v is None for v in old.values())
        seqs = list(mine.values()) + list(old.values())
        if any(s is None for s in seqs) or len({tuple(s) for s in seqs}) != 1:
            base = next((s for s in old.values() if s is not None), None)
            bad.append({"conversation_id": cid,
                        "this_run": {r: (None if s is None else {"tokens": len(s), "first_difference": None if base is None or s == base else first_difference(s, base)})
                                     for r, s in mine.items()},
                        "earlier": {k: (None if s is None else len(s)) for k, s in old.items()}})
    return {"criterion": "every conversation: the turn-1 generated tokens of every arm of this phase equal the turn-1 tokens recorded for ReComp, "
                         "FullLoad, IMPRESS, Ours (PyramidKV-style allocation; main experiment) and HyperInfer (HyperInfer run)",
            "conversations": len(docs), "arms": list(roles), "earlier_records": list(UCC.RECORDED), "missing_earlier_records": missing,
            "mismatches": len(bad), "first_mismatches": bad[:SHOW], "ok": bool(docs) and not bad and not missing}


# ------------------------------------------------------------ pilot table
def cells(rows_of, docs):
    """{(conversation, turn): cell} of one method; ``rows_of(cid, doc)`` -> {turn: row}.  Failed requests are left out."""
    out = {}
    for cid, doc in docs.items():
        for t, r in rows_of(cid, doc).items():
            if ok_row(r):
                out[(cid, t)] = {"cluster": cid, "ttft": r["ttft_ms"], "bytes": r["ssd_read_bytes"], "calls": r["read_calls"],
                                 "tokens": tuple(r["generated_token_ids"]), "score": 0.0}
    return out


def here(role):
    return lambda cid, doc: {t: C.rows_by_key(doc).get((role, t)) for t in (1, 2, 3)}


def there(model, name):
    return lambda cid, doc: {t: UCC.recorded_rows(model, cid).get((name, t)) for t in (1, 2, 3)}


def system_summary(c):
    if not any(k[1] > 1 for k in c):
        return {"requests": 0}
    s = UC.summary(c)
    s.pop("quality", None)
    return s


def ratio(a, b, turns=(2, 3)):
    """Ratio of means a / b over the common requests, conversation-cluster bootstrap; None when there is no common request."""
    per = UC.per_cluster(a, b, "ttft", turns=turns)
    return UC.paired_ratio(per) if len(per) else None


def pilot_table(model, docs):
    """Reported (not a gate): FullLoad measured again in this session against its recorded value (date-to-date variation), and
    Ours against every recorded method on the same requests (TTFT only; quality needs the judge and is reported for the main phase)."""
    now = {"FullLoad (이번 세션)": cells(here(FULL), docs), "Ours": cells(here(OURS), docs)}
    old = {name: cells(there(model, name), docs) for name in UCC.RECORDED}
    out = {"status": "REPORTED", "conversations": len(docs),
           "methods": {**{n: system_summary(c) for n, c in now.items()}, **{f"{n} (기존 기록)": system_summary(c) for n, c in old.items()}}}
    full_now, full_old = now["FullLoad (이번 세션)"], old["FullLoad"]
    out["fullload_this_session_over_recorded"] = {
        "followup_ttft_ratio": ratio(full_now, full_old),
        "turn1_ttft_ratio": ratio(full_now, full_old, turns=(1,)),
        "tokens_equal": int(sum(k in full_old and full_now[k]["tokens"] == full_old[k]["tokens"] for k in full_now)), "requests": len(full_now)}
    out["ours_over_fullload_same_session_ttft_ratio"] = ratio(now["Ours"], full_now)
    out["ours_vs_recorded"] = {name: {"ttft_ratio": ratio(now["Ours"], c),
                                      "followup_tokens_equal": int(sum(k in now["Ours"] and now["Ours"][k]["tokens"] == c[k]["tokens"] for k in c if k[1] > 1)),
                                      "followup_requests": int(sum(1 for k in c if k[1] > 1))} for name, c in old.items()}
    out["requests_above_4096"] = sum(1 for d in docs.values() for r in d["rows"] if r["role"] == OURS and ok_row(r) and r["input_above_4096"])
    out["note"] = ("not a gate. This pilot rotates 4 arms (FullLoad, Ours synchronous, Ours, Ours a second time); the main experiment rotated 4 "
                   "(ReComp, FullLoad, IMPRESS, Ours) and the HyperInfer run measured one arm. Recorded values were measured on other days: "
                   "ratios against them include date-to-date variation, which the FullLoad row measures.")
    return out


# ------------------------------------------------------------- stages
def stage_gate(res, config, model, scale):
    index, _ = C.load_index()
    if not C.phase_complete(res, model, scale):
        raise SystemExit(f"the {scale} phase of {model} is not complete")
    docs = C.committed(res, model, scale, index)
    roles = UCC.PHASE_ROLES[scale]
    failures = [{k: f[k] for k in ("conversation_id", "method", "turn_id", "stage", "error_type", "error")} for d in docs.values() for f in d["failures"]]
    doc = {"gate": f"gates_on_{scale}", "model": model, "scale": scale, "conversations": len(docs), "requests": sum(len(d["rows"]) for d in docs.values()),
           "failed_requests": failures, "gates": {}}
    G = doc["gates"]
    G["gate1_layer_budget"] = gate1_budget(model, docs)
    G["gate2_rows_equal_fullload_store"] = gate2_rows(docs)
    G["gate3_question_independent"] = gate3_question(res, model, scale, docs, config)
    G["gate4_sync_equals_async"] = dict(compare(docs, OURS, OURS_SYNC, fields=BYTE_FIELDS),
                                        criterion="Ours: generated tokens (T1-T3) and bytes read (all, packed) identical between the asynchronous and the "
                                                  "synchronous arm, every request")
    G["gate4_repeat"] = dict(compare(docs, OURS_REPEAT, OURS, fields=REPEAT_FIELDS),
                             criterion="Ours executed a second time: generated tokens, bytes read and read call counts equal, every request")
    G["gate5_turn1_tokens_equal_earlier_runs"] = gate5_turn1(model, docs, roles)
    doc["no_failed_request"] = not failures
    if scale == "pilot":
        doc["pilot_table"] = pilot_table(model, docs)
    doc["failed"] = [k for k, g in G.items() if not g["ok"]] + (["no_failed_request"] if failures else [])
    doc["status"] = "PASS" if not doc["failed"] else "FAIL"
    return write_once(gate_path(res, model, f"gate_{scale}"), doc, config)


def stage_overflow_select(res, config, model):
    index, _ = C.load_index()
    docs = C.committed(res, model, "pilot", index)
    above = [{"conversation_id": cid, "method": r["method"], "turn": r["turn_id"], "input_tokens": r["input_tokens"]}
             for cid, d in docs.items() for r in d["rows"] if r["role"] == OURS and ok_row(r) and r["input_above_4096"]]
    path = C.model_dir(res, model) / "overflow_selection.json"
    if path.exists():
        raise FileExistsError(path)
    if above:
        doc = {"needed": False, "reason": "the pilot contains Ours inputs above 4096 tokens", "pilot_requests_above_4096": above, "ordinals": []}
    else:
        ranked = []
        for conv in index:
            ref = UCC.recorded_rows(model, conv["conversation_id"])
            ranked.append((max(ref[(UCC.PYR, t)]["input_tokens"] for t in (1, 2, 3) if ok_row(ref.get((UCC.PYR, t)))), conv["ordinal"], conv["conversation_id"]))
        ranked.sort(reverse=True)
        chosen = ranked[:C.OVERFLOW_CONVERSATIONS]
        doc = {"needed": True, "reason": "the pilot contains no Ours input above 4096 tokens", "pilot_requests_above_4096": [],
               "selection_rule": "the conversations with the largest Ours input in the main experiment's record",
               "ordinals": [o for _, o, _ in chosen],
               "selected": [{"conversation_id": c, "ordinal": o, "recorded_ours_largest_input_tokens": n, "above_4096_in_record": n > C.CONTEXT_LIMIT}
                            for n, o, c in chosen],
               "note": None if all(n > C.CONTEXT_LIMIT for n, _, _ in chosen) else
               "no Ours input of this model exceeded 4096 tokens in the main experiment; the conversations with the longest inputs are run instead"}
    doc.update(model=model, config_sha256=config["_file_sha256"], at_utc=C.utc())
    C.atomic_json(path, doc)
    print(json.dumps({"overflow_selection": {k: doc[k] for k in ("needed", "ordinals")}}), flush=True)


def stage_overflow_check(res, config, model):
    index, _ = C.load_index()
    sel = C.read_json(C.model_dir(res, model) / "overflow_selection.json")
    if not sel["needed"]:
        return write_once(gate_path(res, model, "overflow"), {"gate": "inputs_above_4096", "status": "COVERED_BY_PILOT",
                                                              "pilot_requests_above_4096": sel["pilot_requests_above_4096"]}, config)
    docs = C.committed(res, model, "overflow", index)
    rows = [{"conversation_id": cid, "method": r["method"], "turn": r["turn_id"], "status": r["status"], "input_tokens": r.get("input_tokens"),
             "generated_tokens": r.get("generated_tokens"), "ttft_ms": r.get("ttft_ms"), "failure": r.get("failure")}
            for cid, d in docs.items() for r in d["rows"]]
    failed = [r for r in rows if r["status"] != "ok"]
    above = [r for r in rows if r["status"] == "ok" and r["input_tokens"] > C.CONTEXT_LIMIT]
    return write_once(gate_path(res, model, "overflow"),
                      {"gate": "inputs_above_4096", "status": "PASS" if rows and not failed else "FAIL", "selection": sel, "requests": len(rows),
                       "failed_requests": failed, "requests_above_4096": len(above), "rows": rows,
                       "note": "recorded; not a condition of the admission (gates 1-7 are)"}, config)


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


def stage_tests(res, config):
    if "_dev_" in res.name and os.environ.get("CONVBENCH_MAIN_DEV_SKIP_TESTS") == "1":      # development rehearsals only; never a measurement
        return write_once(gate_path(res, None, "tests"), {"gate": "gate6_tests", "status": "PASS", "suites": None,
                                                          "rehearsal_note": "test suites skipped in a development rehearsal"}, config)
    suites = [run_suite(sys.executable), run_suite(PY_CROSS)]
    new = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", NEW_TEST], capture_output=True, text=True, cwd=ROOT)
    ran = re.search(r"^Ran (\d+) tests", new.stdout + new.stderr, re.M)
    new_ok = new.returncode == 0 and ran is not None and int(ran.group(1)) > 0
    good = all(r["status"] == "PASS" for r in suites) and new_ok
    return write_once(gate_path(res, None, "tests"),
                      {"gate": "gate6_tests", "status": "PASS" if good else "FAIL", "suites": suites,
                       "new_unit_tests": {"file": f"tests/{NEW_TEST}", "ran": int(ran.group(1)) if ran else 0, "ok": new_ok},
                       "failed": [] if good else [f for r in suites for f in r["new_failures"]] + ([] if new_ok else [NEW_TEST]),
                       "criterion": "no failing test other than the failures that existed before the uniform-Ours work (per environment: "
                                    "baseline_failures_for_this_environment, the sets of scripts/253); tests/test_convbench_uniform.py passes"}, config)


def stage_admit(res, config, model):
    def status(path, sub=None):
        doc = C.read_json(path)
        if doc is None or doc.get("config_sha256") != config["_file_sha256"]:
            return "MISSING"
        if sub is not None:
            doc = (doc.get("models") or {}).get(sub) or {}
        return doc.get("status", "MISSING")
    parts = {"gate6_tests": status(gate_path(res, None, "tests")),
             "gate7_judge_reproduces_recorded_judgments": status(gate_path(res, None, "judge_check"), model),
             "gates_1_to_5_on_4_conversations": status(gate_path(res, model, "gate_gate")),
             "gates_1_to_5_on_pilot_40": status(gate_path(res, model, "gate_pilot"))}
    good = all(v == "PASS" for v in parts.values())
    reasons = []
    for name in ("gate_gate", "gate_pilot"):
        doc = C.read_json(gate_path(res, model, name)) or {}
        for gname, g in doc.get("gates", {}).items():
            if not g.get("ok"):
                reasons.append({"where": name, "gate": gname,
                                "detail": {k: v for k, v in g.items() if not k.startswith("first_") and k not in ("conversations",)},
                                "examples": (g.get("first_mismatches") or g.get("first_byte_mismatches") or [])[:5]})
        if doc.get("failed_requests"):
            reasons.append({"where": name, "gate": "no_failed_request", "failed_requests": doc["failed_requests"][:10]})
    tests = C.read_json(gate_path(res, None, "tests")) or {}
    if tests.get("status") not in ("PASS", None):
        reasons.append({"where": "tests", "gate": "gate6_tests", "new_failures": tests.get("failed")})
    check = ((C.read_json(gate_path(res, None, "judge_check")) or {}).get("models") or {}).get(model)
    if check is not None and check.get("status") != "PASS":
        reasons.append({"where": "judge_check", "gate": "gate7_judge_reproduces_recorded_judgments", "differences": check.get("differences", [])[:5]})
    return write_once(gate_path(res, model, "admission"),
                      {"gate": "admission", "model": model, "status": "PASS" if good else "FAIL", "parts": parts, "failed_gates": reasons,
                       "rule": "the model's main phase starts only if gates 1-7 are PASS on the 4 gate conversations and on the 40 pilot conversations; "
                               "the pilot table and the inputs-above-4096 check are recorded, not a condition; TTFT and quality are not gates"}, config)


def stage_posthoc(res, config):
    """After the run; reported, not a gate: gates 1 and 5 over the main phases, and files outside this run as they were."""
    E = UCC.load_with_common("_convbench_uniform_runner", "217_eval_convbench_main.py")
    index, _ = C.load_index()
    per_model = {}
    for model in C.MODELS:
        if not C.phase_complete(res, model, "main"):
            per_model[model] = {"status": "main phase not complete"}
            continue
        docs = C.committed(res, model, "main", index)
        g1, g5 = gate1_budget(model, docs), gate5_turn1(model, docs, [OURS])
        per_model[model] = {"gate1_layer_budget_all_conversations": {k: v for k, v in g1.items() if k != "conversations"},
                            "gate5_turn1_tokens_all_conversations": g5,
                            "failed_requests": sum(len(d["failures"]) for d in docs.values()), "conversations": len(docs)}
    inventory = E.Backend("next").B.stat_inventory
    before = json.loads((res / "protection_before.json").read_text())
    after = inventory(res)
    changed = None
    if after["sha256"] != before["sha256"]:      # which files: compare the listings
        import gzip
        with gzip.open(res / "protection_before.tsv.gz", "rt") as f:
            old = dict(line.rstrip("\n").split("\t", 1) for line in f)
        after = inventory(res, res / "protection_after.tsv.gz")
        with gzip.open(res / "protection_after.tsv.gz", "rt") as f:
            now = dict(line.rstrip("\n").split("\t", 1) for line in f)
        changed = {"modified": sorted(k for k in old if k in now and now[k] != old[k])[:200], "removed": sorted(k for k in old if k not in now)[:200],
                   "added": sorted(k for k in now if k not in old)[:200],
                   "counts": {"modified": sum(1 for k in old if k in now and now[k] != old[k]), "removed": sum(1 for k in old if k not in now),
                              "added": sum(1 for k in now if k not in old)}}
    source = C.freeze_violations(config["source_sha256"])
    out = {"status": "REPORTED", "models": per_model, "existing_files_unchanged": after["sha256"] == before["sha256"], "before": before, "after": after,
           "changed": changed, "frozen_source_changed": source, "config_sha256": config["_file_sha256"], "at_utc": C.utc(),
           "note": "added files are other work in the repository; modified or removed files of results/, runs/ and kvstore* would be a violation"}
    C.atomic_json(res / "gates" / "posthoc.json", out)
    print(json.dumps({"existing_files_unchanged": out["existing_files_unchanged"], "frozen_source_changed": source}), flush=True)
    return dict(out, status="PASS")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True)
    p.add_argument("--stage", choices=("tests", "gate", "overflow-select", "overflow-check", "admit", "posthoc"), required=True)
    p.add_argument("--model", choices=C.MODELS)
    p.add_argument("--scale", choices=("gate", "pilot"))
    args = p.parse_args()
    res = args.res.resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    config = UCC.verify_freeze(res)
    if args.stage == "tests":
        doc = stage_tests(res, config)
    elif args.stage == "gate":
        doc = stage_gate(res, config, args.model, args.scale)
    elif args.stage == "overflow-select":
        return stage_overflow_select(res, config, args.model)
    elif args.stage == "overflow-check":
        doc = stage_overflow_check(res, config, args.model)
    elif args.stage == "admit":
        doc = stage_admit(res, config, args.model)
    else:
        doc = stage_posthoc(res, config)
    sys.exit(0 if doc.get("status") in ("PASS", "COVERED_BY_PILOT") else 1)


if __name__ == "__main__":
    main()
