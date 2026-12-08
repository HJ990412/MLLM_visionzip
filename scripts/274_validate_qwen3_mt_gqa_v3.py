#!/usr/bin/env python3
"""Gates of the third Qwen3-VL-8B x MT-GQA measurement (docs/qwen3_mtgqa_v3_contract.md, section 5).
The gates of scripts/271_validate_qwen3_mt_gqa_v2.py; the Ours arms use the blocking GPU copy, and every
Ours row is checked to have run with it.

  --stage tests    existing test suites, both environments: no failure that did not exist before
  --stage logic    tests/test_qwen3_v2.py (the KV-head rule against the model's own attention, the
                   no-grouping case, the layer-ordered read) + the first port's tests and the
                   public-function tests of the shared selection code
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
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


X = load_script("_qwen3_eval_v3", "273_eval_qwen3_mt_gqa_v3.py")
V1 = load_script("_qwen3_validate", "268_validate_qwen3_mt_gqa.py")
E = X.E
compare, run_suite, SHOW = V1.compare, V1.run_suite, V1.SHOW
NEW_TEST = "tests.test_qwen3_v2"
PUBLIC_REPO = os.environ.get("IMPRESS_OFFICIAL_REPO", "/home/dblab/hj/_external_ref/HyperInfer")
NEEDED = ("test_scores_and_selection_equal_the_models_attention_summed_per_kv_head", "test_selection_and_output_are_the_same",
          "test_stores_are_the_same_bytes", "test_layer_stream_equals_the_one_read_path",
          "test_no_layer_uses_rows_that_have_not_arrived", "test_default_probe_unit_writes_the_old_store_byte_for_byte")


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


def stage_tests(run, config):
    suites = [run_suite(sys.executable), run_suite(V1.PY_CROSS)]
    ok = all(s["status"] == "PASS" for s in suites)
    return receipt(run, "tests", {
        "gate": "existing_tests_no_new_failure", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [f for s in suites for f in s["new_failures"]],
        "criterion": "no failing test other than the ones listed in docs/qwen3_mtgqa_baseline_failures.json (failures that existed "
                     "before any Qwen3 work); tests/test_qwen3_port.py and tests/test_qwen3_v2.py are part of both suites"}, config)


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
    # the public-function tests include two that need CUDA (float16 softmax, an allocation on cuda:0): the GPU stays visible for them
    q = subprocess.run([sys.executable, "-m", "unittest", "-v", "tests.test_qwen3_port", "tests.test_impress_official.PublicEquivalenceTests",
                        "tests.test_hyperinfer_v2"], capture_output=True, text=True, cwd=ROOT,
                       env={k: v for k, v in env.items() if k != "CUDA_VISIBLE_DEVICES"})
    qtext = q.stdout + q.stderr
    qran = re.search(r"^Ran (\d+) tests", qtext, re.M)
    qskipped = re.findall(r"\.\.\. skipped", qtext)
    ok = (p.returncode == 0 and bool(ran) and not skipped and head == io_.OFFICIAL_COMMIT and q.returncode == 0 and not qskipped
          and all(results.get(t) == "ok" for t in NEEDED))
    return receipt(run, "logic", {
        "gate": "kv_head_rule_and_layer_stream_logic", "status": "PASS" if ok else "FAIL", "failed": [] if ok else [NEW_TEST],
        "ran": int(ran.group(1)) if ran else None, "tests": results, "skipped": len(skipped), "public_checkout_head": head,
        "needed_tests": {t: results.get(t) for t in NEEDED},
        "shared_function_tests": {"suites": "tests.test_qwen3_port + tests.test_impress_official.PublicEquivalenceTests + tests.test_hyperinfer_v2",
                                  "ran": int(qran.group(1)) if qran else None, "skipped": len(qskipped), "ok": q.returncode == 0},
        "what_is_compared": "(a) the KV-head selector (KV heads 0,1,2; their keys from the sidecar; scores summed over the four query heads "
                            "of each KV head) against the attention the model's own arithmetic gives over the full KV (repeat_kv), summed the "
                            "same way; (b) a model with as many KV heads as query heads: new rule == old rule (store bytes, selection, output); "
                            "(c) select_tokens / Jaccard / vote / order / prefetch job are unchanged functions, compared with the public code by "
                            "tests/test_impress_official.py, tests/test_hyperinfer_v2.py and tests/test_qwen3_port.py. The public code has no "
                            "GQA path, so (a) cannot be compared with a public function",
        "tail": text[-2500:]}, config)


def phase_rows(run, phase):
    rows, commits = {}, {}
    for cp in sorted((run / phase / "images").glob("*/COMMITTED.json")):
        commits[cp.parent.name] = json.loads(cp.read_text())
        for r in E.read_jsonl(cp.parent / "raw.jsonl.gz"):
            rows[(r["method"], r["dialog_id"], r["turn"])] = r
    return rows, commits


def judge(run, phase, config):
    manifest = json.loads((run / "manifest.json").read_text())
    if not (run / f"{phase}_complete.json").exists():
        raise SystemExit(f"{phase} is not complete")
    rows, commits = phase_rows(run, phase)
    methods = config["phases"][phase]["methods"]
    dialogs = manifest["phase_dialogue_ids"][phase]
    if len(rows) != manifest["expected_requests"][phase] or sorted(commits) != sorted(manifest["phase_images"][phase]):
        raise SystemExit("row set differs from the manifest")
    follow = [(d, t) for d in dialogs for t in (2, 3)]
    every = [(d, t) for d in dialogs for t in (1, 2, 3)]
    gates = {}

    # ---- stores
    stores = [(img, kind, info) for img, c in commits.items() for kind, info in c["stores"].items()]
    bad = [[img, kind] for img, kind, info in stores if not info["readback_bit_equal_to_forward"]]
    gates["consistency_store_readback_equals_forward_kv"] = {
        "stores": len(stores), "mismatch_count": len(bad), "mismatches": bad[:SHOW], "status": "PASS" if stores and not bad else "FAIL",
        "criterion": "every store (FullLoad / IMPRESS layout of either probe unit / Ours) read back from disk == the prefix K/V (and, for "
                     "the IMPRESS layouts, the probe keys and the prefix-row trailer) of the forward that produced it, bit for bit"}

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
    bad = [img for img, c in commits.items() if not (c["reference"]["packed_sha256_same"] and c["reference"]["packed_selection_same"]
                                                    and c["reference"]["packed_importance_bits_same"] and c["reference"]["N_image_same"])]
    gates["ours_store_equals_the_first_runs_store"] = {
        "images": len(commits), "mismatches": bad[:SHOW], "status": "PASS" if not bad else "FAIL",
        "criterion": "kv_packed.bin (SHA-256), the selected tokens and the importance bits == the first run's (README 59) store of the image"}
    layers = None
    stream = compare(rows, every, X.OURS, X.OURS_ONCE, fields=("ssd_read_bytes", "k_keep", "cache_rows"))
    calls = {(rows[(X.OURS, d, t)]["read_calls"], rows[(X.OURS_ONCE, d, t)]["read_calls"]) for d, t in follow}
    layers = len(rows[(X.HYPER, follow[0][0], follow[0][1])]["layer_sim"])
    gates["ours_layer_stream_equals_one_read"] = dict(
        stream, read_calls_stream_and_one_read=sorted(calls), decoder_layers=layers,
        status="PASS" if stream["status"] == "PASS" and calls == {(layers, 1)} else "FAIL",
        criterion="generated tokens, bytes read, k and cache rows are the same; the layer-ordered read makes one call per decoder layer, "
                  "the other path one call")
    gates["ours_sync_equals_async"] = compare(rows, every, X.OURS_SYNC, X.OURS, fields=("ssd_read_bytes", "read_calls", "k_keep", "cache_rows"))
    gates["ours_repeat"] = compare(rows, every, X.OURS_REPEAT, X.OURS, fields=("ssd_read_bytes", "read_calls"))
    wrong = [[m, d, t] for m in (X.OURS, X.OURS_SYNC, X.OURS_REPEAT, X.OURS_NAN) for d, t in follow
             if rows[(m, d, t)].get("gpu_copy") != "blocking" or rows[(m, d, t)].get("readahead") != "layer_stream"]
    gates["ours_gpu_copy_is_blocking"] = {
        "requests": 4 * len(follow), "mismatch_count": len(wrong), "mismatches": wrong[:SHOW], "status": "PASS" if follow and not wrong else "FAIL",
        "criterion": "every follow-up request of the layer-ordered Ours arms ran with readahead=layer_stream and gpu_copy=blocking"}
    nan = compare(rows, every, X.OURS_NAN, X.OURS, fields=("ssd_read_bytes", "read_calls"))
    guards = [rows[(X.OURS_NAN, d, t)]["unread_guard"] for d, t in follow]
    early = sum(len(g["layers_used_before_read"]) for g in guards)
    nonfinite = sum(bool(g["non_finite_layers"]) for g in guards)
    held = sum(g["layers_whose_later_layers_still_held_nan"] == g["layers_with_later_layers"] == layers - 1 for g in guards)
    gates["ours_unread_layers_not_used"] = dict(
        nan, requests_checked=len(guards), layers_used_before_their_read=int(early), requests_with_non_finite_attention=int(nonfinite),
        requests_where_every_later_layer_still_held_nan=int(held),
        status="PASS" if nan["status"] == "PASS" and guards and early == 0 and nonfinite == 0 and held == len(guards) else "FAIL",
        criterion="the host buffer and every visual GPU row hold NaN until read / written; at each layer's first attention call that "
                  "layer's rows are finite, the output is finite and the rows of all later layers are still NaN; tokens == the normal request")

    # ---- HyperInfer (KV-head rule)
    unit_bad = [[m, d, t] for m in methods for d, t in follow if "probe_unit" in rows[(m, d, t)]
                and rows[(m, d, t)]["probe_unit"] != ("query_head" if m == X.HYPER_QH else "kv_head")]
    sizes = set()
    for d, t in follow:
        r, o = rows[(X.HYPER, d, t)], rows[(X.HYPER_QH, d, t)]
        vn = r["N_image"] + 1
        sizes.add((r["io_per_kind"]["probe"]["bytes"] == layers * (vn * 3 * 128 * 2 + 3 * vn * 4),
                   o["io_per_kind"]["probe"]["bytes"] == layers * (vn * 1 * 128 * 2 + 3 * vn * 4)))
    gates["hyperinfer_probe_unit_and_probe_bytes"] = {
        "requests": len(follow), "wrong_unit": unit_bad[:SHOW], "probe_bytes_as_expected": sorted(sizes),
        "status": "PASS" if not unit_bad and sizes == {(True, True)} else "FAIL",
        "criterion": "every arm of the new rule ran with probe_unit=kv_head and read 3 key heads + the trailer per token and layer "
                     "(768 + 12 B); the pilot's old-rule arm ran with query_head and 256 + 12 B"}
    gates["hyperinfer_keep100_equals_fullload_loader_same_store"] = compare(rows, every, X.HYPER_KEEP100, X.FULL_OFFICIAL, kv_bytes=True)
    gates["hyperinfer_prefetch_off_equals_impress"] = compare(rows, every, X.HYPER_OFF, X.IMPRESS, digest=True,
                                                              fields=("ssd_read_bytes", "read_calls", "layer_sim", "layer_k_chunks"))
    gates["hyperinfer_output_equals_impress"] = compare(rows, every, X.HYPER, X.IMPRESS, digest=True, fields=("layer_sim",))
    gates["hyperinfer_repeat"] = compare(rows, every, X.HYPER_REPEAT, X.HYPER, digest=True)
    nan = compare(rows, every, X.HYPER_NAN, X.HYPER, digest=True)
    guards = [rows[(X.HYPER_NAN, d, t)]["unread_guard"] for d, t in follow]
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
    for m in (X.HYPER, X.HYPER_REPEAT, X.HYPER_NAN, X.HYPER_KEEP100):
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
    ref = [c["reference"] for c in commits.values()]
    other = sum(r["t1_dialogues_with_other_tokens"] for r in ref)
    gates["turn1_tokens_equal_the_first_run"] = {
        "dialogues": sum(r["t1_dialogues"] for r in ref), "mismatch_count": int(other), "arms": list(methods),
        "mismatches": [d for r in ref for d in r["t1_mismatches"]][:SHOW], "status": "PASS" if ref and other == 0 else "FAIL",
        "criterion": "the turn-1 tokens of every arm == the turn-1 tokens the first run (README 59) recorded for the dialogue"}
    bad = [d for d in dialogs if len({tuple(rows[(m, d, 1)]["generated_token_ids"]) for m in methods}) != 1]
    gates["turn1_tokens_identical_all_arms"] = {"dialogues": len(dialogs), "arms": list(methods), "mismatch_count": len(bad),
                                                "mismatches": bad[:SHOW], "status": "PASS" if not bad else "FAIL"}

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
