#!/usr/bin/env python3
"""Gates of the Qwen3-VL-8B x MT-GQA S-1280 run (docs/qwen3_mtgqa_res1280_contract.md, section 5).
This file is scripts/285_validate_qwen3_mt_gqa_res.py reading scripts/298 instead of scripts/284, with gate 0's
token-count rule of the fixed-pixel setting applied to S-1280.  Gate 6 (S-low only) is not taken.

  tests --out results/qwen3_mtgqa_res_<TAG>/gates      existing suites, both environments: no new failure (once per chain)
  gate  --run runs/qwen3_mtgqa_res_<setting>_<TAG> --phase gate|dev     the per-request gates of one setting
  admit --run <run> --tests results/qwen3_mtgqa_res_<TAG>/gates/tests.json
                                                         PASS iff tests, gate (4 images) and dev (40 images) are PASS for this freeze

Exit status 0 = PASS, 3 = FAIL.  A recorded result is not judged again.  Nothing here loads a model.
A failing gate is recorded with its mismatches; that setting's main phase is not started.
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


def load_script(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


Q = load_script("_qwen3_res1280_eval", "298_eval_qwen3_mt_gqa_res1280.py")
G = load_script("_qwen3_res_gpu_copy_gates", "278_validate_gpu_copy.py")        # run_suite: both environments, the timing-dependent test rule
# The baseline of failing tests is the one recorded on 2026-12-11 (README 65-70): the GLM-4.6V run directories that one test reads
# were deleted that day, after docs/qwen3_mtgqa_baseline_failures.json (2026-12-07) was written.
G.BASELINE = ROOT / "docs/final_ws_baseline_failures.json"
E = Q.E
RECOMP, FULL, HYPER, OURS = Q.RECOMP, Q.FULL, Q.HYPER, Q.OURS
SHOW = 20
MAIN, WS = Q.MAIN, Q.WS


def utc():
    return E.utc()


def write(path, doc):
    E.atomic_json(path, doc)
    print(json.dumps({k: doc[k] for k in ("status", "failed") if k in doc}, ensure_ascii=False))
    return doc


# -------------------------------------------------------------------- tests
def stage_tests(out):
    suites = [G.run_suite(G.PY_RUN), G.run_suite(G.PY_CROSS)]
    ok = all(s["status"] == "PASS" for s in suites)
    return write(out / "tests.json", {
        "gate": "existing_tests_no_new_failure", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [f for s in suites for f in s["new_failures"]], "written_at_utc": utc(),
        "source_sha256": {p: E.sha(ROOT / p) for p in Q.SOURCES},
        "baseline": str(G.BASELINE.relative_to(ROOT)), "baseline_sha256": E.sha(G.BASELINE),
        "criterion": "python -m unittest discover -s tests in both environments (transformers 4.57.6 and 5.13.1): no failing test other "
                     "than the ones listed in docs/final_ws_baseline_failures.json (the failures recorded on 2026-12-11, before any file of this run existed). "
                     "The existing test that compares the read-call counts of two asynchronous HyperInfer requests "
                     "(test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same, kv_prefetch='async') depends on timing: its "
                     "failure is recorded, not counted, if the failing assertion is that comparison with equal read bytes (the rule of "
                     "docs/gpu_copy_contract.md, section 5, gate e)"})


# -------------------------------------------------------------------- gates
def phase_rows(run, phase):
    rows, commits = {}, {}
    for cp in sorted((run / phase / "images").glob("*/COMMITTED.json")):
        commits[cp.parent.name] = json.loads(cp.read_text())
        for r in E.read_jsonl(cp.parent / "raw.jsonl.gz"):
            rows[(r["method"], r["dialog_id"], r["turn"])] = r
    return rows, commits


def kv_bytes(r):
    return sum(v["bytes"] for k, v in (r.get("io_per_kind") or {}).items() if k in ("k", "v"))


def compare(rows, keys, a, b, fields=(), digest=False, kv=False):
    """Requests of arm a against the same requests of arm b: generated tokens and history (+ fields)."""
    bad = []
    for d, t in keys:
        ra, rb = rows[(a, d, t)], rows[(b, d, t)]
        diff = []
        if ra["generated_token_ids"] != rb["generated_token_ids"]:
            diff.append("tokens")
        if ra["history"] != rb["history"]:
            diff.append("history")
        diff += [f for f in fields if ra.get(f) != rb.get(f)]
        if digest and ra.get("selection_digest") != rb.get("selection_digest"):
            diff.append("selection")
        if kv and kv_bytes(ra) != kv_bytes(rb):
            diff.append("kv_bytes")
        if diff:
            bad.append({"dialog_id": d, "turn": t, "differs": diff})
    return {"a": a, "b": b, "compared": ["tokens", "history"] + list(fields) + (["selection"] if digest else []) + (["kv_bytes"] if kv else []),
            "requests": len(keys), "mismatch_count": len(bad), "mismatches": bad[:SHOW], "status": "PASS" if keys and not bad else "FAIL"}


def reference_tokens(images):
    """(method, dialogue, turn) -> tokens of the earlier records: ReComp / FullLoad of README 59, HyperInfer / Ours of README 60."""
    out = {}
    for ref, methods in ((Q.REF_RUN, (RECOMP, FULL)), (Q.REF2_RUN, (HYPER, OURS))):
        for img in images:
            for r in E.read_jsonl(ref / "main" / "images" / img / "raw.jsonl.gz"):
                if r["method"] in methods:
                    out[(r["method"], r["dialog_id"], r["turn"])] = list(r["generated_token_ids"])
    return out


def judge(run, phase):
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    config["_file_sha256"] = E.sha(run / "config.json")
    manifest = json.loads((run / "manifest.json").read_text())
    if not (run / f"{phase}_complete.json").exists():
        raise SystemExit(f"{phase} is not complete")
    rows, commits = phase_rows(run, phase)
    arms = config["methods"]["arms"]
    methods = config["phases"][phase]["methods"]
    dialogs = manifest["phase_dialogue_ids"][phase]
    if len(rows) != manifest["expected_requests"][phase] or sorted(commits) != sorted(manifest["phase_images"][phase]):
        raise SystemExit("row set differs from the manifest")
    follow = [(d, t) for d in dialogs for t in (2, 3)]
    every = [(d, t) for d in dialogs for t in (1, 2, 3)]
    setting = config["setting"]
    gates = {}

    # ---- 0: every arm ran in its configuration and in this setting
    bad, uploads = [], {}
    lo, hi = setting["min_pixels"] // 1024, setting["max_pixels"] // 1024
    for img, c in commits.items():
        n = c["N_image"]
        if setting["key"] == "slow" and not lo <= n <= hi:
            bad.append({"image": img, "differs": ["visual tokens outside the pixel range"], "N_image": n})
        if setting["key"] == "s1280" and not hi <= n <= hi * 1.08:        # both sides are rounded up to a multiple of 32 pixels
            bad.append({"image": img, "differs": ["visual tokens not right above max_pixels / 1024"], "N_image": n})
    for arm in methods:
        s = arms[arm]
        if s["family"] == "recomp":
            continue
        moves = s["gpu_copy"] == WS and s["family"] != "impress" and s["kv_prefetch"] != "off"
        total = 0
        for d, t in follow:
            r = rows[(arm, d, t)]
            g = r.get("gpu_copy_stats") or {}
            why = []
            if r.get("gpu_copy") != s["gpu_copy"] or g.get("mode") != (WS if moves else MAIN):
                why.append("copy rule")
            if moves:
                total += int(g.get("uploads", 0))
                if g.get("retired") != g.get("uploads") or bool(g.get("debug_nan")) != bool(s["nan"]):
                    why.append("uploads released / debug flag")
                if s["family"] == "hyperinfer":
                    layers = r["hyperinfer_layers"]
                    if g.get("uploads") != sum(layers["k_done"]) + sum(layers["v_done"]) or g.get("upload_bytes") != r["hyperinfer"]["prefetched_bytes"]:
                        why.append("uploads are the prefetched chunks")
                elif g.get("uploads") != r["read_calls"] or g.get("upload_bytes") != r["ssd_read_bytes"] or r["ssd_read_bytes"] <= 0:
                    why.append("uploads cover every read")
            elif g.get("uploads"):
                why.append("upload in a request without a worker copy")
            if s["family"] == "ours" and (r.get("readahead") != "layer_stream" or bool(r.get("async_read")) == bool(s["sync"])):
                why.append("ours read mode")
            if s["family"] in ("hyperinfer", "impress") and (r.get("probe_unit") != "kv_head" or r.get("kv_prefetch") != s["kv_prefetch"]
                                                             or r.get("selector_impl") != s["impl"]):
                why.append("hyperinfer rule")
            if why:
                bad.append({"arm": arm, "dialog_id": d, "turn": t, "differs": why})
        if moves:
            uploads[arm] = total
            if total <= 0:
                bad.append({"arm": arm, "differs": ["no upload in the phase"]})
    gates["0_every_arm_ran_in_its_configuration"] = {
        "requests": len(follow) * (len(methods) - 1), "images": len(commits), "uploads_per_arm": uploads, "mismatch_count": len(bad),
        "mismatches": bad[:SHOW], "status": "PASS" if follow and not bad else "FAIL",
        "criterion": "every image's visual-token count is the setting's; worker-copy arms: mode worker_stream, every uploaded tensor released; "
                     "FullLoad / Ours: uploads == read calls and upload bytes == read bytes; HyperInfer: uploads == prefetched chunk reads "
                     "and upload bytes == prefetched bytes; IMPRESS, prefetch-off and the synchronous Ours arm: no upload; Ours arms: "
                     "one range per layer; HyperInfer / IMPRESS arms: KV-head probe unit"}

    # ---- 1: stores
    stores = [(img, kind, info) for img, c in commits.items() for kind, info in c["stores"].items()]
    bad = [[img, kind] for img, kind, info in stores if not info["readback_bit_equal_to_forward"]]
    gates["1_store_read_back_from_ssd_equals_the_turn1_forward_kv"] = {
        "stores": len(stores), "mismatch_count": len(bad), "mismatches": bad[:SHOW], "status": "PASS" if stores and not bad else "FAIL",
        "criterion": "every store (FullLoad / HyperInfer's layout / Ours) read back from disk and assembled == the prefix K/V (and, for "
                     "HyperInfer's layout, the probe keys and the prefix-row trailer) of the turn-1 forward that produced it, bit for bit"}

    # ---- 2: Ours
    packed = [(img, c["stores"]["packed"]) for img, c in commits.items()]
    bad = [img for img, s in packed if s["k_keep"] != s["k_expected"] or not s["k_per_layer_uniform"]]
    gates["2a_ours_k_is_ceil_quarter_in_every_layer"] = {"images": len(packed), "mismatch_count": len(bad), "mismatches": bad[:SHOW],
                                                         "status": "PASS" if packed and not bad else "FAIL"}
    bad = [img for img, c in commits.items() if c["ours_rows_equal_fullload_store"] is not True]
    gates["2b_ours_rows_equal_fullload_store_rows"] = {"images": len(commits), "mismatch_count": len(bad), "mismatches": bad[:SHOW],
                                                       "status": "PASS" if not bad else "FAIL",
                                                       "criterion": "the packed file's K/V rows == the FullLoad store's rows of the same tokens (files compared)"}
    checks = [(img, c["ours_question_independent"]) for img, c in commits.items() if c["ours_question_independent"]]
    bad = [img for img, q in checks if not q["same_selection"]]
    gates["2c_ours_selection_independent_of_question"] = {
        "images_checked": len(checks), "with_a_different_question": sum(bool(q["question_differs"]) for _, q in checks),
        "same_importance_bits": sum(bool(q["same_importance_bits"]) for _, q in checks), "mismatch_count": len(bad), "mismatches": bad[:SHOW],
        "status": "PASS" if checks and not bad else "FAIL",
        "criterion": "the selection computed from the turn-1 forward of the image's second dialogue == the stored selection"}
    gates["2d_ours_sync_equals_async"] = compare(rows, every, Q.OURS_SYNC, OURS, fields=("ssd_read_bytes", "read_calls", "k_keep", "cache_rows"))
    gates["2e_ours_repeat"] = compare(rows, every, Q.OURS_REPEAT, OURS, fields=("ssd_read_bytes", "read_calls"))

    # ---- 3: HyperInfer
    gates["3a_hyperinfer_keep100_equals_fullload_loader_same_store"] = compare(rows, every, Q.HYPER_KEEP100, Q.FULL_OFFICIAL, kv=True)
    gates["3b_hyperinfer_prefetch_off_equals_impress"] = compare(rows, every, Q.HYPER_OFF, Q.IMPRESS, digest=True,
                                                                 fields=("ssd_read_bytes", "read_calls", "layer_sim", "layer_k_chunks"))
    gates["3c_hyperinfer_output_equals_impress"] = compare(rows, every, HYPER, Q.IMPRESS, digest=True, fields=("layer_sim",))
    late = jobs = after = 0
    for m in (HYPER, Q.HYPER_REPEAT, Q.HYPER_NAN, Q.HYPER_KEEP100):
        for d, t in follow:
            h = rows[(m, d, t)]["hyperinfer"]
            late += h["late_starts"]
            jobs += h["jobs"]
            after += h["reads_done_after_stop"]
    gates["3d_hyperinfer_no_read_starts_after_the_stop"] = {
        "jobs": int(jobs), "reads_started_after_stop": int(late), "reads_in_flight_at_stop_that_finished_after": int(after),
        "status": "PASS" if jobs and late == 0 and after <= jobs else "FAIL",
        "criterion": "no chunk read has a start decision later than the stop of its layer; at most the one read in flight ends after it"}
    gates["3e_hyperinfer_repeat"] = compare(rows, every, Q.HYPER_REPEAT, HYPER, digest=True)

    # ---- 4: nothing unread or not yet copied is used (NaN injection)
    def flagged(arm):
        return [[d, t] for d, t in follow if not (rows[(arm, d, t)].get("gpu_copy_stats") or {}).get("debug_nan")]

    nan = compare(rows, every, Q.FULL_NAN, FULL, fields=("ssd_read_bytes", "read_calls"))
    left = [[d, t] for d, t in follow if (rows[(Q.FULL_NAN, d, t)].get("gpu_copy_stats") or {}).get("non_finite_cache_rows_after_request") != []]
    off = flagged(Q.FULL_NAN)
    gates["4a_fullload_nan_before_copy"] = dict(
        nan, uploads_not_nan_filled=len(off), requests_with_non_finite_cache_rows=len(left), examples=(off + left)[:SHOW],
        status="PASS" if nan["status"] == "PASS" and not off and not left else "FAIL",
        criterion="every uploaded GPU tensor holds NaN (the fill is waited for) before its copy is queued and the host arena holds NaN before "
                  "the request: tokens == the normal FullLoad request; no non-finite value in the visual rows of the cache after the request")
    nan = compare(rows, every, Q.OURS_NAN, OURS, fields=("ssd_read_bytes", "read_calls"))
    guards = [rows[(Q.OURS_NAN, d, t)]["unread_guard"] for d, t in follow]
    layers = len(rows[(HYPER, follow[0][0], follow[0][1])]["layer_sim"])
    early = sum(len(g["layers_used_before_read"]) for g in guards)
    nonfinite = sum(bool(g["non_finite_layers"]) for g in guards)
    held = sum(g["layers_whose_later_layers_still_held_nan"] == g["layers_with_later_layers"] == layers - 1 for g in guards)
    off = flagged(Q.OURS_NAN)
    gates["4b_ours_nan_before_read_and_copy"] = dict(
        nan, requests_checked=len(guards), uploads_not_nan_filled=len(off), layers_used_before_their_read=int(early),
        requests_with_non_finite_attention=int(nonfinite), requests_where_every_later_layer_still_held_nan=int(held),
        status="PASS" if nan["status"] == "PASS" and guards and not off and early == 0 and nonfinite == 0 and held == len(guards) else "FAIL",
        criterion="the host buffer, every visual GPU row and every uploaded tensor hold NaN until read / written / copied; at each layer's "
                  "first attention call that layer's rows are finite, the output is finite and the rows of all later layers are still "
                  "NaN; tokens == the normal Ours request")
    nan = compare(rows, every, Q.HYPER_NAN, HYPER, digest=True)
    guards = [rows[(Q.HYPER_NAN, d, t)]["unread_guard"] for d, t in follow]
    used = sum(g["unread_rows_used"] for g in guards)
    nonfinite = sum(bool(g["non_finite_layers"]) for g in guards)
    left = sum(g["unread_rows_left_nan"] > 0 for g in guards)
    off = flagged(Q.HYPER_NAN)
    gates["4c_hyperinfer_nan_before_read_and_copy"] = dict(
        nan, requests_checked=len(guards), uploads_not_nan_filled=len(off), unread_rows_used=int(used),
        requests_with_non_finite_attention=int(nonfinite), requests_where_unread_rows_held_nan=int(left),
        status="PASS" if nan["status"] == "PASS" and guards and not off and used == 0 and nonfinite == 0 and left > 0 else "FAIL",
        criterion="every visual row is NaN until it is read and every uploaded tensor is NaN until its copy ran; no unmasked NaN row "
                  "reached an attention call, every attention output is finite, tokens and per-layer selection == the normal HyperInfer "
                  "request; rows that were never read did hold NaN in at least one request")

    # ---- 5: turn 1
    four = config["methods"]["main"]
    bad4 = [d for d in dialogs if len({tuple(rows[(m, d, 1)]["generated_token_ids"]) for m in four}) != 1]
    bad_all = [d for d in dialogs if len({tuple(rows[(m, d, 1)]["generated_token_ids"]) for m in methods}) != 1]
    gates["5_turn1_tokens_identical_in_the_four_methods"] = {
        "dialogues": len(dialogs), "mismatch_count": len(bad4), "mismatches": bad4[:SHOW],
        "dialogues_where_any_of_the_phase_arms_differs": len(bad_all), "arms": len(methods),
        "status": "PASS" if dialogs and not bad4 and not bad_all else "FAIL",
        "criterion": "the turn-1 tokens of ReComp, FullLoad, HyperInfer and Ours are the same in every dialogue (and those of the gate arms)"}

    # ---- 6: S-low only -- the pilot's tokens == the earlier records
    if config["reference_runs"]["compared"]:
        ref = reference_tokens(sorted(commits))
        per, total_bad = {}, 0
        for m in four:
            bad = [[d, t] for d, t in every if rows[(m, d, t)]["generated_token_ids"] != ref.get((m, d, t))]
            per[m] = {"reference": Q.REFERENCE_OF[m], "requests": len(every), "mismatch_count": len(bad),
                      "mismatch_by_turn": {str(t): sum(1 for _, x in bad if x == t) for t in (1, 2, 3)}, "mismatches": bad[:SHOW]}
            total_bad += len(bad)
        gates["6_slow_tokens_equal_the_existing_records"] = {
            "methods": per, "requests": len(every) * len(four), "mismatch_count": total_bad, "status": "PASS" if every and not total_bad else "FAIL",
            "criterion": "generated tokens of every request (turns 1-3) == the record of the same image, dialogue and turn: ReComp and "
                         "FullLoad of README 59 (runs/qwen3_mtgqa_20261207T114138Z), HyperInfer and Ours of README 60 "
                         "(runs/qwen3_mtgqa_v2_20261207T155319Z)"}

    recorded = {"gpu_copy_prepare_ms_over_20": {a: sum((rows[(a, d, t)].get("gpu_copy_prepare_ms") or 0.0) > 20.0 for d, t in follow)
                                                for a in methods if a != RECOMP},
                "peak_gpu_allocated_bytes": max(c["peak_gpu_allocated_bytes"] for c in commits.values()),
                "peak_gpu_reserved_bytes": max(c["peak_gpu_reserved_bytes"] for c in commits.values())}
    if config["reference_runs"]["compared"]:
        refs = [c["reference"] for c in commits.values()]
        recorded["packed_store_equals_readme59_store_images"] = sum(bool(r["packed_sha256_same"] and r["packed_selection_same"]) for r in refs)
    failed = [k for k, g in gates.items() if g["status"] == "FAIL"]
    return write(run / "gates" / f"{phase}.json", {
        "status": "PASS" if not failed else "FAIL", "phase": phase, "setting": setting["label"], "requests": len(rows), "images": len(commits),
        "dialogues": len(dialogs), "gates": gates, "failed": failed, "recorded": recorded, "config_sha256": config["_file_sha256"],
        "contract_sha256": config["contract_sha256"], "written_at_utc": utc()})


def stage_admit(run, tests_path):
    run = Path(run)
    config = json.loads((run / "config.json").read_text())
    file_sha = E.sha(run / "config.json")
    steps = {}
    tests = json.loads(Path(tests_path).read_text()) if Path(tests_path).exists() else None
    if tests is None:
        steps["tests"] = "MISSING"
    else:
        steps["tests"] = tests["status"] if tests["source_sha256"] == config["source_sha256"] else "OTHER_SOURCES"
    for name in ("gate", "dev"):
        path = run / "gates" / f"{name}.json"
        if not path.exists():
            steps[name] = "MISSING"
            continue
        doc = json.loads(path.read_text())
        steps[name] = doc["status"] if doc["config_sha256"] == file_sha else "OTHER_FREEZE"
    failed = [k for k, v in steps.items() if v != "PASS"]
    return write(run / "gates" / "admission.json", {
        "status": "PASS" if not failed else "FAIL", "setting": config["setting"]["label"], "steps": steps, "failed": failed,
        "tests_file": str(tests_path), "config_sha256": file_sha, "written_at_utc": utc(),
        "rule": "this setting's main phase starts only if the existing tests, its gate phase (4 images) and its DEV phase (40 images) are PASS"})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tests")
    t.add_argument("--out", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--run", required=True)
    g.add_argument("--phase", required=True, choices=("gate", "dev"))
    a_ = sub.add_parser("admit")
    a_.add_argument("--run", required=True)
    a_.add_argument("--tests", required=True)
    a = ap.parse_args()
    absolute = lambda p: (ROOT / p if not Path(p).is_absolute() else Path(p)).resolve()      # noqa: E731
    if a.cmd == "tests":
        out = absolute(a.out)
        path = out / "tests.json"
    else:
        run = absolute(a.run)
        path = run / "gates" / ("admission.json" if a.cmd == "admit" else f"{a.phase}.json")
    if path.exists():
        doc = json.loads(path.read_text())
        print(json.dumps({"status": doc["status"], "recorded": True}))
    elif a.cmd == "tests":
        doc = stage_tests(out)
    elif a.cmd == "admit":
        doc = stage_admit(run, absolute(a.tests))
    else:
        doc = judge(run, a.phase)
    sys.exit(0 if doc["status"] == "PASS" else 3)


if __name__ == "__main__":
    main()
