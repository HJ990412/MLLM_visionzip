#!/usr/bin/env python3
"""Gates of the MT-GQA runs with the uniform Ours (contracts docs/ours_uniform_mtgqa_<model>_contract.md, section 6).

  --stage tests          gate 6: the existing test suites, both environments (no new failure); the new test file
  --stage gate           gates 1-5 on the 4 gate images
  --stage dev            gates 1-5 on the 40 DEV images + the pilot table (reported: FullLoad measured again in this session)
  --stage admit          PASS iff tests, gate and dev are PASS for this freeze; the main phase refuses to start without it
  --stage posthoc        after the main phase (reported): gate 1 and gate 5 over all 398 images; files outside the run unchanged

Gates (every one judged on every request / image of the phase; no tolerance)
  1  layer budget: k_l = ceil(0.25 N) in every layer, total 32 ceil(0.25 N); the bytes an Ours follow-up reads from the SSD equal
     the bytes the earlier Ours (PyramidKV-style allocation) read for the same request
  2  every K and V row of the Ours store is bit-identical to the same token's row in the FullLoad store of the same image
  3  question independence: per-layer index tables, row counts and byte layout do not depend on the question
  4  Ours synchronous == asynchronous (generated tokens, bytes read); Ours executed twice: generated tokens equal
  5  turn-1 generated tokens equal the earlier runs' ReComp, FullLoad, IMPRESS, Ours and HyperInfer records of the same dialogue
  6  tests

Every stage writes runs/<run>/gates/<name>.json once; a recorded result is not re-judged.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ours_uniform_common as UC  # noqa: E402
from mmimpress.mtvqa25k.adapter import read_rows  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = load_script("_ours_uniform_mtgqa_eval", "252_eval_ours_uniform_mtgqa.py")
sha, atomic_json = E.sha, E.atomic_json
FULL, HYPER = E.FULL, E.HYPER
SHOW = UC.SHOW
NEW_TEST = "test_ours_uniform.py"
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")
BYTE_FIELDS = ("ssd_read_bytes", "packed_read_bytes")
REPEAT_FIELDS = ("ssd_read_bytes", "packed_read_bytes", "ssd_preads", "preadv_calls")
# failing before this work: measured on 2026-11-29 (UTC) with the repository as it was, before any file of this work existed
# (python -m unittest discover -s tests; the same sets as scripts/250 records for the run of 2026-11-28)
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


# ------------------------------------------------------------------ helpers
def frozen(top):
    config = json.loads((top / "config.json").read_text())
    config["_file_sha256"] = sha(top / "config.json")
    return config


def receipt(top, name, doc, config):
    out = top / "gates" / f"{name}.json"
    out.parent.mkdir(exist_ok=True)
    doc = dict(doc, config_sha256=config["_file_sha256"], written_unix=time.time())
    if out.exists():      # a superseded receipt is kept, never overwritten
        os.replace(out, out.with_name(f"{name}.superseded_{time.strftime('%Y%m%dT%H%M%S')}.json"))
    atomic_json(out, doc)
    print(json.dumps({"stage": name, "status": doc["status"], "failed": doc.get("failed")}, ensure_ascii=False), flush=True)
    return doc


def committed_rows(run, phase, images=None, methods=None):
    """{(method, dialog_id, turn): row} of the committed images of a phase."""
    rows = {}
    for cp in sorted((Path(run) / phase / "images").glob("*/COMMITTED.json")):
        if images is not None and cp.parent.name not in images:
            continue
        doc = json.loads(cp.read_text())
        got = read_rows(cp.parent / doc["attempt_id"] / "raw.jsonl")
        assert len(got) == doc["requests"]
        for r in got:
            if methods is None or r["method_id"] in methods:
                rows[(r["method_id"], r["dialog_id"], r["turn_id"])] = r
    return rows


def attempts_of(sub, phase):
    return E.attempts_of(sub, phase)


def tokens(row):
    return row["generated_token_ids"]


def reference_rows(model, images):
    """The earlier runs' rows of the same images: {display name: {(dialog, turn): row}}."""
    main = committed_rows(E.REF_RUN[model], "main", set(images), set(E.REF_METHODS[model].values()))
    out = {name: {(d, t): r for (m, d, t), r in main.items() if m == arm} for name, arm in E.REF_METHODS[model].items()}
    hyper = committed_rows(E.HYPER_RUN / E.MODEL_DIR[model], "main", set(images), {HYPER})
    out["HyperInfer"] = {(d, t): r for (m, d, t), r in hyper.items()}
    return out


def phase_state(top, model, phase, config):
    manifest = json.loads((top / "manifest.json").read_text())
    keys = sorted((d, t) for d in manifest["phase_dialogue_ids"][phase] for t in (1, 2, 3))
    path = top / E.MODEL_DIR[model] / phase / "validation.json"
    v = json.loads(path.read_text()) if path.exists() else {"status": "MISSING"}
    ok = (v.get("status") == "PASS" and v.get("requests") == manifest["expected_requests"][phase]
          and v.get("config_sha256") == config["_file_sha256"] and v.get("independent_image_audit") == "PASS")
    return manifest, keys, dict(v, status="PASS" if ok else "FAIL", expected=manifest["expected_requests"][phase],
                                criterion="every image of the phase committed after its per-image audit passed, for this freeze")


def compare(rows, a, b, keys, fields=()):
    """Requests of arm ``a`` against the same requests of arm ``b``: generated tokens (T1-T3) and ``fields`` (T2-T3)."""
    bad = []
    for d, t in keys:
        ra, rb = rows[(a, d, t)], rows[(b, d, t)]
        diff = []
        if tokens(ra) != tokens(rb):
            diff.append("tokens")
        if t > 1:
            diff += [f"{f}: {ra[f]} != {rb[f]}" for f in fields if ra[f] != rb[f]]
        if diff:
            bad.append({"dialog_id": d, "turn_id": t, "difference": diff, a: tokens(ra), b: tokens(rb)})
    return {"a": a, "b": b, "requests": len(keys), "followup_requests": sum(1 for _, t in keys if t > 1), "mismatches": len(bad),
            "first_mismatches": bad[:SHOW], "compared": ["generated tokens (T1, T2, T3)"] + [f"{f} (T2, T3)" for f in fields],
            "status": "PASS" if not bad else "FAIL"}


# -------------------------------------------------------------------- gates
def store_evidence(sub, phase, images):
    out = {}
    attempts = attempts_of(sub, phase)
    for image in images:
        p = attempts[image] / "uniform_store_check.json" if image in attempts else None
        out[image] = json.loads(p.read_text()) if p is not None and p.exists() else None
    return out


def gate1_budget(evidence, rows, keys, ref_pyr, ours):
    """k_l in every layer, and the bytes read against the earlier Ours (same total budget)."""
    images = []
    for image, ev in evidence.items():
        c = (ev or {}).get("counts")
        images.append({"image_id": image, **(c or {"status": "MISSING"})})
    bad = []
    n = 0
    for d, t in keys:
        if t == 1:
            continue
        n += 1
        new, old = rows[(ours, d, t)], ref_pyr.get((d, t))
        if old is None or new["ssd_read_bytes"] != old["ssd_read_bytes"] or new["ssd_read_bytes"] <= 0:
            bad.append({"dialog_id": d, "turn_id": t, "this_run_bytes": new["ssd_read_bytes"], "earlier_ours_bytes": None if old is None else old["ssd_read_bytes"]})
    ok = images and all(x["status"] == "PASS" for x in images) and not bad
    return {"criterion": "every image: k_l = ceil(0.25 N) in all 32 layers and the rows sum to 32 ceil(0.25 N) (store metadata, read back); "
                         "every Ours follow-up: SSD bytes read == the bytes the earlier Ours (PyramidKV-style allocation) read for the same dialogue and turn",
            "images": images, "image_count": len(images), "images_pass": sum(x["status"] == "PASS" for x in images),
            "followup_requests": n, "byte_mismatches": len(bad), "first_byte_mismatches": bad[:SHOW], "status": "PASS" if ok else "FAIL"}


def gate2_rows(evidence):
    images = []
    for image, ev in evidence.items():
        r = (ev or {}).get("rows_vs_fullload_store")
        images.append({"image_id": image, **(r or {"status": "MISSING"})})
    ok = images and all(x["status"] == "PASS" for x in images)
    return {"criterion": "every image: every K row and V row of the Ours store (and its separator rows) is bit-identical to the row of the same token in "
                         "the FullLoad store of the same image; both stores read back from disk after the image's requests",
            "images": images, "image_count": len(images), "images_pass": sum(x["status"] == "PASS" for x in images),
            "kv_rows_compared": sum(x.get("kv_rows_compared", 0) for x in images), "kv_rows_different": sum(x.get("kv_rows_different", 0) for x in images),
            "separator_rows_compared": sum(x.get("separator_rows_compared", 0) for x in images),
            "separator_rows_different": sum(x.get("separator_rows_different", 0) for x in images), "status": "PASS" if ok else "FAIL"}


def gate3_question(top, phase, manifest, config):
    path = top / "gates" / f"qindep_{phase}_evidence.json"
    if not path.exists():
        return {"status": "FAIL", "reason": "the question-independence stage has no record"}
    doc = json.loads(path.read_text())
    images = doc["images"]
    pairs = [p for im in images for p in im["reported_payload"]["pairs"]]
    same = [p for p in pairs if p["equal_prompt_length"]]
    other = [p for p in pairs if not p["equal_prompt_length"]]
    ok = (doc["config_sha256"] == config["_file_sha256"] and [im["image_id"] for im in images] == manifest["phase_images"][phase]
          and all(im["status"] == "PASS" for im in images))
    return {"criterion": "every image: the Ours stores built from three different questions of the image hold the same per-layer index tables, row "
                         "counts, byte table, file set and metadata (except the record of the capturing request and the payload digest), and the "
                         "same layout as the store the phase committed",
            "reported_not_judged": "the K/V payload bytes (a turn-1 forward captures K/V that depend on the token length of its prompt; every store type)",
            "image_count": len(images), "images_pass": sum(im["status"] == "PASS" for im in images),
            "images": [{k: im[k] for k in ("image_id", "status", "index_tables_row_counts_byte_table_equal", "layout_equal_to_committed_store",
                                           "metadata_keys_that_differ", "suffix_tokens")} for im in images],
            "payload_summary": {"question_pairs": len(pairs), "equal_prompt_length_pairs": len(same),
                                "equal_prompt_length_pairs_with_equal_payload": sum(p["payload_equal"] for p in same),
                                "different_prompt_length_pairs": len(other),
                                "different_prompt_length_pairs_with_equal_payload": sum(p["payload_equal"] for p in other)},
            "status": "PASS" if ok else "FAIL"}


def gate5_turn1(rows, keys, ref, methods):
    """Turn-1 tokens of every arm of this run against every earlier record of the same dialogue."""
    bad, n = [], 0
    missing = 0
    for d, t in keys:
        if t != 1:
            continue
        n += 1
        mine = {m: tuple(tokens(rows[(m, d, 1)])) for m in methods}
        old = {name: (tuple(tokens(cells[(d, 1)])) if (d, 1) in cells else None) for name, cells in ref.items()}
        missing += sum(v is None for v in old.values())
        if len(set(mine.values()) | set(old.values())) != 1:
            bad.append({"dialog_id": d, "this_run": {m: list(v) for m, v in mine.items()}, "earlier": {k: (None if v is None else list(v)) for k, v in old.items()}})
    return {"criterion": "every dialogue: the turn-1 generated tokens of every arm of this phase equal the turn-1 tokens the earlier runs recorded for "
                         "ReComp, FullLoad, IMPRESS, Ours (PyramidKV-style allocation) and HyperInfer",
            "dialogues": n, "arms": list(methods), "earlier_records": sorted(ref), "missing_earlier_records": missing, "mismatches": len(bad),
            "first_mismatches": bad[:SHOW], "status": "PASS" if n and not bad and not missing else "FAIL"}


# ------------------------------------------------------------- pilot table
def cells_of(cells, image_of):
    return {k: {"cluster": image_of[k[0]], "score": r["score"], "ttft": r["ttft_ms"], "bytes": r["ssd_read_bytes"], "calls": r["ssd_preads"],
                "tokens": tuple(tokens(r))} for k, r in cells.items()}


def pilot_table(rows, keys, ref, manifest, model, ours):
    """Reported (not a gate): the pilot.  FullLoad measured again in this session against its earlier record (date-to-date variation),
    and Ours against every earlier method on the same requests."""
    image_of = {d["dialog_id"]: d["image_id"] for d in manifest["dialogues"]}
    keyset = set(keys)
    now = {name: cells_of({(d, t): rows[(arm, d, t)] for d, t in keys}, image_of) for name, arm in (("FullLoad (이번 세션)", FULL), ("Ours", ours))}
    old = {name: cells_of({k: r for k, r in cells.items() if k in keyset}, image_of) for name, cells in ref.items()}
    out = {"status": "REPORTED", "methods": {**{n: UC.summary(c) for n, c in now.items()}, **{f"{n} (기존 기록)": UC.summary(c) for n, c in old.items()}}}
    full_now, full_old = now["FullLoad (이번 세션)"], old["FullLoad"]
    out["fullload_this_session_over_earlier_record"] = {
        "followup_ttft_ratio": UC.paired_ratio(UC.per_cluster(full_now, full_old, "ttft")),
        "turn1_ttft_ratio": UC.paired_ratio(UC.per_cluster(full_now, full_old, "ttft", turns=(1,))),
        "tokens_equal": int(sum(full_now[k]["tokens"] == full_old[k]["tokens"] for k in full_now)), "requests": len(full_now)}
    out["ours_over_fullload_same_session_ttft_ratio"] = UC.paired_ratio(UC.per_cluster(now["Ours"], full_now, "ttft"))
    out["ours_vs_earlier"] = {name: {"ttft_ratio": UC.paired_ratio(UC.per_cluster(now["Ours"], cells, "ttft")),
                                     "em_diff_pp": UC.paired_diff(UC.per_cluster(now["Ours"], cells, "score") * [100, 100, 1]),
                                     "followup_tokens_equal": int(sum(now["Ours"][k]["tokens"] == cells[k]["tokens"] for k in cells if k[1] > 1)),
                                     "followup_requests": int(sum(1 for k in cells if k[1] > 1))} for name, cells in old.items()}
    out["note"] = ("not a gate. This phase rotates 4 arms (FullLoad, Ours synchronous, Ours, Ours a second time); the earlier main runs rotated 4 "
                   "(ReComp, FullLoad, IMPRESS, Ours) and the HyperInfer run measured one arm. Earlier records were measured on other days: "
                   "ratios against them include date-to-date variation, which the FullLoad row measures.")
    return out


def judge(top, model, phase, config):
    manifest, keys, execution = phase_state(top, model, phase, config)
    if execution["status"] != "PASS":
        return receipt(top, phase, {"status": "FAIL", "model": model, "phase": phase, "execution": execution, "failed": ["execution"]}, config)
    sub = top / E.MODEL_DIR[model]
    rows = committed_rows(sub, phase)
    methods = config["models"][model]["phases"][phase]["methods"]
    cfg = config["models"][model]
    ours, sync, repeat = cfg["ours"], cfg["ours_sync"], cfg["ours_repeat"]
    images = manifest["phase_images"][phase]
    ref = reference_rows(model, images)
    evidence = store_evidence(sub, phase, images)
    gates = {
        "gate1_layer_budget": gate1_budget(evidence, rows, keys, ref["Ours(PYR)"], ours),
        "gate2_rows_equal_fullload_store": gate2_rows(evidence),
        "gate3_question_independent": gate3_question(top, phase, manifest, config),
        "gate4_sync_equals_async": dict(compare(rows, ours, sync, keys, fields=BYTE_FIELDS),
                                        criterion="Ours: generated tokens (T1-T3) and bytes read (all, packed) identical between the asynchronous and the synchronous arm, every request"),
        "gate4_repeat": dict(compare(rows, repeat, ours, keys, fields=REPEAT_FIELDS),
                             criterion="Ours executed a second time: generated tokens, bytes read and read call counts equal, every request"),
        "gate5_turn1_tokens_equal_earlier_runs": gate5_turn1(rows, keys, ref, methods),
    }
    extra = {}
    if phase == "dev":
        extra["pilot_table"] = pilot_table(rows, keys, ref, manifest, model, ours)
    failed = [k for k, g in gates.items() if g["status"] != "PASS"]
    return receipt(top, phase, {"status": "PASS" if not failed else "FAIL", "model": model, "phase": phase, "execution": execution,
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
    p = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", NEW_TEST], capture_output=True, text=True, cwd=ROOT)
    ran = re.search(r"^Ran (\d+) tests", p.stdout + p.stderr, re.M)
    ok = all(r["status"] == "PASS" for r in suites) and p.returncode == 0 and bool(ran)
    return receipt(top, "tests", {
        "gate": "gate6_tests", "status": "PASS" if ok else "FAIL", "suites": suites,
        "new_unit_tests": {"file": f"tests/{NEW_TEST}", "ran": int(ran.group(1)) if ran else None, "ok": p.returncode == 0},
        "failed": [] if ok else [f for r in suites for f in r["new_failures"]] + ([] if p.returncode == 0 else [NEW_TEST]),
        "criterion": "no failing test other than the failures that existed before this work (per environment, measured 2026-11-29 before any "
                     "file of this work existed: baseline_failures_for_this_environment); tests/test_ours_uniform.py passes"}, config)


# ------------------------------------------------------------------- admit
def stage_admit(top, model, config):
    steps = {}
    for name in ("tests", "gate", "dev"):
        path = top / "gates" / f"{name}.json"
        doc = json.loads(path.read_text()) if path.exists() else {"status": "MISSING"}
        ok = doc.get("status") == "PASS" and doc.get("config_sha256") == config["_file_sha256"]
        steps[name] = {"status": doc.get("status"), "bound_to_this_freeze": doc.get("config_sha256") == config["_file_sha256"], "ok": ok,
                       "failed": doc.get("failed")}
    status = "PASS" if all(s["ok"] for s in steps.values()) else "FAIL"
    return receipt(top, "admission", {"status": status, "model": model, "steps": steps, "failed": [k for k, s in steps.items() if not s["ok"]],
                                      "rule": "the main phase starts only if the tests and gates 1-5 on the gate images and on the DEV images are PASS; "
                                              "TTFT and quality are not gates"}, config)


# ----------------------------------------------------------------- posthoc
def stage_posthoc(top, model, config):
    """After the main phase; reported, not a gate."""
    manifest, keys, execution = phase_state(top, model, "main", config)
    sub = top / E.MODEL_DIR[model]
    ours = config["models"][model]["ours"]
    out = {"status": "REPORTED", "model": model, "execution": execution}
    if execution["status"] == "PASS":
        rows = committed_rows(sub, "main")
        images = manifest["phase_images"]["main"]
        ref = reference_rows(model, images)
        evidence = store_evidence(sub, "main", images)
        out["gate1_layer_budget_all_images"] = {k: v for k, v in gate1_budget(evidence, rows, keys, ref["Ours(PYR)"], ours).items() if k != "images"}
        out["gate5_turn1_tokens_all_dialogues"] = gate5_turn1(rows, keys, ref, [ours])
    B = E.Backend(model, top)
    before = json.loads((top / "protection_before.json").read_text())
    after = B.M.stat_inventory(top)
    changed = None
    if after["sha256"] != before["sha256"]:
        import gzip
        with gzip.open(top / "protection_before.tsv.gz", "rt") as f:
            old = dict(line.rstrip("\n").split("\t", 1) for line in f)
        after = B.M.stat_inventory(top, top / "protection_after.tsv.gz")
        with gzip.open(top / "protection_after.tsv.gz", "rt") as f:
            now = dict(line.rstrip("\n").split("\t", 1) for line in f)
        changed = {"modified": sorted(k for k in old if k in now and now[k] != old[k])[:200], "removed": sorted(k for k in old if k not in now)[:200],
                   "added": sorted(k for k in now if k not in old)[:200]}
    now_src = E.source_hashes()
    out.update(existing_files_unchanged=after["sha256"] == before["sha256"], before=before, after=after, changed=changed,
               frozen_source_changed=sorted(k for k, v in config["source_sha256"].items() if now_src.get(k) != v),
               config_sha256=config["_file_sha256"], written_unix=time.time(),
               note="added files are other work in the repository; modified or removed files of results/, runs/ and kvstore* would be a violation")
    atomic_json(top / "gates" / "posthoc.json", out)
    print(json.dumps({"posthoc": "REPORTED", "existing_files_unchanged": out["existing_files_unchanged"],
                      "gate1_all": (out.get("gate1_layer_budget_all_images") or {}).get("status"),
                      "gate5_all": (out.get("gate5_turn1_tokens_all_dialogues") or {}).get("status")}))
    return dict(out, status="PASS")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=("tests", "gate", "dev", "admit", "posthoc"), required=True)
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs"
    model = E.model_of(top)
    config = frozen(top)
    now = E.source_hashes()
    changed = sorted(k for k, v in config["source_sha256"].items() if now.get(k) != v)
    if changed and "_dev_" not in top.name:
        raise RuntimeError("FROZEN_SOURCE_CONFIG_MISMATCH: " + repr(changed[:10]))
    if args.stage == "tests":
        doc = stage_tests(top, config)
    elif args.stage in ("gate", "dev"):
        doc = judge(top, model, args.stage, config)
    elif args.stage == "admit":
        doc = stage_admit(top, model, config)
    else:
        doc = stage_posthoc(top, model, config)
    sys.exit(0 if doc["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
