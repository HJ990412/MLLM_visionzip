#!/usr/bin/env python3
"""Gates of the MT-VQA main v2 run (contract docs/mtvqa_main_v2_contract.md, section 7).

  --stage tests                the existing test suites, both environments (no new failure)
  --stage tokens               LLaVA-NeXT: official ids of the 25,000 T1 prompts (judged) + proxy-history T2/T3 (reported);
                               LLaVA-1.5: ids of the prompts the 2026-11-18 rows sent (reported)
  --stage gate  --model M      gates 1-7 on the gate images
  --stage dev   --model M      gates 1-7 on the dev images + the dev table (reported); LLaVA-1.5: continuity with the 2026-11-18 rows
  --stage admit --model M      PASS iff tests, (LLaVA-NeXT: tokens,) gate and dev of that model are PASS for this freeze
  --stage posthoc              after the main phases: nothing outside this run changed (reported)

Every stage writes runs/<run>/gates/<name>.json once; a recorded result is not re-judged.
The row readers and comparison functions of scripts/226 and scripts/229 are used unchanged.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mmimpress import mt_gqa_tokens as TOK  # noqa: E402
from mmimpress.mtvqa25k.adapter import read_rows  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = load_script("_mtvqa_main_v2_eval", "249_eval_mtvqa_main_v2.py")
V229 = load_script("_mtvqa_main_v2_gates229", "229_validate_mt_gqa_hyperinfer_v2.py")
V1 = V229.V1                      # scripts/226: row reader, compare, NaN guard
sha, atomic_json = E.sha, E.atomic_json
FULL, IMPRESS, HYPER, HYPER_OFF, HYPER_REPEAT, HYPER_NAN, RECOMP = E.FULL, E.IMPRESS, E.HYPER, E.HYPER_OFF, E.HYPER_REPEAT, E.HYPER_NAN, E.RECOMP
assert (V229.IMPRESS, V229.HYPER_NAN, V1.FULL, V1.HYPER) == (IMPRESS, HYPER_NAN, FULL, HYPER)
assert V229.PREFETCH_ARMS == [a for a, s in E.HYPER_ARMS.items() if s["kv_prefetch"] != "off"]
BYTE_FIELDS, CALL_FIELDS, SHOW = V1.BYTE_FIELDS, V1.CALL_FIELDS, V1.SHOW
OURS_FIELDS = ("ssd_read_bytes", "packed_read_bytes", "ssd_preads", "preadv_calls")
compare, tokens, committed_rows, receipt, frozen = V1.compare, V1.tokens, V1.committed_rows, V1.receipt, V1.frozen
RESAMPLES, SEED, BATCH = 10000, 1234, 250
# failing before this work, verified 2026-11-29 with the repository as it was (docs/hyperinfer_port_contract.md gained a
# documentation row on 2026-11-27, so the frozen SHA256 that tests/test_convbench_hyperinfer.py compares no longer matches)
PREEXISTING_20261129 = {
    "4": {"test_earlier_runs_frozen_files_are_unchanged (test_convbench_hyperinfer.Harness)",
          "test_freeze_checks_pass (test_convbench_hyperinfer.Harness)"},
    "5": {"test_earlier_runs_frozen_files_are_unchanged (test_convbench_hyperinfer.Harness)"},
}


# --------------------------------------------------------------- statistics
def cluster_resamples(n_clusters, resamples=RESAMPLES, seed=SEED, batch=BATCH):
    """Bootstrap index batches (clusters drawn with replacement), deterministic for a seed; batched so 25,000 clusters fit in memory."""
    rng = np.random.default_rng(seed)
    left = resamples
    while left > 0:
        k = min(batch, left)
        yield rng.integers(0, n_clusters, size=(k, n_clusters))
        left -= k


def paired_diff(per):
    """per: (clusters, 3) = (sum a, sum b, count).  Difference of means a - b, cluster bootstrap 95 % CI."""
    per = np.asarray(per, dtype=np.float64)
    boot = []
    for idx in cluster_resamples(len(per)):
        s = per[idx]
        boot.append(s[..., 0].sum(1) / s[..., 2].sum(1) - s[..., 1].sum(1) / s[..., 2].sum(1))
    boot = np.concatenate(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"diff": float(per[:, 0].sum() / per[:, 2].sum() - per[:, 1].sum() / per[:, 2].sum()), "ci_low": float(lo), "ci_high": float(hi),
            "clusters": int(len(per)), "resamples": RESAMPLES, "seed": SEED}


def paired_ratio(per):
    """per: (clusters, 2) = (sum a, sum b) over the same requests.  Ratio of means a / b, cluster bootstrap 95 % CI."""
    per = np.asarray(per, dtype=np.float64)
    boot = []
    for idx in cluster_resamples(len(per)):
        s = per[idx]
        boot.append(s[..., 0].sum(1) / s[..., 1].sum(1))
    boot = np.concatenate(boot)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"ratio": float(per[:, 0].sum() / per[:, 1].sum()), "ci_low": float(lo), "ci_high": float(hi),
            "clusters": int(len(per)), "resamples": RESAMPLES, "seed": SEED}


def per_image(cells_a, cells_b, key, turns=(2, 3)):
    """cells: {(dialog, turn): {"image": .., key: ..}} of two methods -> per-image (sum a, sum b, count) over the common requests."""
    acc = {}
    for k, a in cells_a.items():
        if k[1] not in turns or k not in cells_b:
            continue
        x = acc.setdefault(a["image"], [0.0, 0.0, 0])
        x[0] += a[key]; x[1] += cells_b[k][key]; x[2] += 1
    return np.array([acc[i] for i in sorted(acc)], dtype=np.float64)


# ------------------------------------------------------------------- phase
def phase_state(top, model, phase, config):
    manifest = json.loads((top / "manifest.json").read_text())
    keys = sorted((d, t) for d in manifest["phase_dialogue_ids"][phase] for t in (1, 2, 3))
    path = top / E.MODEL_DIR[model] / phase / "validation.json"
    v = json.loads(path.read_text()) if path.exists() else {"status": "MISSING"}
    expected = manifest["expected_requests"][model][phase]
    ok = (v.get("status") == "PASS" and v.get("requests") == expected and v.get("config_sha256") == config["_file_sha256"]
          and v.get("independent_image_audit") == "PASS")
    return manifest, keys, dict(v, status="PASS" if ok else "FAIL", expected=expected,
                                criterion="every image of the phase committed after its per-image audit passed, for this freeze")


def t1_identity(rows, keys, methods):
    bad = []
    for d, t in keys:
        if t != 1:
            continue
        got = {m: tuple(tokens(rows[(m, d, 1)])) for m in methods}
        if len(set(got.values())) != 1:
            bad.append({"dialog_id": d, "distinct": len(set(got.values())), "by_arm": {m: list(v) for m, v in got.items()}})
    n = sum(1 for _, t in keys if t == 1)
    return {"dialogues": n, "identical": n - len(bad), "arms": list(methods), "mismatches": len(bad), "first_mismatches": bad[:SHOW],
            "criterion": "every dialogue: the turn-1 generated tokens of every arm of the phase are identical",
            "status": "PASS" if not bad else "FAIL"}


def cells_of(rows, method, keys, image_of):
    from mmimpress.mtvqa25k.scorer import independent_score
    out = {}
    for d, t in keys:
        r = rows.get((method, d, t))
        if r is None:
            continue
        out[(d, t)] = {"image": image_of[d], "score": r["score"], "lower": independent_score(r["prediction"].lower(), r["annotation"])["vqa_score"],
                       "ttft": r["ttft_ms"], "bytes": r["ssd_read_bytes"], "tokens": tuple(tokens(r))}
    return out


def method_summary(cells):
    fu = [c for (d, t), c in cells.items() if t > 1]
    ttft = np.array([c["ttft"] for c in fu])
    return {"followup_requests": len(fu), "vqa_score": float(100 * np.mean([c["score"] for c in fu])),
            "vqa_score_case_insensitive": float(100 * np.mean([c["lower"] for c in fu])),
            "turn1_vqa_score": float(100 * np.mean([c["score"] for (d, t), c in cells.items() if t == 1])),
            "ttft_mean_ms": float(ttft.mean()), "ttft_p50_ms": float(np.median(ttft)), "ttft_p95_ms": float(np.percentile(ttft, 95)),
            "ssd_mb_per_followup": float(np.mean([c["bytes"] for c in fu]) / 1e6)}


def dev_table(top, model, rows, keys, manifest, config):
    image_of = {d["dialog_id"]: d["image_id"] for d in manifest["dialogues"]}
    methods = config["models"][model]["phases"]["dev"]["methods"]
    show = [m for m in (RECOMP, FULL, IMPRESS, HYPER, E.OURS[model]) if m in methods]
    cells = {m: cells_of(rows, m, keys, image_of) for m in show}
    out = {"status": "REPORTED", "methods": {m: dict(method_summary(cells[m]), display=E.MAIN_DISPLAY[m]) for m in show}}
    out["ttft_ratio_hyperinfer_over_impress"] = paired_ratio(per_image(cells[HYPER], cells[IMPRESS], "ttft")[:, :2])
    out["ttft_ratio_ours_over_hyperinfer"] = paired_ratio(per_image(cells[E.OURS[model]], cells[HYPER], "ttft")[:, :2])
    out["ttft_ratio_ours_over_fullload"] = paired_ratio(per_image(cells[E.OURS[model]], cells[FULL], "ttft")[:, :2])
    out["note"] = (f"not a gate; this dev phase rotates {len(methods)} arms (the main phase rotates {len(config['models'][model]['phases']['main']['methods'])}); "
                   "TTFT over T2-T3; ratios = ratio of means over the same requests, image-cluster bootstrap 95 % CI")
    return out


def continuity_1118(rows, keys, ref, manifest):
    """LLaVA-1.5 dev (reported): FullLoad and IMPRESS of this run against the same requests of the 2026-11-18 main phase."""
    image_of = {d["dialog_id"]: d["image_id"] for d in manifest["dialogues"]}
    out = {}
    for method in (FULL, IMPRESS):
        now, old = cells_of(rows, method, keys, image_of), cells_of(ref, method, keys, image_of)
        entry = {}
        for name, turns in (("followup", (2, 3)), ("turn1", (1,))):
            per = per_image(now, old, "ttft", turns)
            a = np.array([now[k]["ttft"] for k in now if k[1] in turns]); b = np.array([old[k]["ttft"] for k in now if k[1] in turns])
            entry[name] = {"requests": int(a.size), "this_run_mean_ms": float(a.mean()), "earlier_run_mean_ms": float(b.mean()),
                           "ratio_of_means": paired_ratio(per[:, :2]), "mean_of_paired_differences_ms": float((a - b).mean())}
        same = sum(now[k]["tokens"] == old[k]["tokens"] for k in now)
        entry["tokens_equal_to_earlier_run"] = {"requests": len(now), "equal": int(same),
                                                "followup_equal": int(sum(now[k]["tokens"] == old[k]["tokens"] for k in now if k[1] > 1)),
                                                "followup_requests": int(sum(1 for k in now if k[1] > 1))}
        entry["vqa_score_followup"] = {"this_run": float(100 * np.mean([now[k]["score"] for k in now if k[1] > 1])),
                                       "earlier_run": float(100 * np.mean([old[k]["score"] for k in now if k[1] > 1]))}
        out[method] = entry
    hyper = cells_of(rows, HYPER, keys, image_of); imp = cells_of(ref, IMPRESS, keys, image_of)
    out["hyperinfer_tokens_vs_earlier_impress"] = {"requests": len(hyper), "equal": int(sum(hyper[k]["tokens"] == imp[k]["tokens"] for k in hyper))}
    return {"status": "REPORTED", "reference_run": str(E.L15_REF_RUN.relative_to(ROOT)), "reference_phase": "main", "methods": out,
            "note": "not a gate; evidence for reusing the 2026-11-18 ReComp / FullLoad / IMPRESS rows. This dev phase rotates 8 arms, "
                    "the 2026-11-18 main phase rotated 4 (ReComp, FullLoad, IMPRESS, Ours(재배열)); days apart, so TTFT differences include run-to-run variation"}


def judge(top, model, phase, config):
    manifest, keys, execution = phase_state(top, model, phase, config)
    name = f"{model}_{phase}"
    if execution["status"] != "PASS":
        return receipt(top, name, {"status": "FAIL", "model": model, "phase": phase, "execution": execution, "failed": ["execution"]}, config)
    rows = committed_rows(top / E.MODEL_DIR[model], phase)
    methods = config["models"][model]["phases"][phase]["methods"]
    ours, ours2 = E.OURS[model], E.OURS_REPEAT[model]
    off = compare(rows, HYPER_OFF, IMPRESS, keys, fields=BYTE_FIELDS + CALL_FIELDS)
    off["also_reported_per_layer_used_set"] = {k: v for k, v in compare(rows, HYPER_OFF, IMPRESS, keys, selection=True).items()
                                                if k in ("mismatches", "status")}
    gates = {
        "gate1_hyperinfer_equals_impress": dict(compare(rows, HYPER, IMPRESS, keys, selection=True),
                                                criterion="generated tokens (T1-T3) and per-layer used sets (T2-T3) equal the IMPRESS arm of the same session"),
        "gate2_prefetch_off_equals_impress": dict(off, criterion="prefetch off: generated tokens, read bytes (all, probe, K, V) and read call counts equal IMPRESS"),
        "gate3_unread_rows_not_used": V229.nan_guard(rows, keys),
        "gate4_hyperinfer_repeat": dict(compare(rows, HYPER_REPEAT, HYPER, keys),
                                        criterion="the same request executed a second time: generated tokens equal (the prefetched amount may differ)"),
        "gate5_no_read_started_after_stop": V229.stop_check(rows, keys),
        "gate6_ours_repeat": dict(compare(rows, ours2, ours, keys, fields=OURS_FIELDS),
                                  criterion="Ours executed a second time: generated tokens, read bytes (all, packed) and read call counts (all, preadv) equal"),
        "gate7_turn1_tokens_identical": t1_identity(rows, keys, methods),
    }
    fu = [(d, t) for d, t in keys if t > 1]
    a = np.array([rows[(HYPER, d, t)]["result"]["hyperinfer"]["prefetched_bytes"] for d, t in fu], dtype=np.float64)
    b = np.array([rows[(HYPER_REPEAT, d, t)]["result"]["hyperinfer"]["prefetched_bytes"] for d, t in fu], dtype=np.float64)
    gates["gate4_hyperinfer_repeat"]["prefetched_bytes"] = {"first_mean": float(a.mean()), "second_mean": float(b.mean()),
                                                            "requests_with_a_different_amount": int((a != b).sum()), "requests": len(fu)}
    extra = {}
    if phase == "dev":
        extra["dev_table"] = dev_table(top, model, rows, keys, manifest, config)
        if model == "l15":
            ref = committed_rows(E.L15_REF_RUN, "main", set(manifest["phase_images"]["dev"]))
            extra["continuity_with_20261118"] = continuity_1118(rows, keys, ref, manifest)
    failed = [k for k, g in gates.items() if g["status"] != "PASS"]
    return receipt(top, name, {"status": "PASS" if not failed else "FAIL", "model": model, "phase": phase, "execution": execution,
                               "requests": len(rows), "gates": gates, "failed": failed, **extra}, config)


# ------------------------------------------------------------------- tests
def run_suite(python, V223):
    out = V223.run_suite(python)
    major = (out.get("transformers") or "").split(".")[0]
    baseline = set(out["baseline_failures_for_this_environment"]) | PREEXISTING_20261129.get(major, set())
    out["baseline_failures_for_this_environment"] = sorted(baseline)
    out["new_failures"] = [f for f in out["failed"] if f not in baseline]
    out["status"] = "PASS" if out["ran"] and not out["new_failures"] else "FAIL"
    return out


def stage_tests(top, config):
    V223 = load_script("_mtvqa_main_v2_suite", "223_validate_mt_gqa_main_v2.py")
    suites = [run_suite(sys.executable, V223), run_suite(V223.PY_CROSS, V223)]
    ok = all(r["status"] == "PASS" for r in suites)
    return receipt(top, "tests", {
        "gate": "tests", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [f for r in suites for f in r["new_failures"]],
        "criterion": "no failing test other than the failures that existed before this work (per environment, "
                     "baseline_failures_for_this_environment; the test_convbench_hyperinfer ones were added on 2026-11-29, see the contract §7); "
                     "tests/test_mtvqa_main_v2.py is part of both suites"}, config)


# ------------------------------------------------------------------ tokens
def _l15_prompts(args):
    folder, methods = Path(args[0]), set(args[1])
    try:
        commit = json.loads((folder / "COMMITTED.json").read_text())
        return [(r["method_id"], r["dialog_id"], r["turn_id"], r["prompt"]) for r in read_rows(folder / commit["attempt_id"] / "raw.jsonl")
                if r["method_id"] in methods]
    except Exception as exc:      # noqa: BLE001  (recorded)
        return [("ERROR", folder.name, 0, repr(exc))]


def stage_tokens(top, config):
    from mmimpress.mtvqa25k_packed import reference as REF
    t0 = time.time()
    manifest = json.loads((top / "manifest.json").read_text())
    B = E.Backend("next", top, expected=manifest["expected_requests"])
    fast, slow, image_token = B.M.tokenizers()
    index = REF.load_index(top / "reference" / "v3_main_index.jsonl.gz")
    methods = config["models"]["next"]["phases"]["main"]["methods"]
    arm = methods[0]
    t1 = {"prompts": 0, "match": 0, "mismatches": []}
    proxy = {"prompts": 0, "match": 0, "mismatches": [], "dialogues_without_v3_rows": 0}
    for d in manifest["dialogues"]:
        v3 = index.get(d["image_id"])
        generated = {}
        for t in (1, 2, 3):
            prompt = B.prompt(methods, d, t, arm, generated)
            ok = TOK.compare(fast, slow, image_token, prompt, TOK.TOKENIZATION_OFFICIAL)["match"]
            box = t1 if t == 1 else proxy
            box["prompts"] += 1; box["match"] += int(ok)
            if not ok and len(box["mismatches"]) < SHOW:
                box["mismatches"].append({"dialog_id": d["dialog_id"], "turn_id": t, "prompt": prompt})
            row = (v3 or {}).get((RECOMP, t))
            if row is None:
                if t == 1:
                    proxy["dialogues_without_v3_rows"] += 1
                break
            generated[t] = {"method_id": arm, "dialog_id": d["dialog_id"], "prediction": row["prediction"],
                            "logical_request_id": "proxy", "physical_execution_id": "proxy"}
    next_seconds = time.time() - t0
    # LLaVA-1.5 (reported): the prompts the 2026-11-18 main rows sent, fast tokenizer as the harness uses it vs original LLaVA ids
    t0 = time.time()
    from mmimpress.llava15.runner import snapshot_path
    l15_fast, l15_slow, l15_image = TOK.load_tokenizers(str(snapshot_path()))
    images = manifest["phase_images"]["main"]
    l15 = {"prompts": 0, "match": 0, "mismatches": [], "errors": [], "methods": list(E.L15_REUSED), "run": str(E.L15_REF_RUN.relative_to(ROOT))}
    with Pool(12) as pool:
        for batch in pool.imap(_l15_prompts, [(str(E.L15_REF_RUN / "main" / "images" / i), E.L15_REUSED) for i in images], chunksize=32):
            for m, did, t, prompt in batch:
                if m == "ERROR":
                    l15["errors"].append({"image": did, "error": prompt}); continue
                path = TOK.collapse_image(l15_fast(prompt).input_ids, l15_image)
                ok = path == TOK.official_token_ids(l15_slow, prompt)
                l15["prompts"] += 1; l15["match"] += int(ok)
                if not ok and len(l15["mismatches"]) < SHOW:
                    l15["mismatches"].append({"method_id": m, "dialog_id": did, "turn_id": t, "prompt": prompt})
    l15_seconds = time.time() - t0
    judged = t1["prompts"] == len(manifest["dialogues"]) and t1["match"] == t1["prompts"]
    return receipt(top, "tokens", {
        "status": "PASS" if judged else "FAIL", "failed": [] if judged else ["next_turn1_official_ids"],
        "next_turn1": dict(t1, status="PASS" if judged else "FAIL",
                           criterion="LLaVA-NeXT: every T1 prompt (no history) of the 25,000 dialogues -- official rendering, fast tokenizer -- "
                                     "gives the original-LLaVA ids (slow legacy tokenizer, tokenizer_image_token)"),
        "next_followup_proxy": dict(proxy, status="REPORTED",
                                    note="T2/T3 prompts with the v3 run's ReComp answers as history (the real history is generated during the run; "
                                         "the harness checks every real request and stops on a mismatch)"),
        "l15_reused_rows": dict(l15, status="REPORTED", note="LLaVA-1.5 needs no rendering: the prompt itself goes to the fast tokenizer; "
                                                           "these are the prompts of the rows this run reuses"),
        "seconds": {"next": next_seconds, "l15": l15_seconds}}, config)


# ------------------------------------------------------------------- admit
def stage_admit(top, model, config):
    steps = {}
    need = ["tests"] + (["tokens"] if model == "next" else []) + [f"{model}_gate", f"{model}_dev"]
    for name in need:
        path = top / "gates" / f"{name}.json"
        doc = json.loads(path.read_text()) if path.exists() else {"status": "MISSING"}
        ok = doc.get("status") == "PASS" and doc.get("config_sha256") == config["_file_sha256"]
        steps[name] = {"status": doc.get("status"), "bound_to_this_freeze": doc.get("config_sha256") == config["_file_sha256"], "ok": ok,
                       "failed": doc.get("failed")}
    status = "PASS" if all(s["ok"] for s in steps.values()) else "FAIL"
    return receipt(top, f"{model}_admission", {
        "status": status, "model": model, "steps": steps, "failed": [k for k, s in steps.items() if not s["ok"]],
        "rule": "the model's main phase starts only if tests, its gate and dev judgments (gates 1-7) and, for LLaVA-NeXT, the tokens gate are PASS; "
                "TTFT is not a gate"}, config)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=("tests", "tokens", "gate", "dev", "admit", "posthoc"), required=True)
    p.add_argument("--model", choices=E.MODELS)
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs" and top.name.startswith(E.RUN_PREFIX)
    config = frozen(top)
    now = E.source_hashes()
    changed = sorted(k for k, v in config["source_sha256"].items() if now.get(k) != v)
    if changed and "_dev_" not in top.name:
        raise RuntimeError("FROZEN_SOURCE_CONFIG_MISMATCH: " + repr(changed[:10]))
    if args.stage == "tests":
        doc = stage_tests(top, config)
    elif args.stage == "tokens":
        doc = stage_tokens(top, config)
    elif args.stage in ("gate", "dev"):
        doc = judge(top, args.model, args.stage, config)
    elif args.stage == "admit":
        doc = stage_admit(top, args.model, config)
    else:
        doc = V1.stage_posthoc(top, config)
    sys.exit(0 if doc["status"] == "PASS" else 1)


if __name__ == "__main__":
    main()
