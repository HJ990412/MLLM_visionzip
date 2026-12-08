#!/usr/bin/env python3
"""Gates of the gpu_copy comparison (docs/gpu_copy_contract.md, section 5).

  tests --out results/<chain>/gates          existing suites, both environments (gate e)
  logic --out results/<chain>/gates          tests/test_gpu_copy.py, both environments, no skip (gate e)
  dtype --out results/<chain>/gates          where float16 -> bfloat16 happens: timing of one layer block (recorded, no criterion)
  gate  --run runs/gpu_copy_mtgqa_<model>_<UTC> --phase gate|dev     gates 0, a, b, c, d of one model

Exit status 0 = PASS, 3 = FAIL.  A recorded result is not judged again.  Nothing here loads a model.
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

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import gpu_copy_common as C  # noqa: E402

MAIN, WS, SHOW = C.MAIN, C.WS, C.SHOW
PY_RUN = "/home/dblab/anaconda3/envs/mllm_ft/bin/python"
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")
BASELINE = ROOT / "docs/qwen3_mtgqa_baseline_failures.json"
NEW_TEST = "tests.test_gpu_copy"
# One existing test compares the number of read calls of two asynchronous HyperInfer requests; that number depends on
# when the stop of the prefetch lands (contract, section 5, gate e).  It fails now and then in a process that never
# imports the code of this work.  Its failure is not a new failure when -- and only when -- the failing assertion is
# that comparison and the read bytes of the two requests are equal; it is recorded and reported.
TIMING_TEST = re.compile(r"^test_selection_and_output_are_the_same \(test_qwen3_v2\.NoGroupingTests\) "
                         r"\(kind='hyperinfer', thr=[^,]+, kv_prefetch='async'\)$")
TIMING_ASSERT = 'self.assertEqual((sa["bytes"], sa["preads"]), (sb["bytes"], sb["preads"]))'


def timing_dependent(name, text):
    """True if ``name`` is the timing-dependent test and every one of its failure blocks is the read-call comparison
    with equal bytes."""
    if not TIMING_TEST.match(name):
        return False
    blocks = [b for b in text.split("=" * 70) if b.lstrip().startswith(f"FAIL: {name}\n")]
    return bool(blocks) and all(TIMING_ASSERT in b and "First differing element 1:" in b for b in blocks)
PUBLIC_REPO = os.environ.get("IMPRESS_OFFICIAL_REPO", "/home/dblab/hj/_external_ref/HyperInfer")


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w") as f:
        json.dump(doc, f, indent=1, ensure_ascii=False, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    print(json.dumps({k: doc[k] for k in ("status", "failed") if k in doc}, ensure_ascii=False))
    return doc


# -------------------------------------------------------------------- tests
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
    timing = [f for f in failed if f not in known and timing_dependent(f, text)]
    new = [f for f in failed if f not in known and f not in timing]
    return {"python": python, "python_version": v[0] if v else None, "transformers": v[1] if len(v) > 1 else None,
            "torch": v[2] if len(v) > 2 else None, "ran": int(ran.group(1)) if ran else None, "failed": failed,
            "failures_that_existed_before_this_work": known, "timing_dependent_existing_test_failed": timing, "new_failures": new,
            "status": "PASS" if ran and not new else "FAIL", "tail": text[-1200:]}


def stage_tests(out):
    suites = [run_suite(PY_RUN), run_suite(PY_CROSS)]
    ok = all(s["status"] == "PASS" for s in suites)
    return write(out / "tests.json", {
        "gate": "e: existing_tests_no_new_failure", "status": "PASS" if ok else "FAIL", "suites": suites,
        "failed": [] if ok else [f for s in suites for f in s["new_failures"]], "written_at_utc": utc(),
        "criterion": "python -m unittest discover -s tests in both environments: no failing test other than the ones listed in "
                     "docs/qwen3_mtgqa_baseline_failures.json (failures that existed before this work); tests/test_gpu_copy.py is part of both suites. "
                     "The existing test that compares the read-call counts of two asynchronous HyperInfer requests "
                     "(test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same, kv_prefetch='async') depends on timing: its failure "
                     "is recorded, not counted, if the failing assertion is that comparison with equal read bytes (contract, section 5)"})


def stage_logic(out):
    env = {**os.environ, "IMPRESS_OFFICIAL_REPO": PUBLIC_REPO, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2"}
    runs = []
    for python in (PY_RUN, PY_CROSS):
        p = subprocess.run([python, "-m", "unittest", "-v", NEW_TEST], capture_output=True, text=True, cwd=ROOT, env=env)
        text = p.stdout + p.stderr
        ran = re.search(r"^Ran (\d+) tests", text, re.M)
        results = dict(re.findall(r"^(test_\w+) \((\S+)\)", text, re.M))
        outcome = re.findall(r"\.\.\. (\w+)", text)
        skipped = [o for o in outcome if o.startswith("skipped")]
        runs.append({"python": python, "returncode": p.returncode, "ran": int(ran.group(1)) if ran else None, "tests_named": len(results),
                     "skipped": len(skipped), "ok": p.returncode == 0 and bool(ran) and not skipped and "skipped" not in text.splitlines()[-1],
                     "tail": text[-1500:]})
    head = subprocess.check_output(["git", "-C", PUBLIC_REPO, "rev-parse", "HEAD"], text=True).strip()
    ok = all(r["ok"] for r in runs)
    return write(out / "logic.json", {
        "gate": "e: tests/test_gpu_copy.py", "status": "PASS" if ok else "FAIL", "failed": [] if ok else [NEW_TEST], "runs": runs,
        "public_checkout_head": head, "written_at_utc": utc(),
        "what_is_tested": "the two rules on the real selector classes with CPU and CUDA caches: same reads (order, ranges, thread), same cache "
                          "bits as main_thread and (HyperInfer) as IMPRESS; the worker uploads on its own stream and thread; a copy that the "
                          "request thread does not wait for is seen as NaN (negative control); float16 -> bfloat16 on the GPU == on the host "
                          "for every bit pattern but NaN payloads; held stop -> identical read calls under both rules; Qwen3 classes on a "
                          "small real Qwen3 decoder",
        "criterion": "every test passes in both environments with the GPU visible; no test is skipped"})


def stage_dtype(out, repeats=300):
    """One layer block of a LLaVA store (float16, page-locked) into a bfloat16 cache: the three ways the arms do it.
    Recorded for the report; not a gate."""
    import torch
    dev = torch.device("cuda")
    rows = []

    def timed(fn):
        v = []
        for _ in range(repeats):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            v.append((time.perf_counter() - t0) * 1e3)
        v = np.asarray(v[repeats // 10:])
        return {"mean_ms": float(v.mean()), "p50_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))}

    for label, tokens in (("LLaVA-1.5-7B, 576 visual tokens", 576), ("LLaVA-NeXT-7B, 2144 visual tokens", 2144)):
        host = torch.randn(1, 32, tokens, 128).to(torch.float16).pin_memory()
        rows.append({
            "block": label, "shape": list(host.shape), "bytes": host.numel() * 2,
            "main_thread: host conversion + blocking copy  [vals.to(device, dtype)]": timed(lambda: host.to(dev, torch.bfloat16)),
            "host conversion alone  [vals.to(dtype)]": timed(lambda: host.to(torch.bfloat16)),
            "raw blocking copy + conversion on the GPU  [vals.to(device).to(dtype)]": timed(lambda: host.to(dev).to(torch.bfloat16)),
            "raw non_blocking copy + conversion on the GPU  [worker_stream]": timed(lambda: host.to(dev, non_blocking=True).to(torch.bfloat16)),
        })
    return write(out / "dtype_conversion.json", {
        "status": "PASS", "what": "recorded, no criterion: one K (or V) block of one layer, float16 page-locked host memory -> bfloat16 on the GPU",
        "repeats": repeats, "first_tenth_dropped": True, "torch_threads": torch.get_num_threads(), "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__, "rows": rows, "written_at_utc": utc()})


# -------------------------------------------------------------------- gates
def keys_of(recs, dialogs, turns):
    return [(d, t) for d in dialogs for t in turns]


def compare(recs, keys, a, b, fields=("tokens",)):
    """Requests of arm a against the same requests of arm b."""
    bad = []
    for d, t in keys:
        ra, rb = recs[(a, d, t)], recs[(b, d, t)]
        diff = [f for f in fields if ra.get(f) != rb.get(f)]
        if diff:
            bad.append({"dialog_id": d, "turn": t, "differs": diff})
    return {"a": a, "b": b, "fields": list(fields), "requests": len(keys), "mismatch_count": len(bad), "mismatches": bad[:SHOW],
            "status": "PASS" if keys and not bad else "FAIL"}


def with_derived(recs):
    """Fields the comparisons name, computed from a record."""
    for r in recs.values():
        kinds = r["kinds"]
        r["probe_io"] = kinds.get("probe", [0, 0])
        r["kv_io"] = [kinds.get("k", [0, 0]), kinds.get("v", [0, 0])]
        kv = kinds.get("k", [0, 0])[0] + kinds.get("v", [0, 0])[0]
        r["needed_kv_bytes"] = kv - (r["hyper"]["wasted_bytes"] if r["hyper"] else 0)
        r["trace_set"] = sorted(map(tuple, r["trace"])) if r["trace"] is not None else None
        r["trace_set"] = [list(x) for x in r["trace_set"]] if r["trace_set"] is not None else None


def mean_of(recs, method, fn):
    v = [fn(r) for r in C.followups(recs, method)]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def judge(run, phase):
    run = Path(run)
    model = C.model_of(run)
    config = C.load_config(run)
    manifest = json.loads((run / "manifest.json").read_text())
    if not C.phase_complete(run, phase):
        raise SystemExit(f"{phase} is not complete")
    recs, commits = C.load_phase(run, phase)
    roles, specs = C.roles_of(run, config), C.specs_of(run, config)
    dialogs = manifest["phase_dialogue_ids"][phase]
    if len(recs) != manifest["expected_requests"][phase] or sorted(commits) != sorted(manifest["phase_images"][phase]):
        raise SystemExit("row set differs from the manifest")
    with_derived(recs)
    follow, every = keys_of(recs, dialogs, (2, 3)), keys_of(recs, dialogs, (1, 2, 3))
    llava = model != "qwen3"
    gates = {}

    # ---- 0: every arm ran with its rule
    bad, uploads = [], {}
    for arm, s in specs.items():
        moves = s["gpu_copy"] == WS and s["family"] not in ("impress", "impress_official")
        total = 0
        for d, t in follow:
            r = recs[(arm, d, t)]
            g = r["gpu"] or {}
            why = []
            if r["gpu_copy"] != s["gpu_copy"]:
                why.append("rule")
            if g.get("mode") != (WS if moves else MAIN):
                why.append("mode")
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
                bad.append({"arm": arm, "dialog_id": d, "turn": t, "differs": why})
        if moves:
            uploads[arm] = total
            if total <= 0:
                bad.append({"arm": arm, "differs": ["no_upload_in_the_phase"]})
    gates["0_every_arm_ran_with_its_rule"] = {
        "requests": len(follow) * len(specs), "uploads_per_arm": uploads, "mismatch_count": len(bad), "mismatches": bad[:SHOW],
        "status": "PASS" if not bad else "FAIL",
        "criterion": "worker_stream arms: mode worker_stream, every uploaded tensor released; FullLoad / Ours: uploads == read calls and upload bytes == "
                     "read bytes; HyperInfer: uploads == prefetched chunk reads and upload bytes == prefetched bytes; main_thread arms and both "
                     "IMPRESS arms: no upload"}

    # ---- a: tokens, bytes, read calls under the two rules
    for fam in ("fullload", "ours"):
        fields = ("tokens", "bytes", "calls", "kinds") + (("trace",) if llava else ())
        gates[f"a_{fam}_main_thread_vs_worker_stream"] = dict(
            compare(recs, every, roles[fam][MAIN], roles[fam][WS], fields),
            criterion="generated tokens, read bytes, read calls (per kind) equal in every request"
                      + ("; the sequence of read calls (syscall, file, offset, length, returned, reading thread) equal" if llava else ""))
    h = roles["hyperinfer"]
    nat = compare(recs, every, h[MAIN], h[WS], ("tokens", "digest", "probe_io", "needed_kv_bytes"))
    totals = {arm: {"read_bytes_mean": mean_of(recs, arm, lambda r: r["bytes"]), "read_calls_mean": mean_of(recs, arm, lambda r: r["calls"]),
                    "prefetched_bytes_mean": mean_of(recs, arm, lambda r: r["hyper"]["prefetched_bytes"]),
                    "wasted_bytes_mean": mean_of(recs, arm, lambda r: r["hyper"]["wasted_bytes"])}
              for arm in (h[MAIN], h["main_repeat"], h[WS], h["repeat"])}
    gates["a_hyperinfer_main_thread_vs_worker_stream"] = dict(
        nat, totals_per_followup=totals,
        criterion="generated tokens, per-layer selection, probe read bytes and calls, and the K/V bytes the selection needed (K/V read bytes - "
                  "prefetched bytes that were not used) equal in every request; the total bytes and calls depend on when each layer's "
                  "computation ended and are reported next to the same-rule repeat arms (no criterion)")
    held = h["held"]
    cmp_held = compare(recs, every, held[MAIN], held[WS], ("tokens", "digest", "bytes", "calls", "kinds") + (("trace_set",) if llava else ()))
    not_held = [{"arm": arm, "dialog_id": d, "turn": t} for arm in (held[MAIN], held[WS]) for d, t in follow
                if recs[(arm, d, t)]["hyper"]["jobs_exhausted"] != recs[(arm, d, t)]["hyper"]["jobs"]
                or recs[(arm, d, t)]["hyper"]["reads_done_after_stop"] != 0]
    gates["a_hyperinfer_held_stop_main_thread_vs_worker_stream"] = dict(
        cmp_held, jobs_not_read_to_the_end=len(not_held), jobs_not_read_to_the_end_examples=not_held[:SHOW],
        status="PASS" if cmp_held["status"] == "PASS" and not not_held else "FAIL",
        criterion="with every prefetch job read to its end before its stop (so that the prefetched set does not depend on timing): generated "
                  "tokens, per-layer selection, read bytes and read calls (total and per kind) equal in every request"
                  + ("; the set of read calls equal" if llava else ""))

    # ---- b: nothing is used before its copy completed
    for fam in ("fullload", "ours", "hyperinfer"):
        arm, ws = roles[fam]["nan"], roles[fam][WS]
        cmp_nan = compare(recs, every, arm, ws, ("tokens", "digest") if fam == "hyperinfer" else ("tokens",))
        bad = []
        for d, t in follow:
            r = recs[(arm, d, t)]
            g = r["gpu"] or {}
            why = []
            if not g.get("debug_nan"):
                why.append("uploads_were_not_nan_filled")
            if fam == "hyperinfer" or (fam == "ours" and not llava):
                if r["guard"] is None or not r["guard"]["clean"]:
                    why.append("guard")
            if fam == "fullload" or (fam == "ours" and llava):
                if g.get("non_finite_cache_rows_after_request") != []:
                    why.append("non_finite_cache_rows_after_request")
            if why:
                bad.append({"dialog_id": d, "turn": t, "differs": why})
        gates[f"b_{fam}_nan_before_copy"] = dict(
            cmp_nan, check_failures=len(bad), check_failure_examples=bad[:SHOW],
            status="PASS" if cmp_nan["status"] == "PASS" and not bad else "FAIL",
            criterion="every uploaded GPU tensor holds NaN (fill completed) before its copy is queued, the host buffer holds NaN before the "
                      "request: generated tokens" + (" and per-layer selection" if fam == "hyperinfer" else "") + " == the worker_stream arm in "
                      "every request; " + ("the unread-row guard is clean (no unread row used, every attention output finite)"
                                           if fam == "hyperinfer" or (fam == "ours" and not llava) else
                                           "no non-finite value in the visual rows of the cache after the request"))

    # ---- c: IMPRESS
    i = roles["impress"]
    cmp_imp = compare(recs, every, i[MAIN], i[WS], ("tokens", "digest", "bytes", "calls", "kinds"))
    a = [r["ttft"] for r in C.followups(recs, i[MAIN])]
    b = [r["ttft"] for r in C.followups(recs, i[WS])]
    sa, sb = C.summary(a), C.summary(b)
    limit = C.IMPRESS_TTFT_LIMIT["gate" if phase == "gate" else "dev"]
    rel = {k: sb[k] / sa[k] - 1.0 for k in ("mean", "p50", "p95")}
    within = {k: abs(rel[k]) <= limit[k] for k in rel}
    gates["c_impress_same_under_both_rules"] = dict(
        cmp_imp, ttft_main_thread=sa, ttft_worker_stream=sb, relative_difference=rel, limit=limit, within_limit=within,
        mean_difference=C.boot_diff(recs, i[MAIN], i[WS]),
        status="PASS" if cmp_imp["status"] == "PASS" and all(within.values()) else "FAIL",
        criterion="generated tokens, per-layer selection, read bytes and read calls equal in every request; no upload in either arm (gate 0); "
                  "follow-up TTFT: |worker_stream - main_thread| / main_thread of the mean, the median and the 95th percentile within the "
                  "limit fixed in the contract for this stage")

    # ---- d: two executions
    for fam in ("fullload", "ours"):
        gates[f"d_{fam}_worker_stream_repeat"] = dict(compare(recs, every, roles[fam]["repeat"], roles[fam][WS], ("tokens", "bytes", "calls", "kinds")),
                                                       criterion="generated tokens, read bytes, read calls equal in every request")
    gates["d_hyperinfer_worker_stream_repeat"] = dict(compare(recs, every, h["repeat"], h[WS], ("tokens", "digest")),
                                                      criterion="generated tokens and per-layer selection equal in every request")
    gates["d_hyperinfer_main_thread_repeat"] = dict(compare(recs, every, h["main_repeat"], h[MAIN], ("tokens", "digest")),
                                                    criterion="generated tokens and per-layer selection equal in every request")

    # ---- recorded, not a gate
    methods = list(specs)
    t1_bad = [d for d in dialogs if len({tuple(recs[(m, d, 1)]["tokens"]) for m in methods}) != 1]
    prepare = {arm: {"mean_ms": mean_of(recs, arm, lambda r: r["prepare_ms"]),
                     "max_ms": max((r["prepare_ms"] or 0.0) for r in C.followups(recs, arm)),
                     "over_20_ms": sum((r["prepare_ms"] or 0.0) > 20.0 for r in C.followups(recs, arm))} for arm in methods}
    info = {"turn1_tokens_identical_all_arms": {"dialogues": len(dialogs), "mismatch_count": len(t1_bad), "mismatches": t1_bad[:SHOW]},
            "preparation_before_the_timer_ms": prepare}
    # reference arms (no criterion): LLaVA main_thread with the conversion on the GPU; Qwen3 Ours with the hook's non-blocking copy
    for fam in ("fullload", "hyperinfer", "ours"):
        for role in ("gpuconv", "ws_gpuconv", "hook_nonblocking"):
            if role in roles[fam]:
                fields = ("tokens", "digest", "probe_io", "needed_kv_bytes") if fam == "hyperinfer" else ("tokens", "bytes", "calls", "kinds")
                info[f"reference_{fam}_{role}_vs_main_thread"] = compare(recs, every, roles[fam][role], roles[fam][MAIN], fields)

    failed = [k for k, g in gates.items() if g["status"] == "FAIL"]
    return write(run / "gates" / f"{phase}.json", {
        "status": "PASS" if not failed else "FAIL", "phase": phase, "model": model, "label": C.LABEL[model], "requests": len(recs),
        "images": len(commits), "dialogues": len(dialogs), "gates": gates, "failed": failed, "recorded": info,
        "config_sha256": config["_file_sha256"], "contract_sha256": config["contract_sha256"], "written_at_utc": utc()})


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("tests", "logic", "dtype"):
        s = sub.add_parser(name)
        s.add_argument("--out", required=True)
    g = sub.add_parser("gate")
    g.add_argument("--run", required=True)
    g.add_argument("--phase", required=True, choices=("gate", "dev"))
    a = ap.parse_args()
    if a.cmd in ("tests", "logic", "dtype"):
        out = (ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)).resolve()
        path = out / ("dtype_conversion.json" if a.cmd == "dtype" else f"{a.cmd}.json")
    else:
        run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
        path = run / "gates" / f"{a.phase}.json"
    if path.exists():
        doc = json.loads(path.read_text())
        print(json.dumps({"status": doc["status"], "recorded": True}))
    elif a.cmd == "tests":
        doc = stage_tests(out)
    elif a.cmd == "logic":
        doc = stage_logic(out)
    elif a.cmd == "dtype":
        doc = stage_dtype(out)
    else:
        doc = judge(run, a.phase)
    sys.exit(0 if doc["status"] == "PASS" else 3)


if __name__ == "__main__":
    main()
