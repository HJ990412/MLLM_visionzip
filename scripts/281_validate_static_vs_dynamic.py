#!/usr/bin/env python3
"""Gates of the static-vs-dynamic identification experiment (docs/static_vs_dynamic_contract.md, section 5).

  tests  --run runs/static_vs_dynamic_<TAG>                               gate h: both environments
  gate   --run runs/static_vs_dynamic_<TAG> --model l15|next --phase gate|dev     gates a-g of one model and phase
  record --run runs/static_vs_dynamic_<TAG> --model l15|next              after the main phase: recorded checks (no criterion)

Results: <run>/gates/{tests.json, <model>_<phase>.json, <model>_main_record.json}.
Exit status 0 = PASS (or recorded), 3 = FAIL.  Nothing here loads a model.
"""
from __future__ import annotations

import argparse
import gzip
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

import static_dynamic_common as C  # noqa: E402

E = C.load_script("_static_dynamic_280", "280_eval_static_vs_dynamic.py")
PY_RUN = "/home/dblab/anaconda3/envs/mllm_ft/bin/python"
PY_CROSS = str(ROOT / ".venv-glm46v/bin/python")
NEW_TEST = "tests.test_static_dynamic"
BASES = E.BASES


def write(path, doc):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(tmp, path)
    print(json.dumps({k: doc[k] for k in ("gate", "status", "failed") if k in doc}, ensure_ascii=False))
    return doc


# -------------------------------------------------------------------- tests
def stage_tests(run):
    """Gate h.  The suite runner and the rule for the timing-dependent existing test are those of scripts/278."""
    V = C.load_script("_gpu_copy_validate_for_static_dynamic", "278_validate_gpu_copy.py")
    suites = [V.run_suite(PY_RUN), V.run_suite(PY_CROSS)]
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1", "OMP_NUM_THREADS": "2",
           "MKL_NUM_THREADS": "2"}
    new = []
    for python in (PY_RUN, PY_CROSS):
        p = subprocess.run([python, "-m", "unittest", "-v", NEW_TEST], capture_output=True, text=True, cwd=ROOT, env=env)
        text = p.stdout + p.stderr
        ran = re.search(r"^Ran (\d+) tests", text, re.M)
        outcomes = re.findall(r"\.\.\. (\w+)", text)
        skipped = [o for o in outcomes if o.startswith("skip")]
        new.append({"python": python, "returncode": p.returncode, "ran": int(ran.group(1)) if ran else None, "outcomes": len(outcomes),
                    "skipped": len(skipped), "ok": p.returncode == 0 and bool(ran) and int(ran.group(1)) > 0 and not skipped
                    and "skipped" not in text.strip().splitlines()[-1], "tail": text[-1200:]})
    ok = all(s["status"] == "PASS" for s in suites) and all(n["ok"] for n in new)
    failed = [f for s in suites for f in s["new_failures"]] + [NEW_TEST for n in new if not n["ok"]]
    return write(run / "gates" / "tests.json", {
        "gate": "h: tests", "status": "PASS" if ok else "FAIL", "failed": sorted(set(failed)), "suites": suites, "new_test": new,
        "written_at_utc": C.utc(),
        "criterion": "python -m unittest discover -s tests in both environments: no failing test other than those listed in "
                     "docs/qwen3_mtgqa_baseline_failures.json (failures that existed before this work); the timing-dependent existing test "
                     "(test_qwen3_v2.NoGroupingTests.test_selection_and_output_are_the_same, kv_prefetch='async') is recorded, not counted, under "
                     "the rule of scripts/278; tests/test_static_dynamic.py passes in both environments and no test of it is skipped"})


# ---------------------------------------------------------------- phase data
def load_phase(run, model, phase):
    """{image: {"rows": {(dialog, turn, arm): row}, "info": image.json, "commit": COMMITTED.json}} of a complete phase."""
    config = json.loads((run / "config.json").read_text())
    sub = run / C.MODEL_DIR[model]
    done = json.loads((sub / f"{phase}_complete.json").read_text())
    out = {}
    for image_id in config["phases"][phase]["images"]:
        folder = sub / phase / "images" / image_id
        commit = json.loads((folder / "COMMITTED.json").read_text())
        assert commit["status"] == "COMMITTED" and commit["rows_sha256"] == C.sha(folder / "rows.jsonl.gz"), image_id
        rows = {}
        with gzip.open(folder / "rows.jsonl.gz", "rt") as f:
            for line in f:
                r = json.loads(line)
                key = (r["dialog_id"], int(r["turn"]), r["arm"])
                assert key not in rows, key
                rows[key] = r
        out[image_id] = {"rows": rows, "info": json.loads((folder / "image.json").read_text()), "commit": commit}
    return config, done, out


def tally():
    return {"compared": 0, "equal": 0, "examples": []}


def add(t, equal, example):
    t["compared"] += 1
    t["equal"] += int(bool(equal))
    if not equal and len(t["examples"]) < 5:
        t["examples"].append(example)


def all_equal(t):
    return t["compared"] > 0 and t["equal"] == t["compared"]


def compare_arms(data, a, b, turns=(2, 3)):
    """Token equality of two arms over every request of the phase."""
    t = tally()
    for image_id, d in data.items():
        for dialog in d["info"]["dialogues"]:
            for turn in turns:
                ra, rb = d["rows"].get((dialog, turn, a)), d["rows"].get((dialog, turn, b))
                add(t, ra is not None and rb is not None and ra["tokens"] == rb["tokens"], [image_id, dialog, turn])
    return t


def compare_record(data, arm, folder, method, turns):
    t = tally()
    for image_id, d in data.items():
        ref = C.recorded_rows(folder, image_id, method)
        for dialog in d["info"]["dialogues"]:
            for turn in turns:
                r, want = d["rows"].get((dialog, turn, arm)), ref.get((dialog, turn))
                add(t, r is not None and want is not None and r["tokens"] == want["generated_token_ids"], [image_id, dialog, turn])
    return t


def sums(data, section, keys):
    return {k: sum(int(d["info"][section][k]) for d in data.values()) for k in keys}


def conditions(config, done, data, model, phase):
    """Gate g (and the request counts)."""
    n_dialogs = sum(len(d["info"]["dialogues"]) for d in data.values())
    n_rows = sum(len(d["rows"]) for d in data.values())
    arms = config["phase_arms"][phase]
    per_arm = {}
    for d in data.values():
        for (_dialog, _turn, arm) in d["rows"]:
            per_arm[arm] = per_arm.get(arm, 0) + 1
    t1_arms = ["t1"] + (["t1_repeat"] if phase != "main" else [])
    count_ok = (n_dialogs == config["phases"][phase]["dialogues"] and n_rows == config["expected_requests"][phase] == done["requests"]
                and all(per_arm.get(a) == 2 * n_dialogs for a in arms) and all(per_arm.get(a) == n_dialogs for a in t1_arms)
                and set(per_arm) == set(arms) | set(t1_arms))
    ch = sums(data, "checks", ("t1_tokens_eq_record", "t1_count", "official_ids_ok", "official_ids_checked", "request_ids_ok", "followups",
                               "suffix_ids_eq_fullload_record"))
    geometry = all(d["info"]["checks"]["geometry_same_for_every_dialogue"] for d in data.values())
    k_ok = all(req["k"][str(r)] == -(-req["n_content"] * r // 100) for d in data.values() for req in d["info"]["requests_index"]
               for r in config["ratios_percent"])
    official = None
    if model == "next":
        official = ch["official_ids_checked"] == 3 * n_dialogs and ch["official_ids_ok"] == ch["official_ids_checked"] \
            and ch["request_ids_ok"] == ch["followups"]
    ok = count_ok and geometry and k_ok and ch["followups"] == 2 * n_dialogs and ch["t1_count"] == n_dialogs and official is not False
    return {"ok": bool(ok), "dialogues": n_dialogs, "requests": n_rows, "requests_expected": config["expected_requests"][phase],
            "request_counts_ok": bool(count_ok), "same_visual_layout_for_every_dialogue_of_an_image": bool(geometry),
            "k_equals_ceil": bool(k_ok), "official_token_ids_ok": official, "sums": ch,
            "recorded_only": {"followup_suffix_ids_equal_fullload_record": ch["suffix_ids_eq_fullload_record"], "followups": ch["followups"]}}


def stage_gate(run, model, phase):
    assert phase in ("gate", "dev")
    out_file = run / "gates" / f"{model}_{phase}.json"
    if out_file.exists():
        doc = json.loads(out_file.read_text())
        print(json.dumps({"gate": doc["gate"], "status": doc["status"], "note": "already judged"}))
        return doc
    config, done, data = load_phase(run, model, phase)
    tol = config["direct_rtol"]
    g = {}
    # a. FullLoad = the recorded main run
    a = {"t1": compare_record(data, "t1", C.FULL_REF[model], C.FULL, (1,)),
         "followup": compare_record(data, E.FULL, C.FULL_REF[model], C.FULL, (2, 3))}
    g["a_fullload_equals_record"] = {"ok": all(all_equal(t) for t in a.values()), **a,
                                     "record": config["references"][model]["fullload_run"]}
    # b. r = 100 %
    b = {f"{x}_r100": compare_arms(data, f"{x}_r100", E.FULL) for x in BASES}
    g["b_r100_equals_fullload"] = {"ok": all(all_equal(t) for t in b.values()), **b}
    # c. the memory path = the SSD path (Static-image 25 %, own history, against the Ours record)
    c = compare_record(data, "image_r25_self", C.OURS_REF[model], C.OURS_ARM[model], (2, 3))
    g["c_memory_path_equals_ssd_path"] = {"ok": all_equal(c), "image_r25_self": c, "record": config["references"][model]["ours_run"],
                                          "record_method": C.OURS_ARM[model]}
    # d. masked K/V are not used
    d = {f"{x}_r25_nan": compare_arms(data, f"{x}_r25_nan", f"{x}_r25") for x in BASES}
    d["dynq_r25_all"] = compare_arms(data, "dynq_r25_all", "dynq_r25")
    unt = sums(data, "untouched", ("requests", "ok"))
    n_followups = sum(d_["info"]["checks"]["followups"] for d_ in data.values())
    checked_arms = [x for x in config["phase_arms"][phase] if x not in (E.FULL, "fullload_repeat", "dynq_r25_all")]
    untouched_ok = unt["requests"] == unt["ok"] == n_followups * len(checked_arms)
    g["d_masked_kv_unused"] = {"ok": all(all_equal(t) for t in d.values()) and untouched_ok, **d,
                               "masked_cache_rows_zero": {**unt, "expected_requests": n_followups * len(checked_arms)}}
    # e. two executions are identical
    e = {"t1_repeat": compare_arms(data, "t1_repeat", "t1", turns=(1,)), "fullload_repeat": compare_arms(data, "fullload_repeat", E.FULL)}
    e.update({f"{x}_r25_repeat": compare_arms(data, f"{x}_r25_repeat", f"{x}_r25") for x in BASES})
    rep = sums(data, "repeat", ("t1_tokens", "t1_history_importance", "t1_count", "followup_importance", "followup_sets", "followups"))
    per_image = {k: all(d_["info"]["repeat"][k] is True for d_ in data.values()) for k in ("kv_bits", "image_order", "prefix_importance")}
    rep_ok = (rep["t1_tokens"] == rep["t1_history_importance"] == rep["t1_count"] > 0
              and rep["followup_importance"] == rep["followup_sets"] == rep["followups"] > 0 and all(per_image.values()))
    g["e_two_executions_identical"] = {"ok": all(all_equal(t) for t in e.values()) and rep_ok, **e, "importance_and_sets": rep,
                                       "memory_prefix_bits_image_order_prefix_importance": per_image}
    # f. Dynamic-Q importance = the attention the model returned
    f = {}
    for part in ("followup", "t1_suffix", "t1_prefix"):
        items = [x for d_ in data.values() for x in d_["info"]["direct"][part]]
        f[part] = {"requests": len(items), "max_relative_gap": max((x["max_relative_gap"] for x in items), default=None),
                   "within_tolerance": sum(x["max_relative_gap"] <= tol for x in items),
                   "topk_sets_equal_recorded": sum(bool(x["topk_sets_equal"]) for x in items)}
    f_ok = (all(v["requests"] > 0 and v["within_tolerance"] == v["requests"] for v in f.values())
            and f["followup"]["requests"] == n_followups and f["t1_suffix"]["requests"] == f["t1_prefix"]["requests"] == rep["t1_count"])
    g["f_importance_equals_model_attention"] = {"ok": bool(f_ok), "tolerance": tol, **f}
    # g. conditions
    g["g_conditions"] = conditions(config, done, data, model, phase)
    failed = [k for k, v in g.items() if not v["ok"]]
    return write(out_file, {"gate": f"{model} {phase} phase: a-g", "status": "PASS" if not failed else "FAIL", "failed": failed,
                            "model": model, "phase": phase, "images": len(data), "checks": g, "written_at_utc": C.utc(),
                            "contract_sha256": config["contract_sha256"]})


def stage_record(run, model):
    """After the main phase: recorded checks over all 398 images (not a gate)."""
    config, done, data = load_phase(run, model, "main")
    a = {"t1": compare_record(data, "t1", C.FULL_REF[model], C.FULL, (1,)),
         "followup": compare_record(data, E.FULL, C.FULL_REF[model], C.FULL, (2, 3))}
    cond = conditions(config, done, data, model, "main")
    return write(run / "gates" / f"{model}_main_record.json",
                 {"gate": f"{model} main phase: recorded checks (no criterion)", "status": "RECORDED", "model": model, "images": len(data),
                  "fullload_equals_record": a, "conditions": cond, "written_at_utc": C.utc()})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=("tests", "gate", "record"))
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--model", choices=C.MODELS)
    p.add_argument("--phase", choices=("gate", "dev"))
    a = p.parse_args()
    run = a.run.resolve()
    assert (run / "config.json").exists(), "freeze the run first"
    if a.stage == "tests":
        doc = stage_tests(run)
    elif a.stage == "gate":
        doc = stage_gate(run, a.model, a.phase)
    else:
        doc = stage_record(run, a.model)
    return 0 if doc["status"] in ("PASS", "RECORDED") else 3


if __name__ == "__main__":
    sys.exit(main())
