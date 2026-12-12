#!/usr/bin/env python3
"""ConvBench run in the final configuration: the judgments of this run's answers (contract section 3).

  --model M     for every conversation, method (FullLoad, HyperInfer, Ours) and stage (S1-S3) of the committed main
                phase of model M:
                  * the judge input is built from THIS run's three answers with the official prompt builder (scripts/219
                    ``plan_stages`` and ``mmimpress.convbench_judge.build_messages``, as the main experiment did);
                  * if it is identical to the judge input of the recorded judgment of the same conversation, method and
                    stage (compared through the key scripts/219 gives a judgment: the SHA-256 of kind, cap and messages),
                    the recorded judgment is used;
                  * otherwise the stage is judged with the frozen judge of docs/convbench_baseline_alignment.md
                    (scripts/219 ``Runtime``: Llama-3.1-8B-Instruct, BF16, greedy, official prompts and pairwise positions,
                    first-pass cap 2048, official extraction, official ``Rating:`` fallback, unresolved = zero wins) and an
                    EMPTY cache of this run (<res>/judge_cache); no earlier judge cache is read.
                -> <res>/judge/<M>/{judgments/<role>/<row>.json, summary.json, judge_raw.jsonl, plan.json, DONE}
                Before the first stage is judged in this run, the judge is checked once (recorded, not a gate): the recorded
                Ours answers of the first pilot conversations are judged again and compared with the recorded judgments
                -> <res>/judge/judge_check.json.  If no stage needs the judge, the judge model is never loaded.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_convbench_common as FWC  # noqa: E402
import llava_next_main_status as STATUS  # noqa: E402

C, FC = FWC.C, FWC.FC
CHECK_CONVERSATIONS = 8
KEEP = ("judge_turn", "position", "action", "judgment_cache_key", "origin", "prompt_tokens", "output_tokens", "hit_cap_N", "raw_response", "winner",
        "parse_stage", "extraction_text", "model_wins")


def answers_of(res, model, index):
    """{conversation: {role: [answer or None] * 3}} of the committed main phase."""
    out = {}
    for conv in index:
        path = FWC.doc_path(res, model, "main", conv["conversation_id"])
        if not path.exists():
            continue
        by = C.rows_by_key(C.read_gz_json(path))
        out[conv["conversation_id"]] = {role: [by[(role, t)]["prediction"] if by[(role, t)]["status"] == "ok" else None for t in (1, 2, 3)]
                                        for role in FWC.MAIN_ROLES}
    return out


def judge_check(res, J219, J, rt, builder, extraction_builder, index):
    """Recorded, not a gate: the frozen judge reproduces recorded judgments (the recorded Ours answers of the first pilot
    conversations, both models, judged again with this run's cache)."""
    from mmimpress.convbench_judge import load_pairwise, normalize_row
    path = Path(res) / "judge" / "judge_check.json"
    if path.exists():
        return C.read_json(path)
    ordinals = list(C.PILOT_ORDINALS)[:CHECK_CONVERSATIONS]
    limit = C.dev_limit(res)
    if limit:
        ordinals = ordinals[:limit]
    out = {"what": "the recorded Ours answers (results/convbench_uniform_20261130T040305Z) judged again; winner, parse stage, judgment text and "
                   "extraction text compared with the recorded judgment, character for character", "models": {}}
    for model in C.MODELS:
        compared = equal = same_winner = 0
        for o in ordinals:
            conv = index[o]
            row = normalize_row(conv)
            position = load_pairwise(J.SOURCE, [row["source_row_index"]])[row["source_row_index"]]
            cells, _, failed = FWC.committed(FWC.UNIFORM_RUN, model, "main", [conv["conversation_id"]], {"ours"})
            old = FWC.earlier_judgments(model, "Ours", row["source_row_index"])
            if failed or any(r.get("action") != "judge" for r in old.values()):
                continue
            answers = [cells["ours"][(conv["conversation_id"], t)]["prediction"] for t in (1, 2, 3)]
            for turn in FWC.STAGES:
                new = rt.stage(builder, extraction_builder, row, answers, position, turn)
                compared += 1
                equal += all(new[k] == old[turn][k] for k in ("winner", "parse_stage", "raw_response", "extraction_text", "model_wins"))
                same_winner += new["winner"] == old[turn]["winner"]
        out["models"][model] = {"stage_judgments_compared": compared, "identical": equal, "same_winner": same_winner}
    out["status"] = "IDENTICAL" if all(m["identical"] == m["stage_judgments_compared"] for m in out["models"].values()) else "DIFFERENT"
    out["at_utc"] = C.utc()
    C.atomic_json(path, out)
    print(json.dumps({"judge_check": out["status"], **out["models"]}), flush=True)
    return out


def judge_model(res, model):
    from mmimpress.convbench_judge import build_messages, load_official_prompt_builder, load_pairwise, normalize_row, score_records
    config = FWC.verify_freeze(res)
    if not C.phase_complete(res, model, "main"):
        raise SystemExit(f"the main phase of {model} is not complete")
    J219 = FWC.load_with_common("_final_ws_convbench_judge219", "219_convbench_main_judge.py")
    J = J219.load_214()
    raw_rows, _ = C.load_index()
    limit = C.dev_limit(res)
    answers = answers_of(res, model, raw_rows)
    conversations = [r for r in raw_rows if r["conversation_id"] in answers]
    if not limit and len(conversations) != C.N_CONV:
        raise SystemExit(f"{len(conversations)} committed conversations, {C.N_CONV} expected")
    rows = {r["conversation_id"]: normalize_row(r) for r in conversations}
    positions = load_pairwise(J.SOURCE, [rows[c]["source_row_index"] for c in rows])
    builder, _ = load_official_prompt_builder(J.SOURCE)
    extraction_builder = J.load_official_extraction_builder(J.SOURCE)
    out = Path(res) / "judge" / model
    out.mkdir(parents=True, exist_ok=True)
    cfg = {"schema": "final-ws-convbench-judge-v1", "model": model, "cap": C.JUDGE_CAP, "extraction_cap": J.EXTRACTION_CAP,
           "judge_checkpoint": str(J.CHECKPOINT), "official_evaluator_sha256": C.sha(J.SOURCE / "ConvBenchEval/convbencheval.py"),
           "official_prompts_sha256": C.sha(J.SOURCE / "ConvBenchEval/prompts.py"), "official_pairwise_sha256": C.sha(J.SOURCE / "ConvBenchEval/pairwise.npy"),
           "index_sha256": C.sha(C.INDEX), "judge_script_214_sha256": C.sha(ROOT / "scripts/214_convbench_alignment_judge.py"),
           "roles": FWC.MAIN_ROLES, "conversations": len(conversations), "denominator": C.N_CONV if not limit else len(conversations),
           "earlier_judgments": {m: {"run": str(run.relative_to(ROOT)), "role": role} for m, (run, role) in FWC.EARLIER_JUDGE.items()},
           "config_sha256": config["_file_sha256"]}
    previous = C.read_json(out / "config.json")
    if previous is not None and previous != cfg:
        raise SystemExit(f"judge config mismatch; refusing to resume into {out}")
    C.atomic_json(out / "config.json", cfg)
    rt = J219.Runtime(J, Path(res) / "judge_cache", None, C.JUDGE_CAP)
    rel = C.res_rel(res)

    # ---- plan: which stage judgments have a judge input identical to the recorded one
    plan, fresh_total = {}, 0
    for conv in conversations:
        cid = conv["conversation_id"]; row = rows[cid]; position = positions[row["source_row_index"]]
        for method, role in FWC.FINAL.items():
            preds = answers[cid][role]
            old = FWC.earlier_judgments(model, method, row["source_row_index"])
            stages = []
            for turn, action in J219.plan_stages(preds):
                if action == "generation_failed":
                    stages.append((turn, action, None, False))
                    continue
                filled = [p if p is not None else "" for p in preds]
                key = FWC.judgment_key(build_messages(builder, row, filled, position, turn, None), C.JUDGE_CAP)
                same = old[turn].get("judgment_cache_key") == key and old[turn].get("position") == position
                stages.append((turn, action, key, same))
                fresh_total += not same
            plan[(cid, role)] = stages
    n_stages = len(plan) * 3
    C.atomic_json(out / "plan.json", {"stage_judgments": n_stages, "recorded_judgment_used": sum(s[3] for v in plan.values() for s in v),
                                      "to_judge": fresh_total, "generation_failed": sum(s[1] == "generation_failed" for v in plan.values() for s in v),
                                      "by_method": {m: {"to_judge": sum(not s[3] and s[1] != "generation_failed" for (c, r), v in plan.items() if r == role for s in v),
                                                        "recorded_judgment_used": sum(s[3] for (c, r), v in plan.items() if r == role for s in v)}
                                                    for m, role in FWC.FINAL.items()}, "at_utc": C.utc()})
    print(json.dumps({"judge": model, "stage_judgments": n_stages, "to_judge": fresh_total}), flush=True)
    if fresh_total:
        judge_check(res, J219, J, rt, builder, extraction_builder, raw_rows)

    records, done, started, fresh_done = [], 0, time.time(), 0
    for conv in conversations:
        cid = conv["conversation_id"]; row = rows[cid]; position = positions[row["source_row_index"]]
        for method, role in FWC.FINAL.items():
            checkpoint = out / "judgments" / role / f"{row['source_row_index']:04d}.json"
            if checkpoint.exists():
                records.extend(json.loads(checkpoint.read_text(encoding="utf-8"))["records"])
                done += 1
                continue
            preds = answers[cid][role]
            old = FWC.earlier_judgments(model, method, row["source_row_index"])
            recs = []
            for turn, action, key, same in plan[(cid, role)]:
                base = {"conversation_id": cid, "source_row_index": row["source_row_index"], "role": role, "method": method,
                        "judge_turn": turn, "position": position, "action": action}
                if action == "generation_failed":
                    recs.append({**base, "winner": None, "parse_stage": "generation_failed", "model_wins": None, "origin": None,
                                 "output_tokens": None, "hit_cap_N": None, "raw_response": None, "source": "generation_failed"})
                elif same:
                    recs.append({**base, **{k: old[turn].get(k) for k in KEEP if k not in ("judge_turn", "position", "action")},
                                 "source": "recorded_judgment", "recorded_in": str(FWC.EARLIER_JUDGE[method][0].relative_to(ROOT))})
                else:
                    filled = [p if p is not None else "" for p in preds]
                    new = rt.stage(builder, extraction_builder, row, filled, position, turn)
                    assert new["judgment_cache_key"] == key
                    recs.append({**base, **new, "source": "judged_in_this_run",
                                 "recorded_winner": old[turn].get("winner"), "recorded_model_wins": old[turn].get("model_wins")})
                    fresh_done += 1
            J.atomic_json(checkpoint, {"records": recs})
            records.extend(recs)
            done += 1
            if done % 8 == 0 or done == len(plan):
                now = time.time()
                rate = (now - started) / fresh_done if fresh_done else None
                STATUS.update(rel, stage=f"judge_{model}", model=C.MODEL_NAME[model], phase="judge", judge_units_done=done, judge_units_total=len(plan),
                              judge_stages_to_judge=fresh_total, judge_stages_judged=fresh_done, judge_counters=rt.counters,
                              stage_eta_utc=C.utc(now + rate * (fresh_total - fresh_done)) if rate else None, python_pid=os.getpid())
        if (conv["ordinal"] + 1) % 50 == 0:
            print(json.dumps({"judge": model, "done": done, "of": len(plan), "judged": fresh_done, "to_judge": fresh_total, **rt.counters}), flush=True)

    denominator = cfg["denominator"]
    summary = {"model": model, "conversations": len(conversations), "denominator": denominator, "cap": C.JUDGE_CAP, **rt.counters, "methods": {}}
    for method, role in FWC.FINAL.items():
        mine = [r for r in records if r["role"] == role]
        view = [{"conversation_id": r["conversation_id"], "source_row_index": r["source_row_index"], "method": role,
                 "judge_turn": r["judge_turn"], "position": r["position"], "winner": r["winner"]} for r in mine]
        score = score_records(view, expected_per_method=denominator, judge_turns=J219.C_TURNS)[role]
        summary["methods"][method] = {
            "role": role, "S1": score["S1"], "S2": score["S2"], "S3": score["S3"], "Avg": score["Avg"], "model_wins": score["model_wins_by_turn"],
            "source": {s: sum(r["source"] == s for r in mine) for s in ("recorded_judgment", "judged_in_this_run", "generation_failed")},
            "unresolved": sum(r["parse_stage"] == "unresolved" for r in mine),
            "judged_in_this_run_winner_differs_from_recorded": sum(r["source"] == "judged_in_this_run" and r["winner"] != r.get("recorded_winner") for r in mine),
            "judged_in_this_run_win_differs_from_recorded": sum(r["source"] == "judged_in_this_run" and bool(r["model_wins"]) != bool(r.get("recorded_model_wins"))
                                                                 for r in mine)}
    C.atomic_json(out / "summary.json", summary)
    with open(out / "judge_raw.jsonl.tmp", "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
    (out / "judge_raw.jsonl.tmp").replace(out / "judge_raw.jsonl")
    (out / "DONE").write_text(C.utc() + "\n")
    print(json.dumps({"judge": model, "scores": {m: {k: round(v[k], 2) for k in ("S1", "S2", "S3", "Avg")} for m, v in summary["methods"].items()},
                      "sources": {m: v["source"] for m, v in summary["methods"].items()}, **rt.counters}, ensure_ascii=False), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True)
    p.add_argument("--model", choices=C.MODELS, required=True)
    args = p.parse_args()
    res = args.res.resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    if (res / "judge" / args.model / "DONE").exists():
        print(json.dumps({"judge": args.model, "status": "already complete"})); return
    judge_model(res, args.model)


if __name__ == "__main__":
    main()
