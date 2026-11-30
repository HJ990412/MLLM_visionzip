#!/usr/bin/env python3
"""ConvBench run with the uniform Ours: the frozen judge applied to Ours' answers, and the judge check (gate 7).

The judge is the one of the main experiment (docs/convbench_baseline_alignment.md): scripts/219 ``judge_model`` and
``Runtime`` (which use scripts/214 as it is) are called with this run's arm table -- Llama-3.1-8B-Instruct, BF16, greedy,
official prompts and pairwise positions, first-pass cap 2048, official extraction, official ``Rating:`` fallback,
unresolved = zero wins, denominator 577, view ``capN``.

  --model M     judge the committed main-phase Ours answers of model M, all 577 conversations, with an EMPTY cache of this
                run (<res>/judge_cache); no earlier judge cache is read
                -> <res>/judge/<M>/{judgments/ours/<row>.json, summary.json, judge_raw.jsonl, DONE}
  --check       gate 7: for the first conversations of the pilot list, judge again -- with an EMPTY cache -- the Ours answers
                the main experiment recorded (results/convbench_main_20261122T103401Z), and compare with the judgments
                recorded then: winner, parse stage, judgment text and extraction text, character for character
                -> <res>/gates/judge_check.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import convbench_uniform_common as UCC  # noqa: E402

C = UCC.C
SHOW = UCC.SHOW


def load_219():
    return UCC.load_with_common("_convbench_uniform_judge_base", "219_convbench_main_judge.py")


def check_conversations(res, index):
    """The conversations of gate 7: the first pilot conversations (index order of the pilot list)."""
    ordinals = list(C.PILOT_ORDINALS)[:UCC.JUDGE_CHECK_CONVERSATIONS]
    limit = C.dev_limit(res)
    if limit:
        ordinals = ordinals[:limit]
    return [index[o] for o in ordinals]


def compare_stage(old, new):
    """One re-judged stage against its recorded judgment.  -> (equal, difference record or None)."""
    same = {"winner": new["winner"] == old["winner"], "parse_stage": new["parse_stage"] == old["parse_stage"],
            "judgment_text": new["raw_response"] == old["raw_response"], "extraction_text": new["extraction_text"] == old["extraction_text"],
            "model_wins": new["model_wins"] == old["model_wins"]}
    if all(same.values()):
        return True, None
    a, b = old["raw_response"] or "", new["raw_response"] or ""
    first = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return False, {"judge_turn": old["judge_turn"], "equal": same, "winner": [old["winner"], new["winner"]],
                   "parse_stage": [old["parse_stage"], new["parse_stage"]], "output_tokens": [old["output_tokens"], new["output_tokens"]],
                   "text_lengths": [len(a), len(b)], "first_differing_character": first}


def recorded_judgments(model, source_row_index):
    """{judge turn: record} of the main experiment's Ours judgments for one conversation."""
    path = UCC.MAIN_RUN / "judge" / model / "judgments" / UCC.OURS / f"{source_row_index:04d}.json"
    return {r["judge_turn"]: r for r in json.loads(path.read_text(encoding="utf-8"))["records"]}


def check(res, J219, runtime_factory=None):
    """Gate 7.  ``runtime_factory(cache)`` -> object with ``stage`` and ``counters`` (tests pass a stub; default: the frozen judge)."""
    from mmimpress.convbench_judge import load_official_prompt_builder, load_pairwise, normalize_row
    res = Path(res)
    config = UCC.verify_freeze(res)
    out_path = res / "gates" / "judge_check.json"
    if out_path.exists():
        raise FileExistsError(f"{out_path} already recorded; a gate result is not judged again")
    J = J219.load_214()
    raw_rows, _ = C.load_index()
    convs = check_conversations(res, raw_rows)
    builder, _ = load_official_prompt_builder(J.SOURCE)
    extraction_builder = J.load_official_extraction_builder(J.SOURCE)
    cache = res / "gates" / "judge_check_cache"
    partial = res / "gates" / "judge_check.partial"
    if cache.exists() and any(cache.iterdir()) and not partial.exists():
        raise SystemExit("judge check cache is not empty")
    (res / "gates").mkdir(exist_ok=True)
    partial.write_text(C.utc() + "\n")      # an interrupted check continues from its own outputs only
    rt = runtime_factory(cache) if runtime_factory else J219.Runtime(J, cache, None, C.JUDGE_CAP)
    out = {"gate": "gate7_judge_reproduces_recorded_judgments", "models": {}, "conversations_per_model": len(convs),
           "recorded_run": str(UCC.MAIN_RUN.relative_to(ROOT)), "answers": "the Ours answers the main experiment recorded (PyramidKV-style allocation)",
           "criterion": "for every re-judged stage: winner, parse stage, judgment text and extraction text equal to the recorded judgment, "
                        "character for character",
           "cache": "empty at the start (no earlier judge cache is read)"}
    for model in C.MODELS:
        rows = [normalize_row(c) for c in convs]
        positions = load_pairwise(J.SOURCE, [r["source_row_index"] for r in rows])
        compared = equal = same_text = same_winner = 0
        differences, skipped = [], []
        for row in rows:
            doc = UCC.recorded_doc(model, row["conversation_id"])
            by = C.rows_by_key(doc)
            answers = [by[(UCC.OURS, t)]["prediction"] if UCC.ok(by.get((UCC.OURS, t))) else None for t in (1, 2, 3)]
            old = recorded_judgments(model, row["source_row_index"])
            if any(a is None for a in answers) or any(o.get("action") != "judge" for o in old.values()):
                skipped.append(row["conversation_id"])      # a recorded failed request: its judgment is not a plain re-judgeable stage
                continue
            for turn in J219.C_TURNS:
                new = rt.stage(builder, extraction_builder, row, answers, positions[row["source_row_index"]], turn)
                compared += 1
                good, diff = compare_stage(old[turn], new)
                equal += good
                same_text += new["raw_response"] == old[turn]["raw_response"]
                same_winner += new["winner"] == old[turn]["winner"]
                if diff:
                    differences.append(dict(diff, conversation_id=row["conversation_id"]))
        out["models"][model] = {"status": "PASS" if compared and equal == compared and not skipped else "FAIL",
                                "stage_judgments_compared": compared, "identical": equal, "identical_text": same_text, "same_winner": same_winner,
                                "differences": differences[:SHOW], "difference_count": len(differences), "skipped_conversations": skipped,
                                "conversation_ids": [r["conversation_id"] for r in rows]}
    out["judged_now"] = rt.counters["judged_now"]; out["cache_hits"] = rt.counters["cache_hits"]
    out["status"] = "PASS" if all(m["status"] == "PASS" for m in out["models"].values()) else "FAIL"
    out["config_sha256"] = config["_file_sha256"]; out["at_utc"] = C.utc()
    C.atomic_json(out_path, out)
    partial.unlink()
    print(json.dumps({"gate7": out["status"], **{m: {k: v for k, v in d.items() if k not in ("differences", "conversation_ids")}
                                                 for m, d in out["models"].items()}}, ensure_ascii=False), flush=True)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True)
    p.add_argument("--model", choices=C.MODELS)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    res = args.res.resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    UCC.verify_freeze(res)
    J219 = load_219()
    if args.check:
        doc = check(res, J219)
        sys.exit(0 if doc["status"] == "PASS" else 1)
    if args.model is None:
        p.error("--model or --check")
    assert C.MAIN_ROLES == [UCC.OURS]
    J219.judge_model(argparse.Namespace(res=res, model=args.model, cap=C.JUDGE_CAP, reuse_alignment_cache=False), J219.load_214())


if __name__ == "__main__":
    main()
