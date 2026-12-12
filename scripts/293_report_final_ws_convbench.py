#!/usr/bin/env python3
"""Report of the ConvBench run in the final configuration (scripts/290-292; contract docs/final_ws_convbench_contract.md).

  --res results/final_ws_convbench_<UTC>     -> report.md, report.json, arms.csv, paired.csv (whatever has finished)

The same tables as the MT-GQA reports of this work (scripts/289, whose pilot and gate tables are reused), with the
ConvBench quality: S1-S3 = stage win rates (%), Avg = their mean, denominator 577, an unresolved or missing judgment
earns zero wins.  Quality is computed from the judgments of this run's answers (scripts/292); the earlier values are
written next to them.  A measurement report: no verdict.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_convbench_common as FWC  # noqa: E402

C, FC = FWC.C, FWC.FC
f, ci = FC.f, FC.ci


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load("_final_ws_convbench_report289", "289_report_final_ws_mtgqa.py")      # pilot table, gate table
R.SPEC = dict(R.SPEC, dataset="ConvBench", quality="Avg (%)", quality_short="Avg", cluster="대화", pilot_name="파일럿 40대화", gate_name="4대화")
R.GATE_ROWS = (("requests_completed", "모든 요청이 완료됨"),) + tuple(R.GATE_ROWS)
STAGES, LABEL = FWC.STAGES, FWC.STAGE_LABEL
METHODS = FC.METHODS
CODE = ("`scripts/290_eval_final_ws_convbench.py`, `scripts/291_validate_final_ws_convbench.py`, `scripts/292_final_ws_convbench_judge.py`, "
        "`scripts/293_report_final_ws_convbench.py`, `scripts/final_ws_convbench_common.py`, `scripts/run_final_ws_convbench.sh`")


# ------------------------------------------------------------------ inputs
def phase_times(res, model, phase):
    starts = [e for e in C.read_jsonl(res / "process_log.jsonl") if e.get("model") == model and e.get("phase") == phase]
    done = C.read_json(C.phase_dir(res, model, phase) / "DONE.json")
    if not starts or not done:
        return None
    import calendar, time
    t = lambda s: calendar.timegm(time.strptime(s, "%Y-%m-%dT%H:%M:%SZ"))      # noqa: E731
    return {"started_utc": starts[0]["at_utc"], "finished_utc": done["finished_utc"], "hours": (t(done["finished_utc"]) - t(starts[0]["at_utc"])) / 3600,
            "requests": done.get("requests"), "process_starts": len(starts)}


def writes(res, model):
    p = res / "ssd_samples.jsonl"
    if not p.exists():
        return {}
    rows = [r for r in C.read_jsonl(p) if r.get("run_written_bytes") is not None]
    out = {}
    for ph in FWC.PHASES:
        start = [r["run_written_bytes"] for r in rows if r["label"] == f"{model}_{ph}_process_start"]
        end = [r["run_written_bytes"] for r in rows if r["label"] == f"after_{model}_{ph}_phase"]
        if start and end:
            out[ph] = max(end) - min(start)
    tests = [r["run_written_bytes"] for r in rows if r["label"] == "after_tests"]
    if tests:
        out["tests"] = min(tests)
    out["run_total"] = max(r["run_written_bytes"] for r in rows) if rows else 0
    return out


def base(res, model):
    config = json.loads((res / "config.json").read_text())
    g = lambda name: FC.read_json(res / "gates" / model / f"{name}.json")      # noqa: E731
    index, _ = C.load_index()
    return {"res": res, "name": res.name, "model": model, "label": FWC.MODEL_LABEL[model], "config": config, "cfg": config["models"][model], "index": index,
            "gates": {"tests": FC.read_json(res / "gates" / "tests.json"), "gate": g("gate_gate"), "dev": g("gate_pilot"), "admission": g("admission"),
                      "main_comparison": g("main_comparison")},
            "prerun": (FC.read_json(res / "prerun.json", {}).get("models") or {}).get(model, {})}


def with_scores(cells, wins):
    """Records with ``score`` = the stage win of their turn (T1 -> S1, T2 -> S2, T3 -> S3); 0.0 where there is no judgment."""
    return {k: dict(r, score=float(wins.get((k[0], STAGES[k[1] - 1]), 0.0))) for k, r in cells.items()}


def stage_scores(wins, convs, denominator):
    out = {LABEL[s]: 100.0 * sum(wins.get((c, s), 0.0) for c in convs) / denominator for s in STAGES}
    out["Avg"] = sum(out.values()) / 3
    return out


def quality_paired(wa, wb, convs):
    """a - b in S1, S2, S3 and Avg (pp), conversations resampled (an unresolved or missing judgment = 0)."""
    A = np.array([[wa.get((c, s), 0.0) for s in STAGES] for c in convs])
    B = np.array([[wb.get((c, s), 0.0) for s in STAGES] for c in convs])
    D = 100.0 * (A - B)
    out = {"clusters": len(convs), "diff": float(D.mean()), "diff_ci95": None, "mean_a": float(100 * A.mean()), "mean_b": float(100 * B.mean()),
           "stages": {LABEL[s]: {"diff": float(D[:, j].mean()), "diff_ci95": None} for j, s in enumerate(STAGES)}}
    if len(convs) >= 2:
        samples = FC._resample(len(convs), lambda i: D[i].mean(axis=1))      # (batch, 3)
        out["diff_ci95"] = FC._ci(samples.mean(axis=1))
        for j, s in enumerate(STAGES):
            out["stages"][LABEL[s]]["diff_ci95"] = FC._ci(samples[:, j])
    return out


def earlier_wins(model, method, index_rows):
    out = {}
    for conv in index_rows:
        for turn, r in FWC.earlier_judgments(model, method, conv["source_row_index"]).items():
            if turn in STAGES:
                out[(conv["conversation_id"], turn)] = float(bool(r.get("model_wins")))
    return out


# ------------------------------------------------------------------- pilot
def pilot(B):
    res, model = B["res"], B["model"]
    if not C.phase_complete(res, model, "pilot"):
        return None
    convs = [c["conversation_id"] for c in C.phase_conversations(res, model, "pilot", B["index"])]
    cells, docs, failed = FWC.committed(res, model, "pilot", convs)
    specs, roles = B["cfg"]["gpu_copy_arms"], FWC.ROLES
    if failed or any(len(cells.get(r, {})) != len(convs) * 3 for r in FWC.PILOT_ROLES):
        return {"incomplete": True, "failed_rows": len(failed), "images": len(docs), "dialogues": len(convs)}
    zero = lambda c: {k: dict(r, score=0.0) for k, r in c.items()}      # noqa: E731  (pilot answers are not judged)
    arm = {r: zero(cells[r]) for r in FWC.PILOT_ROLES}
    old = {m: zero(c) for m, c in FWC.earlier_cells(model, convs).items()}
    arms = {a: dict(FC.arm_summary(arm[a]), quality=None, display=specs[a]["display"], role=specs[a]["role"], method=specs[a]["method"],
                    backend_arm=specs[a]["backend_arm"]) for a in FWC.PILOT_ROLES}
    earlier = {m: dict(FC.arm_summary(c), quality=None) for m, c in old.items()}
    split = {}
    for fam, method in (("fullload", "FullLoad"), ("hyperinfer", "HyperInfer"), ("ours", "Ours")):
        r = roles[fam]
        fin, host, conv = arm[r["final"]], arm[r["main_thread"]], arm[r["gpuconv"]]
        split[method] = {"final_vs_main_thread": FC.paired(fin, host), "gpuconv_vs_main_thread": FC.paired(conv, host),
                         "final_vs_gpuconv": FC.paired(fin, conv), "repeat_vs_final": FC.paired(arm[r["repeat"]], fin),
                         "main_thread_vs_earlier_record": FC.paired(host, old[method]),
                         "tokens_equal_main_thread": FC.compare(fin, host, ("tokens",))["mismatch_count"] == 0}
    final = {m: arm[a] for m, a in FWC.FINAL.items()}
    final["ReComp"] = arm[FWC.RECOMP]
    host = {"FullLoad": arm["fullload"], "HyperInfer": arm["hyperinfer"], "Ours": arm["ours"], "ReComp": final["ReComp"]}
    ratios = {f"{a}/{b}": {"final": FC.paired(final[a], final[b]), "main_thread": FC.paired(host[a], host[b])} for a, b in FC.RATIO_PAIRS}
    return {"images": len(docs), "dialogues": len(convs), "requests": sum(len(c) for c in arm.values()), "arms": arms, "recomp_arm": FWC.RECOMP,
            "earlier_same_images": earlier, "split": split, "ratios": ratios,
            "hyperinfer": {a: FC.hyper_summary(arm[a]) for a in FWC.PILOT_ROLES if specs[a]["family"] == "hyperinfer" and specs[a]["role"] != "gate"},
            "recomp_vs_earlier_record": FC.paired(final["ReComp"], old["ReComp"]), "times": phase_times(res, model, "pilot"),
            "gate_times": phase_times(res, model, "gate"),
            "generated_tokens_per_request": float(np.mean([r["generated_tokens"] for c in arm.values() for r in c.values()]))}


# ------------------------------------------------------------------- final
def final(B):
    res, model = B["res"], B["model"]
    if not C.phase_complete(res, model, "main") or not (res / "judge" / model / "DONE").exists():
        return None
    convs = [c["conversation_id"] for c in C.phase_conversations(res, model, "main", B["index"])]
    rows = [c for c in B["index"] if c["conversation_id"] in set(convs)]
    cells, docs, failed = FWC.committed(res, model, "main", convs)
    old_cells = FWC.earlier_cells(model, convs)
    judged = [json.loads(line) for line in (res / "judge" / model / "judge_raw.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    summary = json.loads((res / "judge" / model / "summary.json").read_text())
    plan = FC.read_json(res / "judge" / model / "plan.json", {})
    denominator = summary["denominator"]
    win_new = {m: FWC.wins([r for r in judged if r["role"] == role]) for m, role in FWC.FINAL.items()}
    win_old = {m: earlier_wins(model, m, rows) for m in METHODS}
    new = {m: with_scores(cells.get(role, {}), win_new[m]) for m, role in FWC.FINAL.items()}
    old = {m: with_scores(old_cells[m], win_old[m]) for m in METHODS}
    arms = {}
    for m in METHODS:
        e = dict(FC.arm_summary(old[m]), **stage_scores(win_old[m], convs, denominator))
        e["quality"] = e["Avg"]
        n = None
        if m in new:
            n = dict(FC.arm_summary(new[m]), **stage_scores(win_new[m], convs, denominator))
            n["quality"] = n["Avg"]
            n["generated_tokens_mean"] = float(np.mean([r["generated_tokens"] for r in new[m].values()]))
            assert all(abs(n[k] - summary["methods"][m][k]) < 1e-9 for k in ("S1", "S2", "S3", "Avg")), m
        e["generated_tokens_mean"] = float(np.mean([r["generated_tokens"] for r in old[m].values()]))
        arms[m] = {"earlier": e, "this_run": n, "earlier_run": str(FWC.EARLIER[m][0].relative_to(ROOT)), "earlier_role": FWC.EARLIER[m][1]}
    cells_q = dict(new, ReComp=old["ReComp"])
    wins_q = dict(win_new, ReComp=win_old["ReComp"])
    paired = {}
    for a, b in FC.QUALITY_PAIRS:
        keys = sorted(k for k in cells_q[a] if k[1] > 1 and k in cells_q[b])
        paired[f"{a}-{b}"] = {"a": a, "b": b, "b_is_earlier_record": b == "ReComp", "quality": quality_paired(wins_q[a], wins_q[b], convs),
                              "ttft": FC.paired(cells_q[a], cells_q[b], keys=keys)}
    vs_ttft = {m: FC.paired(new[m], old[m]) for m in new}
    vs_quality = {m: quality_paired(win_new[m], win_old[m], convs) for m in new}
    fu = lambda m, key: [c[key] for c in FC.followups(new[m]) if c.get(key) is not None]      # noqa: E731
    return {"images": len(docs), "dialogues": len(convs), "requests": sum(len(c) for c in new.values()), "denominator": denominator, "arms": arms,
            "paired": paired, "vs_earlier_ttft": vs_ttft, "vs_earlier_quality": vs_quality,
            "hyperinfer": {"this_run": FC.hyper_summary(new["HyperInfer"]), "earlier": FC.hyper_summary(old["HyperInfer"])},
            "hook_ms": {m: float(np.mean(fu(m, "hook_ms"))) for m in new}, "prefill_ms": {m: float(np.mean(fu(m, "prefill_ms"))) for m in new},
            "peak_gpu_gib": {m: float(max(c["peak_alloc"] or 0 for c in FC.followups(new[m])) / 2**30) for m in new},
            "turn1": {"ttft_mean_ms": float(np.mean([c["ttft"] for k, c in new["FullLoad"].items() if k[1] == 1]))},
            "input_tokens": {"mean": float(np.mean([c["input_tokens"] for c in FC.followups(new["Ours"])])),
                             "max": int(max(c["input_tokens"] for c in FC.followups(new["Ours"])))},
            "judge": {"plan": plan, "methods": {m: {k: summary["methods"][m][k] for k in ("source", "unresolved", "judged_in_this_run_winner_differs_from_recorded",
                                                                                         "judged_in_this_run_win_differs_from_recorded")} for m in new},
                      "judged_now": summary.get("judged_now"), "extractions_now": summary.get("extractions_now"),
                      "check": FC.read_json(res / "judge" / "judge_check.json")},
            "failed_rows": failed, "times": phase_times(res, model, "main"), "comparison": B["gates"]["main_comparison"]}


def final_lines(B, F):
    L = []
    if F is None:
        adm = B["gates"]["admission"]
        if adm is not None and adm["status"] != "PASS":
            L += [f"**본실험은 시작하지 않았다.** gate FAIL: {', '.join(adm['failed'])} (아래 gate 표).", ""]
        else:
            L += ["본실험(또는 판정)이 끝나지 않았다.", ""]
        return L
    t = F["times"]
    L += [f"#### 본실험 (대화 {F['dialogues']:,}개, 요청 {F['requests']:,}건)", "",
          f"{t['started_utc']} – {t['finished_utc']} ({t['hours']:.2f}시간), 프로세스 시작 {t['process_starts']}회.", "",
          "| 방법 | S1 | S2 | S3 | Avg (이번 실행) | Avg (기존 기록) | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        a = F["arms"][m]
        e, n = a["earlier"], a["this_run"]
        if n is None:
            L.append(f"| {m} (기존 기록, {e['measured_utc']}) | {f(e['S1'], 2)} | {f(e['S2'], 2)} | {f(e['S3'], 2)} | — | {f(e['Avg'], 2)} | — | — | — | "
                     f"{f(e['ttft_mean_ms'])} (p50 {f(e['ttft_p50_ms'])}, p95 {f(e['ttft_p95_ms'])}) | {f(e['ssd_mb_per_followup'], 2)} | {f(e['read_calls_per_followup'])} |")
        else:
            L.append(f"| {'**Ours**' if m == 'Ours' else m} | {f(n['S1'], 2)} | {f(n['S2'], 2)} | {f(n['S3'], 2)} | {f(n['Avg'], 2)} | {f(e['Avg'], 2)} | "
                     f"{f(n['ttft_mean_ms'])} | {f(n['ttft_p50_ms'])} | {f(n['ttft_p95_ms'])} | {f(e['ttft_mean_ms'])} ({e['measured_utc']}) | "
                     f"{f(n['ssd_mb_per_followup'], 2)} | {f(n['read_calls_per_followup'])} |")
    L += ["", f"S1–S3는 단계별 승률(%), Avg는 그 평균이다(분모 {F['denominator']}, 판정이 정해지지 않았거나 없으면 0승). TTFT·SSD·읽기 호출은 followup(T2, T3) 요청의 값이다. "
          f"ReComp는 SSD를 읽지 않아 다시 재지 않았다: ReComp 행은 기존 기록의 값이다. T1은 모든 방법이 픽셀부터 계산한다(이번 실행 T1 TTFT 평균 {f(F['turn1']['ttft_mean_ms'])} ms). "
          f"followup 입력 길이는 평균 {f(F['input_tokens']['mean'], 0)} 토큰(최대 {F['input_tokens']['max']:,}).", "",
          "| 비교 (대화 단위 bootstrap 95% CI) | Avg 차이 (pp) | S1 | S2 | S3 | TTFT 차이 (ms) | TTFT 비율 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, p in F["paired"].items():
        tag = " (ReComp는 기존 기록)" if p["b_is_earlier_record"] else ""
        q = p["quality"]
        L.append(f"| {p['a']} − {p['b']}{tag} | {ci(q['diff'], q['diff_ci95'], 2)} | " + " | ".join(ci(q["stages"][s]["diff"], q["stages"][s]["diff_ci95"], 2) for s in ("S1", "S2", "S3"))
                 + f" | {ci(p['ttft']['diff'], p['ttft']['diff_ci95'], 1)} | {p['a']}/{p['b']} {ci(p['ttft']['ratio'], p['ttft']['ratio_ci95'], 3, False)} |")
    L += ["", "이번 실행과 같은 방법의 기존 기록(같은 대화·턴):", "",
          "| 방법 | TTFT 평균: 기존 → 이번 (ms) | 차이 (ms) [95% CI] | 비율 | Avg: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 기존 판정을 쓴 단계 | 새로 판정한 단계 | 그중 승패가 기존과 달라진 단계 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    comp = (F["comparison"] or {}).get("methods", {})
    for m, p in F["vs_earlier_ttft"].items():
        c = comp.get(m, {}).get("token_mismatches", {})
        j = F["judge"]["methods"][m]
        a = F["arms"][m]
        L.append(f"| {m} | {f(p['mean_b'])} → {f(p['mean_a'])} | {ci(p['diff'], p['diff_ci95'], 1)} | {f(p['ratio'], 3)} | {f(a['earlier']['Avg'], 2)} → {f(a['this_run']['Avg'], 2)} | "
                 f"{c.get('mismatches', 0):,} / {c.get('requests', 0):,} | {j['source']['recorded_judgment']:,} | {j['source']['judged_in_this_run']:,} | "
                 f"{j['judged_in_this_run_win_differs_from_recorded']:,} |")
    chk = F["judge"]["check"]
    L += ["", "판정: 이번 실행의 답으로 만든 판정 입력(공식 프롬프트)이 기존 판정의 입력과 같으면 기존 판정을 쓰고, 다르면 `docs/convbench_baseline_alignment.md`의 판정기로 "
          "빈 cache에서 새로 판정했다." + (f" 새 판정 전에 판정기가 기존 판정을 재현하는지 확인했다(기록용, gate 아님): {chk['status']} ("
                                    + "; ".join(f"{FWC.MODEL_LABEL[k]} {v['identical']} / {v['stage_judgments_compared']}" for k, v in chk["models"].items()) + ")."
                                    if chk else " 새로 판정한 단계가 없어 판정 모델은 불러오지 않았다." if not sum(j["source"]["judged_in_this_run"] for j in F["judge"]["methods"].values()) else ""), ""]
    h, he = F["hyperinfer"]["this_run"], F["hyperinfer"]["earlier"]
    L += ["| HyperInfer | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms/followup) | prefetch한 양 (MB) | 읽고 쓰지 않은 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) | probe 읽기 (MB) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, x in (("이번 실행 (최종 구성)", h), ("기존 기록", he)):
        if x:
            L.append(f"| {label} | {f(100 * x['fallback_rate'])}% | {f(x['mean_jaccard'], 3)} | {f(100 * x['prefetch_fill'])}% | {f(x['hook_ms'])} | {f(x['prefetched_mb'], 2)} | "
                     f"{f(x['wasted_mb'], 2)} | {f(x['sync_mb'], 2)} | {f(x['probe_mb'], 2)} |")
    L += ["", f"HyperInfer hook 안(이번 실행, ms/followup): 선택 계산 {f(h['select_ms'])}, 빠진 K·V 동기 읽기 {f(h['sync_read_ms'])}, GPU 적재 {f(h['gpu_load_ms'])}, "
          f"GPU 동기화 대기 {f(h['sync_wait_ms'])}. hook 시간: FullLoad {f(F['hook_ms']['FullLoad'])}, Ours {f(F['hook_ms']['Ours'])} ms. "
          "GPU 메모리 최대 할당: " + ", ".join(f"{m} {f(v, 2)} GiB" for m, v in F["peak_gpu_gib"].items()) + ".", ""]
    c = F["comparison"]
    if c:
        ex = c["execution"]
        rb = "; ".join(f"{m} {x['read_bytes']['mismatch_count']:,} / {x['read_bytes']['requests'] * 2 // 3:,}" for m, x in c["methods"].items())
        t1 = c["turn1_tokens_identical_across_the_three_arms"]
        L += [f"- **실패한 요청·재시작·불일치.** commit된 행 가운데 실패한 요청 {ex['failed_requests_in_committed_rows']}건(실패한 요청이 있는 대화 {ex['conversations_with_a_failed_request']}개), "
              f"본실험 프로세스 시작 {ex['process_starts']}회(재시작 {ex['restarts']}회), 처음부터 다시 돈 대화 시도 {ex['abandoned_attempt_count']}건. "
              "기존 기록과 생성 토큰이 다른 요청(T1–T3): " + ", ".join(f"{m} {x['token_mismatches']['mismatches']:,} / {x['token_mismatches']['requests']:,}" for m, x in c["methods"].items())
              + f". followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): {rb}. "
              f"T1 생성 토큰이 세 arm에서 다른 대화 {t1['mismatch_count']:,} / {t1['conversations']:,}.", ""]
    return L


def cost_lines(B, P, F):
    pre, w = B["prerun"], writes(B["res"], B["model"])
    L = ["#### 소요 시간과 장치 쓰기", ""]
    if pre:
        r, e, d = pre["expected_requests"], pre["expected_ssd_write"], pre["expected_duration"]
        L.append(f"- 실행 전 예상: 요청 {sum(r.values()):,}건, 판정 제외 {d['total_hours_without_judge']:.1f}시간(판정은 답이 달라진 단계만: 0 – {d['judge_hours_upper_bound']:.1f}시간), "
                 f"장치 쓰기 {e['total_tb']:.3f} TB (gate {e['bytes']['gate'] / 1e9:.1f} GB, 파일럿 {e['bytes']['pilot'] / 1e9:.1f} GB, 본실험 {e['bytes']['main'] / 1e9:.1f} GB).")
    parts = []
    for ph, label in (("gate", "gate"), ("pilot", "파일럿"), ("main", "본실험")):
        t = phase_times(B["res"], B["model"], ph)
        if t:
            parts.append(f"{label} {t['hours']:.2f}시간" + (f" / {w[ph] / 1e9:.1f} GB" if ph in w else ""))
    if parts:
        L.append("- 실제: " + ", ".join(parts) + " (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.")
    return L + [""]


def header(res, config):
    e = config["earlier_runs"]
    return ["# ConvBench × LLaVA-NeXT-7B · LLaVA-1.5-7B: 최종 구성(`gpu_copy=\"worker_stream\"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours", "",
            f"실행 `{res.name}`, 계약 `{config['contract']}` (SHA-256 `{config['contract_sha256'][:12]}…`, 실행 전 동결). 측정 보고이며 판정은 두지 않는다.", "",
            "- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. "
            "arm은 MT-GQA 재측정(scripts/287)과 같은 16개이고, 요청은 62절의 `Backend.dispatch`(scripts/276)를 그대로 거친다. 방법 코드는 더하지 않았다.",
            "- **그 밖의 조건**은 README 54절(ConvBench 최신 본실험)과 같다: 대화 577개, 턴 3개, `max_new_tokens` 1024, 공식 토큰 id, 세 arm을 대화마다 번갈아 실행. "
            "IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.",
            f"- **기존 기록**: ReComp·FullLoad `{e['convbench_main']['run']}` (2026-11-22 – 24); HyperInfer `{e['convbench_hyperinfer']['run']}` (2026-11-25; 판정은 답이 같은 IMPRESS의 기록); "
            f"Ours `{e['convbench_uniform']['run']}` (2026-11-30).", ""]


def write_csv(res, finals):
    with (res / "arms.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "method", "source", "measured_utc", "followup_requests", "quality", "quality_earlier_record", "S1", "S2", "S3",
                    "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ttft_mean_ms_earlier_record", "earlier_record_measured_utc", "ssd_mb_per_followup",
                    "read_calls_per_followup"])
        for label, F in finals:
            for m in METHODS:
                a = F["arms"][m]
                e, n = a["earlier"], a["this_run"]
                x = n or e
                w.writerow([label, "ConvBench", m, "this run (final configuration)" if n else "earlier record", x["measured_utc"], x["requests"],
                            f"{x['Avg']:.4f}", f"{e['Avg']:.4f}", f"{x['S1']:.4f}", f"{x['S2']:.4f}", f"{x['S3']:.4f}",
                            f"{x['ttft_mean_ms']:.3f}", f"{x['ttft_p50_ms']:.3f}", f"{x['ttft_p95_ms']:.3f}", f"{e['ttft_mean_ms']:.3f}", e["measured_utc"],
                            f"{x['ssd_mb_per_followup']:.3f}", f"{x['read_calls_per_followup']:.3f}"])
    with (res / "paired.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "a", "b", "b_is_earlier_record", "clusters", "followup_requests", "quality_diff", "quality_diff_ci_low", "quality_diff_ci_high",
                    "ttft_diff_ms", "ttft_diff_ci_low", "ttft_diff_ci_high", "ttft_ratio", "ttft_ratio_ci_low", "ttft_ratio_ci_high",
                    "S1_diff", "S1_ci_low", "S1_ci_high", "S2_diff", "S2_ci_low", "S2_ci_high", "S3_diff", "S3_ci_low", "S3_ci_high"])
        for label, F in finals:
            for p in F["paired"].values():
                qd, td = p["quality"], p["ttft"]
                st = [x for s in ("S1", "S2", "S3") for x in (f"{qd['stages'][s]['diff']:.4f}", f"{qd['stages'][s]['diff_ci95'][0]:.4f}", f"{qd['stages'][s]['diff_ci95'][1]:.4f}")]
                w.writerow([label, "ConvBench", p["a"], p["b"], int(p["b_is_earlier_record"]), td["clusters"], td["requests"],
                            f"{qd['diff']:.4f}", f"{qd['diff_ci95'][0]:.4f}", f"{qd['diff_ci95'][1]:.4f}", f"{td['diff']:.3f}", f"{td['diff_ci95'][0]:.3f}",
                            f"{td['diff_ci95'][1]:.3f}", f"{td['ratio']:.5f}", f"{td['ratio_ci95'][0]:.5f}", f"{td['ratio_ci95'][1]:.5f}"] + st)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", required=True)
    a = ap.parse_args()
    res = (ROOT / a.res if not Path(a.res).is_absolute() else Path(a.res)).resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    config = json.loads((res / "config.json").read_text())
    L = header(res, config)
    out, finals = {}, []
    for model in C.MODELS:
        B = base(res, model)
        P, F = pilot(B), final(B)
        L += [f"## {B['label']}", "", "### 결과", ""] + final_lines(B, F)
        if P is not None and P.get("incomplete"):
            L += ["### 파일럿", "", f"파일럿에 실패한 요청이 있다({P['failed_rows']}건): 표를 만들지 않았다.", ""]
        else:
            L += R.pilot_lines(B, P, "###")
            if P is not None:
                L += [f"파일럿의 답은 판정하지 않았다(품질 칸은 비워 둔다; gate 1이 PASS이면 모든 arm의 답이 기존 기록과 같다). 요청당 생성 토큰 평균 {f(P['generated_tokens_per_request'])}개.", ""]
        L += ["### gate", ""] + R.gate_table(B) + [""]
        adm = B["gates"]["admission"]
        if adm:
            L += [f"admission: **{adm['status']}**" + (f" (FAIL: {', '.join(adm['failed'])}) — 이 조합의 본실험은 시작하지 않는다." if adm["status"] != "PASS" else ""), ""]
        L += cost_lines(B, P, F)
        out[model] = {"label": B["label"], "final": F, "pilot": P, "gates": {k: (v or {}).get("status") for k, v in B["gates"].items()}, "prerun": B["prerun"],
                      "writes_bytes": writes(res, model)}
        if F is not None:
            finals.append((B["label"], F))
    L += [f"코드: {CODE} (`mmimpress/gpu_copy.py`는 62절의 파일 그대로). 드라이버 `{FWC.DRIVER} results/{res.name}`.", ""]
    (res / "report.md").write_text("\n".join(L) + "\n")
    FC.write_json(res / "report.json", {"run": res.name, "dataset": "ConvBench", "models": out, "written_at_utc": FC.utc()})
    if finals:
        write_csv(res, finals)
    print(json.dumps({"report": str(res / "report.md"), "models_with_main": [x[0] for x in finals]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
