#!/usr/bin/env python3
"""Report of an MT-GQA run in the final configuration (scripts/287):

  pilot --run runs/final_ws_mtgqa_<model>_<UTC>     results/<run>/pilot_report.md, pilot.json   (gate 4 images + DEV 40)
  final --run ...                                   results/<run>/report.md, arms.csv, paired.csv, report.json

Reads committed rows only.  FullLoad, HyperInfer and Ours are this run's main phase; ReComp is the earlier
main-run record of the same image, dialogue and turn (its date is written next to it).  Quality is computed from
this run's answers; the earlier values are written next to them.  A measurement report: no verdict.

The MT-VQA report (scripts/295) loads this file and replaces ``SPEC``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_common as FC  # noqa: E402

f, ci = FC.f, FC.ci
SPEC = {"dataset": "MT-GQA", "run_prefix": {"l15": "final_ws_mtgqa_l15_", "next": "final_ws_mtgqa_next_"},
        "quality": "followup EM (%)", "quality_short": "EM", "quality_unit": "pp", "scale": 100.0, "digits": 2,
        "cluster": "이미지", "pilot_name": "DEV 40장", "gate_name": "4장",
        "driver": "scripts/run_final_ws_mtgqa.sh", "contract": "docs/final_ws_mtgqa_{model}_contract.md",
        "code": "`scripts/287_eval_final_ws_mtgqa.py`, `scripts/288_validate_final_ws_mtgqa.py`, `scripts/289_report_final_ws_mtgqa.py`, "
                "`scripts/final_ws_common.py`, `scripts/run_final_ws_mtgqa.sh`"}
GATE_ROWS = (("0_every_arm_ran_with_its_configuration", "0. 모든 arm이 자기 구성으로 실행됨"),
             ("1_tokens_equal_the_earlier_main_run", "1. 생성 토큰 = 기존 본실험 기록 (모든 arm, T1–T3)"),
             ("2_read_bytes_equal_the_earlier_main_run", "2. 읽기 바이트 = 기존 기록 (HyperInfer: 선택에 필요한 K·V 바이트, probe 읽기)"),
             ("3_fullload_nan_before_copy", "3. NaN 주입: FullLoad"), ("3_hyperinfer_nan_before_copy", "3. NaN 주입: HyperInfer"),
             ("3_ours_nan_before_copy", "3. NaN 주입: Ours"),
             ("4_fullload_second_execution", "4. 두 번 실행 동일: FullLoad"), ("4_hyperinfer_second_execution", "4. 두 번 실행 동일: HyperInfer"),
             ("4_ours_second_execution", "4. 두 번 실행 동일: Ours"))


def model_of(run):
    name = Path(run).name
    for m, prefix in SPEC["run_prefix"].items():
        if name.startswith(prefix):
            return m
    raise SystemExit(f"not a run of this report: {name}")


def base(run):
    run = Path(run)
    model = model_of(run)
    config = json.loads((run / "config.json").read_text())
    cfg = config["models"][model]
    manifest = json.loads((run / "manifest.json").read_text())
    res = ROOT / "results" / run.name
    gates = {n: FC.read_json(run / "gates" / f"{n}.json") for n in ("tests", "gate", "dev", "admission", "main_comparison")}
    return {"run": run, "name": run.name, "model": model, "label": cfg["label"], "config": config, "cfg": cfg, "manifest": manifest,
            "sub": run / cfg["directory"], "res": res, "gates": gates, "prerun": FC.read_json(res / "prerun.json", {}),
            "status": FC.read_json(res / "status.json", {})}


def earlier_cells(B, images):
    out = {}
    for method, e in B["cfg"]["earlier_records"].items():
        recs, _ = FC.committed(ROOT / e["run"] / e["directory"], "main", set(images), {e["arm"]})
        out[method] = FC.of_method(recs, e["arm"])
    return out


def phase_done(B, phase):
    d = FC.read_json(B["sub"] / f"{phase}_execution_complete.json")
    return bool(d and d.get("status") == "PASS")


def phase_times(B, phase):
    starts = sorted(B["sub"].glob(f"{phase}_start_*.json"))
    done = FC.read_json(B["sub"] / f"{phase}_execution_complete.json")
    if not starts or not done:
        return None
    s = json.loads(starts[0].read_text())["started_unix"]
    return {"started_utc": FC.utc(s), "finished_utc": FC.utc(done["finished_unix"]), "hours": (done["finished_unix"] - s) / 3600,
            "requests": done.get("requests"), "process_starts": len(starts)}


def writes(B):
    """Device writes between the driver's samples (bytes): per phase (from the first process start of the phase to
    the sample after it), the test suites, and the whole run."""
    p = B["run"] / "ssd_samples.jsonl"
    if not p.exists():
        return {}
    rows = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("run_written_bytes") is not None]
    out = {}
    for ph in ("gate", "dev", "main"):
        start = [r["run_written_bytes"] for r in rows if r["label"] == f"{ph}_process_start"]
        end = [r["run_written_bytes"] for r in rows if r["label"] == f"after_{ph}_phase"]
        if start and end:
            out[ph] = max(end) - min(start)
    tests = [r["run_written_bytes"] for r in rows if r["label"] == "after_tests"]
    if tests:
        out["tests"] = min(tests)
    out["total"] = max(r["run_written_bytes"] for r in rows) if rows else 0
    return out


# ------------------------------------------------------------------ pilot
def pilot(B):
    if not phase_done(B, "dev"):
        return None
    cfg, specs, roles = B["cfg"], B["cfg"]["gpu_copy_arms"], B["cfg"]["roles"]
    recs, commits = FC.committed(B["sub"], "dev")
    arm = {a: FC.of_method(recs, a) for a in specs}
    old = earlier_cells(B, B["manifest"]["phase_images"]["dev"])
    sc = SPEC["scale"]
    arms = {a: dict(FC.arm_summary(arm[a], sc), display=s["display"], role=s["role"], method=s["method"]) for a, s in specs.items()}
    earlier = {m: FC.arm_summary(c, sc) for m, c in old.items()}
    split = {}
    for fam, method in (("fullload", "FullLoad"), ("hyperinfer", "HyperInfer"), ("ours", "Ours")):
        r = roles[fam]
        fin, host, conv = arm[r["final"]], arm[r["main_thread"]], arm[r["gpuconv"]]
        split[method] = {"final_vs_main_thread": FC.paired(fin, host), "gpuconv_vs_main_thread": FC.paired(conv, host),
                         "final_vs_gpuconv": FC.paired(fin, conv), "repeat_vs_final": FC.paired(arm[r["repeat"]], fin),
                         "main_thread_vs_earlier_record": FC.paired(host, old[method]),
                         "tokens_equal_main_thread": FC.compare(fin, host, ("tokens",))["mismatch_count"] == 0}
    final = {m: arm[a] for m, a in cfg["final"].items()}
    final["ReComp"] = arm[roles["recompute"]["reference"]]
    host = {"FullLoad": arm[roles["fullload"]["main_thread"]], "HyperInfer": arm[roles["hyperinfer"]["main_thread"]],
            "Ours": arm[roles["ours"]["main_thread"]], "ReComp": final["ReComp"]}
    ratios = {f"{a}/{b}": {"final": FC.paired(final[a], final[b]), "main_thread": FC.paired(host[a], host[b])} for a, b in FC.RATIO_PAIRS}
    quality = {f"{a}-{b}": FC.paired(final[a], final[b], "score", sc) for a, b in FC.QUALITY_PAIRS}
    return {"images": len(commits), "dialogues": len(B["manifest"]["phase_dialogue_ids"]["dev"]), "requests": len(recs), "arms": arms,
            "earlier_same_images": earlier, "split": split, "ratios": ratios, "quality": quality,
            "hyperinfer": {a: FC.hyper_summary(arm[a]) for a, s in specs.items() if s["family"] == "hyperinfer" and s["role"] != "gate"},
            "recomp_vs_earlier_record": FC.paired(final["ReComp"], old["ReComp"]), "times": phase_times(B, "dev"),
            "gate_times": phase_times(B, "gate")}


def gate_table(B):
    lines = ["| gate | " + SPEC["gate_name"] + " | " + SPEC["pilot_name"] + " |", "|---|---|---|"]

    def cell(doc, key):
        if doc is None:
            return "실행 안 됨"
        g = doc["gates"].get(key)
        if g is None:
            return "—"
        if "arms" in g:
            n = sum(a["requests"] for a in g["arms"].values())
            return f"{g['status']} (요청 {n - g['mismatch_count']:,} / {n:,})"
        extra = f", 검사 실패 {g['check_failures']}" if g.get("check_failures") else ""
        return f"{g['status']} (요청 {g['requests'] - g['mismatch_count']:,} / {g['requests']:,}{extra})"

    for key, label in GATE_ROWS:
        lines.append(f"| {label} | {cell(B['gates']['gate'], key)} | {cell(B['gates']['dev'], key)} |")
    t = B["gates"]["tests"]
    if t is None:
        lines.append("| 5. 기존 테스트에 새 실패 없음 | 실행 안 됨 | |")
    else:
        d = ", ".join(f"transformers {s['transformers']}: {s['ran']:,}개 중 새 실패 {len(s['new_failures'])}" for s in t["suites"])
        lines.append(f"| 5. 기존 테스트에 새 실패 없음 | {t['status']} ({d}) | (같은 결과) |")
    return lines


def pilot_lines(B, P, level="##"):
    q, d = SPEC["quality_short"], SPEC["digits"]
    L = [f"{level} 파일럿 ({SPEC['pilot_name']}, arm 16개를 대화마다 번갈아 실행)", ""]
    if P is None:
        return L + ["파일럿 단계가 끝나지 않았다.", ""]
    L += [f"{SPEC['cluster']} {P['images']}개, " + ("" if SPEC['cluster'] == "대화" else f"대화 {P['dialogues']:,}개, ") + f"요청 {P['requests']:,}건"
          + (f", {P['times']['started_utc']} – {P['times']['finished_utc'][11:]} ({P['times']['hours']:.2f}시간)" if P["times"] else "") + ".", "",
          f"| arm | 구분 | followup {q} | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수 |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    kind = {"final": "최종 구성", "reference": "참고", "gate": "gate용"}
    for a, s in P["arms"].items():
        L.append(f"| {s['display']} (`{a}`) | {kind[s['role']]} | {f(s['quality'], d)} | {f(s['ttft_mean_ms'])} | {f(s['ttft_p50_ms'])} | "
                 f"{f(s['ttft_p95_ms'])} | {f(s['ssd_mb_per_followup'], 2)} | {f(s['read_calls_per_followup'])} |")
    L += ["", "참고 arm과의 차이(같은 세션, followup TTFT 평균, ms; 차이는 " + SPEC["cluster"] + " 단위 bootstrap 95% CI). 본실험 구성에는 쓰지 않는다.", "",
          "| 방법 | 기존 방식 (main_thread, host 변환) | 주 thread 복사 + GPU 변환 | 최종 구성 | 최종 − 기존 방식 | 변환 위치의 몫 (GPU 변환 − 기존) | 복사 주체의 몫 (최종 − GPU 변환) | 같은 구성 두 번째 실행 − 첫 실행 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, s in P["split"].items():
        a, b, c = s["final_vs_main_thread"], s["gpuconv_vs_main_thread"], s["final_vs_gpuconv"]
        L.append(f"| {m} | {f(a['mean_b'])} | {f(b['mean_a'])} | {f(a['mean_a'])} | {ci(a['diff'], a['diff_ci95'], 1)} | {ci(b['diff'], b['diff_ci95'], 1)} | "
                 f"{ci(c['diff'], c['diff_ci95'], 1)} | {ci(s['repeat_vs_final']['diff'], s['repeat_vs_final']['diff_ci95'], 1)} |")
    rc = P["arms"][P.get("recomp_arm", "recompute")]
    L += ["", f"ReComp(같은 세션): followup {q} {f(rc['quality'], d)}, TTFT 평균 {f(rc['ttft_mean_ms'])} ms (p50 {f(rc['ttft_p50_ms'])}, p95 {f(rc['ttft_p95_ms'])}). "
          f"같은 {SPEC['cluster']}의 기존 ReComp 기록은 {f(P['earlier_same_images']['ReComp']['ttft_mean_ms'])} ms"
          f"({P['earlier_same_images']['ReComp']['measured_utc']}), 차이 {ci(P['recomp_vs_earlier_record']['diff'], P['recomp_vs_earlier_record']['diff_ci95'], 1)} ms.", "",
          "| TTFT 비율 | 기존 방식 | 최종 구성 |", "|---|---:|---:|"]
    for name, r in P["ratios"].items():
        L.append(f"| {name} | {ci(r['main_thread']['ratio'], r['main_thread']['ratio_ci95'], 3, False)} | {ci(r['final']['ratio'], r['final']['ratio_ci95'], 3, False)} |")
    L += ["", "비율의 ReComp는 같은 세션의 ReComp arm이다(두 열에서 같은 arm).", "",
          f"같은 {SPEC['cluster']}에서 기존 본실험 기록과 이번 세션의 기존 방식 arm(같은 코드, 날짜만 다름)의 TTFT 평균: "
          + "; ".join(f"{m} {f(s['main_thread_vs_earlier_record']['mean_b'])} → {f(s['main_thread_vs_earlier_record']['mean_a'])} ms "
                      f"({ci(s['main_thread_vs_earlier_record']['diff'], s['main_thread_vs_earlier_record']['diff_ci95'], 1)})" for m, s in P["split"].items()) + ".", ""]
    hy = P["hyperinfer"]
    if hy:
        L += ["| HyperInfer arm | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms) | prefetch한 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) |", "|---|---:|---:|---:|---:|---:|---:|"]
        for a, h in hy.items():
            L.append(f"| `{a}` | {f(100 * h['fallback_rate'])}% | {f(h['mean_jaccard'], 3)} | {f(100 * h['prefetch_fill'])}% | {f(h['hook_ms'])} | "
                     f"{f(h['prefetched_mb'], 2)} | {f(h['sync_mb'], 2)} |")
        L.append("")
    return L


# ------------------------------------------------------------------- main
def final(B):
    if not phase_done(B, "main"):
        return None
    cfg, sc = B["cfg"], SPEC["scale"]
    recs, commits = FC.committed(B["sub"], "main")
    old = earlier_cells(B, B["manifest"]["phase_images"]["main"])
    new = {m: FC.of_method(recs, a) for m, a in cfg["final"].items()}
    arms = {}
    for m in FC.METHODS:
        e = FC.arm_summary(old[m], sc)
        arms[m] = {"earlier": e, "this_run": FC.arm_summary(new[m], sc) if m in new else None,
                   "earlier_run": cfg["earlier_records"][m]["run"], "earlier_arm": cfg["earlier_records"][m]["arm"]}
    cells = dict(new, ReComp=old["ReComp"])
    paired = {}
    for a, b in FC.QUALITY_PAIRS:
        paired[f"{a}-{b}"] = {"a": a, "b": b, "b_is_earlier_record": b == "ReComp",
                              "quality": FC.paired(cells[a], cells[b], "score", sc), "ttft": FC.paired(cells[a], cells[b])}
    same_day = {m: FC.paired(new[m], old[m]) for m in new}      # this run against the earlier record of the same method
    same_day_quality = {m: FC.paired(new[m], old[m], "score", sc) for m in new}
    n = np.array([r["N"] for r in new["Ours"].values() if r.get("N") is not None])
    return {"images": len(commits), "dialogues": len(B["manifest"]["phase_dialogue_ids"]["main"]), "requests": len(recs), "arms": arms, "paired": paired,
            "vs_earlier_ttft": same_day, "vs_earlier_quality": same_day_quality,
            "hyperinfer": {"this_run": FC.hyper_summary(new["HyperInfer"]), "earlier": FC.hyper_summary(old["HyperInfer"])},
            "hook_ms": {m: float(np.mean([c["hook_ms"] for c in FC.followups(new[m]) if c.get("hook_ms") is not None])) for m in new},
            "prefill_ms": {m: float(np.mean([c["prefill_ms"] for c in FC.followups(new[m]) if c.get("prefill_ms") is not None])) for m in new},
            "peak_gpu_gib": {m: float(max(c["peak_alloc"] or 0 for c in FC.followups(new[m])) / 2**30) for m in new},
            "visual_tokens": {"min": int(n.min()), "max": int(n.max()), "mean": float(n.mean())} if n.size else None,
            "turn1": {"quality": float(sc * np.mean([c["score"] for k, c in new["FullLoad"].items() if k[1] == 1])),
                      "ttft_mean_ms": float(np.mean([c["ttft"] for k, c in new["FullLoad"].items() if k[1] == 1]))},
            "times": phase_times(B, "main"), "comparison": B["gates"]["main_comparison"]}


def final_lines(B, F):
    q, d, u = SPEC["quality_short"], SPEC["digits"], SPEC["quality_unit"]
    L = []
    if F is None:
        adm = B["gates"]["admission"]
        if adm is not None and adm["status"] != "PASS":
            L += [f"**본실험은 시작하지 않았다.** gate FAIL: {', '.join(adm['failed'])} (아래 gate 표).", ""]
        else:
            L += ["본실험이 끝나지 않았다.", ""]
        return L
    t = F["times"]
    L += [f"### 본실험 ({SPEC['cluster']} {F['images']:,}개, 대화 {F['dialogues']:,}개, 요청 {F['requests']:,}건)", "",
          f"{t['started_utc']} – {t['finished_utc']} ({t['hours']:.2f}시간), 프로세스 시작 {t['process_starts']}회.", "",
          f"| 방법 | followup {q} (이번 실행) | {q} (기존 기록) | T2 | T3 | TTFT 평균 (ms) | p50 | p95 | 기존 TTFT 평균 (ms) | SSD MB/followup | 읽기 호출 수 |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in FC.METHODS:
        a = F["arms"][m]
        e, n = a["earlier"], a["this_run"]
        if n is None:
            L.append(f"| {m} (기존 기록, {e['measured_utc']}) | — | {f(e['quality'], d)} | {f(e['quality_by_turn']['2'], d)} | {f(e['quality_by_turn']['3'], d)} | "
                     f"— | — | — | {f(e['ttft_mean_ms'])} (p50 {f(e['ttft_p50_ms'])}, p95 {f(e['ttft_p95_ms'])}) | {f(e['ssd_mb_per_followup'], 2)} | {f(e['read_calls_per_followup'])} |")
        else:
            L.append(f"| {'**Ours**' if m == 'Ours' else m} | {f(n['quality'], d)} | {f(e['quality'], d)} | {f(n['quality_by_turn']['2'], d)} | {f(n['quality_by_turn']['3'], d)} | "
                     f"{f(n['ttft_mean_ms'])} | {f(n['ttft_p50_ms'])} | {f(n['ttft_p95_ms'])} | {f(e['ttft_mean_ms'])} ({e['measured_utc']}) | "
                     f"{f(n['ssd_mb_per_followup'], 2)} | {f(n['read_calls_per_followup'])} |")
    L += ["", f"ReComp는 SSD를 읽지 않아 다시 재지 않았다. ReComp 행의 T2·T3와 '기존 TTFT' 칸은 기존 기록의 값이다. T1은 모든 방법이 픽셀부터 계산한다"
          f"(이번 실행 T1 {q} {f(F['turn1']['quality'], d)}, TTFT 평균 {f(F['turn1']['ttft_mean_ms'])} ms).", "",
          f"| 비교 ({SPEC['cluster']} 단위 bootstrap 95% CI) | followup {q} 차이 ({u}) | TTFT 차이 (ms) | TTFT 비율 |", "|---|---:|---:|---:|"]
    for name, p in F["paired"].items():
        tag = " (ReComp는 기존 기록)" if p["b_is_earlier_record"] else ""
        L.append(f"| {p['a']} − {p['b']}{tag} | {ci(p['quality']['diff'], p['quality']['diff_ci95'], 2)} | {ci(p['ttft']['diff'], p['ttft']['diff_ci95'], 1)} | "
                 f"{p['a']}/{p['b']} {ci(p['ttft']['ratio'], p['ttft']['ratio_ci95'], 3, False)} |")
    L += ["", "이번 실행과 같은 방법의 기존 기록(같은 " + SPEC["cluster"] + "·대화·턴):", "",
          f"| 방법 | TTFT 평균: 기존 → 이번 (ms) | 차이 (ms) [95% CI] | 비율 | {q}: 기존 → 이번 | 생성 토큰이 다른 요청 (T1–T3) | 그중 점수가 달라진 요청 |", "|---|---:|---:|---:|---:|---:|---:|"]
    comp = (F["comparison"] or {}).get("methods", {})
    for m, p in F["vs_earlier_ttft"].items():
        c = comp.get(m, {}).get("token_mismatches", {})
        qq = F["vs_earlier_quality"][m]
        L.append(f"| {m} | {f(p['mean_b'])} → {f(p['mean_a'])} | {ci(p['diff'], p['diff_ci95'], 1)} | {f(p['ratio'], 3)} | {f(qq['mean_b'], d)} → {f(qq['mean_a'], d)} | "
                 f"{c.get('mismatches', '—'):,} / {c.get('requests', 0):,} | {c.get('score_changed', '—')} |" if c else
                 f"| {m} | {f(p['mean_b'])} → {f(p['mean_a'])} | {ci(p['diff'], p['diff_ci95'], 1)} | {f(p['ratio'], 3)} | {f(qq['mean_b'], d)} → {f(qq['mean_a'], d)} | — | — |")
    h, he = F["hyperinfer"]["this_run"], F["hyperinfer"]["earlier"]
    L += ["", "| HyperInfer | fallback 비율 | 평균 Jaccard | prefetch로 채운 비율 | hook 시간 (ms/followup) | prefetch한 양 (MB) | 읽고 쓰지 않은 양 (MB) | 주 thread가 읽은 빠진 K·V (MB) | probe 읽기 (MB) |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, x in (("이번 실행 (최종 구성)", h), ("기존 기록", he)):
        if x:
            L.append(f"| {label} | {f(100 * x['fallback_rate'])}% | {f(x['mean_jaccard'], 3)} | {f(100 * x['prefetch_fill'])}% | {f(x['hook_ms'])} | {f(x['prefetched_mb'], 2)} | "
                     f"{f(x['wasted_mb'], 2)} | {f(x['sync_mb'], 2)} | {f(x['probe_mb'], 2)} |")
    L += ["", f"HyperInfer hook 안(이번 실행, ms/followup): 선택 계산 {f(h['select_ms'])}, 빠진 K·V 동기 읽기 {f(h['sync_read_ms'])}, GPU 적재 {f(h['gpu_load_ms'])}, "
          f"GPU 동기화 대기 {f(h['sync_wait_ms'])}. hook 시간: FullLoad {f(F['hook_ms']['FullLoad'])}, Ours {f(F['hook_ms']['Ours'])} ms. "
          f"GPU 메모리 최대 할당: " + ", ".join(f"{m} {f(v, 2)} GiB" for m, v in F["peak_gpu_gib"].items()) + ".", ""]
    c = F["comparison"]
    if c:
        ex = c["execution"]
        rb = "; ".join(f"{m} {x['read_bytes']['mismatch_count']:,} / {x['read_bytes']['requests'] * 2 // 3:,}" for m, x in c["methods"].items())
        L += [f"- **실패한 요청·재시작·불일치.** commit된 행 가운데 실패한 요청 {ex['failed_requests_in_committed_rows']}건, 본실험 프로세스 시작 {ex['process_starts']}회"
              f"(재시작 {ex['restarts']}회, 기록된 중단 {len(ex['interruptions'])}건, 이미지 안에서 이어 돈 횟수 {ex['resumes_inside_an_image']}회, 그때 버린 행 {ex['rows_dropped_at_resume']:,}개, "
              f"버린 시도 {len(ex['abandoned_attempts'])}개). 기존 기록과 생성 토큰이 다른 요청(T1–T3): "
              + ", ".join(f"{m} {x['token_mismatches']['mismatches']:,} / {x['token_mismatches']['requests']:,}" for m, x in c["methods"].items())
              + f". followup 읽기 바이트가 기존 기록과 다른 요청(HyperInfer는 선택에 필요한 K·V 바이트·probe 읽기): {rb}. "
              f"T1 생성 토큰이 세 arm에서 다른 대화 {c['turn1_tokens_identical_across_the_three_arms']['mismatch_count']:,} / {c['turn1_tokens_identical_across_the_three_arms']['dialogues']:,}.", ""]
        for e in ex["interruptions"][:10]:
            L.append(f"  - 중단 {e['at_utc']}: `{e['error'][:200]}`")
    return L


def cost_lines(B, P, F):
    pre, w = B["prerun"], writes(B)
    L = ["### 소요 시간과 장치 쓰기", ""]
    if pre:
        e = pre["expected_ssd_write"]["bytes"]
        L.append(f"- 실행 전 예상({pre['written_before_any_measurement_utc']}): 요청 {pre['expected_requests_total']:,}건, {pre['expected_duration']['total_hours']:.1f}시간, "
                 f"장치 쓰기 {pre['expected_ssd_write']['total_tb']:.3f} TB (gate {e['gate'] / 1e9:.1f} GB, 파일럿 {e['dev'] / 1e9:.1f} GB, 본실험 {e['main'] / 1e9:.1f} GB).")
    parts = []
    for ph, label in (("gate", "gate"), ("dev", "파일럿"), ("main", "본실험")):
        t = phase_times(B, ph)
        if t:
            parts.append(f"{label} {t['hours']:.2f}시간" + (f" / {w[ph] / 1e9:.1f} GB" if ph in w else ""))
    if parts:
        L.append("- 실제: " + ", ".join(parts) + (f", 기존 테스트 {w['tests'] / 1e9:.1f} GB" if w.get("tests") else "")
                 + (f"; 실행 전체 장치 쓰기 {w['total'] / 1e12:.3f} TB" if w.get("total") else "")
                 + " (커널의 장치 전체 카운터라 다른 프로세스의 쓰기를 포함한다). 쓰기를 줄이는 설계나 쓰기량 기반 중단은 두지 않았다.")
    return L + [""]


def header(B):
    cfg = B["cfg"]
    return [f"# {B['label']} × {SPEC['dataset']}: 최종 구성(`gpu_copy=\"worker_stream\"`, 변환은 전부 GPU)으로 다시 잰 FullLoad · HyperInfer · Ours", "",
            f"실행 `{B['name']}`, 계약 `{SPEC['contract'].format(model=B['model'])}` (SHA-256 `{B['config']['contract_sha256'][:12]}…`, 실행 전 동결). "
            "측정 보고이며 판정은 두지 않는다.", "",
            "- **최종 구성(모든 방법 공통).** store 형식(float16)은 그대로 두고, 미리 읽은 K·V는 worker가 별도 CUDA stream에서 GPU로 복사하며, float16 → bfloat16 변환은 전부 GPU에서 한다. "
            f"FullLoad `{cfg['final']['FullLoad']}`, HyperInfer `{cfg['final']['HyperInfer']}`(prefetch한 K·V는 worker가 복사, 빠진 K·V와 probe key는 주 thread가 복사하고 기다림), "
            f"Ours `{cfg['final']['Ours']}`(균등 25%, 원래 순서, packed). 62절의 arm 그대로이고 방법 코드는 더하지 않았다.",
            f"- **그 밖의 조건**은 {cfg['conditions_of']}과 같다. IMPRESS는 재지 않았다. ReComp는 SSD를 읽지 않으므로 기존 기록을 쓴다.",
            "- **기존 기록**: " + "; ".join(f"{m} `{e['run']}` ({e['main_started_utc'][:10]})" for m, e in cfg["earlier_records"].items()) + ".", ""]


def write_csv(B, F):
    res = B["res"]
    with (res / "arms.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "method", "source", "measured_utc", "followup_requests", "quality", "quality_earlier_record", "quality_t2", "quality_t3",
                    "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ttft_mean_ms_earlier_record", "earlier_record_measured_utc", "ssd_mb_per_followup",
                    "read_calls_per_followup"])
        for m in FC.METHODS:
            a = F["arms"][m]
            e, n = a["earlier"], a["this_run"]
            x = n or e
            w.writerow([B["label"], SPEC["dataset"], m, "this run (final configuration)" if n else "earlier record", x["measured_utc"], x["requests"],
                        f"{x['quality']:.4f}", f"{e['quality']:.4f}", f"{x['quality_by_turn']['2']:.4f}", f"{x['quality_by_turn']['3']:.4f}",
                        f"{x['ttft_mean_ms']:.3f}", f"{x['ttft_p50_ms']:.3f}", f"{x['ttft_p95_ms']:.3f}", f"{e['ttft_mean_ms']:.3f}", e["measured_utc"],
                        f"{x['ssd_mb_per_followup']:.3f}", f"{x['read_calls_per_followup']:.3f}"])
    with (res / "paired.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "a", "b", "b_is_earlier_record", "clusters", "followup_requests", "quality_diff", "quality_diff_ci_low", "quality_diff_ci_high",
                    "ttft_diff_ms", "ttft_diff_ci_low", "ttft_diff_ci_high", "ttft_ratio", "ttft_ratio_ci_low", "ttft_ratio_ci_high"])
        for p in F["paired"].values():
            qd, td = p["quality"], p["ttft"]
            w.writerow([B["label"], SPEC["dataset"], p["a"], p["b"], int(p["b_is_earlier_record"]), td["clusters"], td["requests"],
                        f"{qd['diff']:.4f}", f"{qd['diff_ci95'][0]:.4f}", f"{qd['diff_ci95'][1]:.4f}", f"{td['diff']:.3f}", f"{td['diff_ci95'][0]:.3f}",
                        f"{td['diff_ci95'][1]:.3f}", f"{td['ratio']:.5f}", f"{td['ratio_ci95'][0]:.5f}", f"{td['ratio_ci95'][1]:.5f}"])


def run_pilot(run):
    B = base(run)
    P = pilot(B)
    L = header(B) + pilot_lines(B, P) + ["## gate", ""] + gate_table(B) + [""]
    adm = B["gates"]["admission"]
    L += [f"admission: **{adm['status']}**" + (f" (FAIL: {', '.join(adm['failed'])}) — 이 조합의 본실험은 시작하지 않는다." if adm["status"] != "PASS" else " — 본실험을 시작한다.")
          if adm else "admission: 아직 없음", ""]
    L += cost_lines(B, P, None)
    B["res"].mkdir(parents=True, exist_ok=True)
    (B["res"] / "pilot_report.md").write_text("\n".join(L) + "\n")
    FC.write_json(B["res"] / "pilot.json", {"run": B["name"], "model": B["model"], "label": B["label"], "dataset": SPEC["dataset"], "pilot": P,
                                            "gates": {k: (v or {}).get("status") for k, v in B["gates"].items()}, "written_at_utc": FC.utc()})
    print(json.dumps({"pilot_report": str(B["res"] / "pilot_report.md"), "pilot_done": P is not None}))


def run_final(run):
    B = base(run)
    P, F = pilot(B), final(B)
    L = header(B) + ["## 결과", ""] + final_lines(B, F) + pilot_lines(B, P) + ["## gate", ""] + gate_table(B) + [""]
    adm = B["gates"]["admission"]
    if adm:
        L += [f"admission: **{adm['status']}**" + (f" (FAIL: {', '.join(adm['failed'])})" if adm["status"] != "PASS" else ""), ""]
    L += cost_lines(B, P, F)
    L += [f"코드: {SPEC['code']} (`mmimpress/gpu_copy.py`는 62절의 파일 그대로). 드라이버 `{SPEC['driver']} runs/{B['name']}`.", ""]
    (B["res"] / "report.md").write_text("\n".join(L) + "\n")
    FC.write_json(B["res"] / "report.json", {"run": B["name"], "model": B["model"], "label": B["label"], "dataset": SPEC["dataset"], "spec": SPEC,
                                             "final": F, "pilot": P, "gates": {k: (v or {}).get("status") for k, v in B["gates"].items()},
                                             "prerun": B["prerun"], "writes_bytes": writes(B), "written_at_utc": FC.utc()})
    if F is not None:
        write_csv(B, F)
    print(json.dumps({"report": str(B["res"] / "report.md"), "main_done": F is not None}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pilot", "final"))
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
    (run_pilot if a.cmd == "pilot" else run_final)(run)


if __name__ == "__main__":
    main()
