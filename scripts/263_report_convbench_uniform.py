#!/usr/bin/env python3
"""Report of the ConvBench run with the uniform Ours (scripts/260): <res>/report.md, arms.csv, paired.csv, summary.json.

Reads committed conversations and judgments only.  Ours is this run's main phase (answers judged in this run);
ReComp, FullLoad, IMPRESS and the earlier Ours (PyramidKV-style allocation; appendix only) are the main experiment's
rows and judgments, HyperInfer the HyperInfer run's rows (its quality = the recorded IMPRESS judgments when that run
found its tokens identical to IMPRESS).  Pairing is by conversation and turn.  A measurement report: no GO / NO-GO verdict.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import convbench_uniform_common as UCC  # noqa: E402
import ours_uniform_common as UC  # noqa: E402

C = UCC.C
ORDER = tuple(UCC.FIVE)
PYR = UCC.PYR
PYR_LABEL = "기존 Ours"
STAGES = (("_first_turn", "S1"), ("_second_turn", "S2"), ("_third_turn", "S3"))
RECORDED_ROLE = {"ReComp": C.RECOMP, "FullLoad": C.FULL, "IMPRESS": C.IMP, PYR: C.OURS}
GATE_ROWS = (("gate1_layer_budget", "1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours"),
             ("gate2_rows_equal_fullload_store", "2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 단위)"),
             ("gate3_question_independent", "3. 질문 무관 (인덱스 표·행 수·배치)"),
             ("gate4_sync_equals_async", "4a. Ours 동기 = 비동기"),
             ("gate4_repeat", "4b. Ours 두 번 실행 동일"),
             ("gate5_turn1_tokens_equal_earlier_runs", "5. T1 생성 토큰 = 기존 다섯 기록"))


def load_gates():
    name = "_convbench_uniform_gates"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "261_validate_convbench_uniform.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V = load_gates()
if not hasattr(UCC.recorded_rows, "cache_info"):      # the recorded conversations are read many times here (this process only)
    import functools
    UCC.recorded_rows = functools.lru_cache(maxsize=None)(UCC.recorded_rows)


def f(x, n=1, sign=False):
    if x is None:
        return "—"
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def ci(d, n=2, sign=True, key="diff"):
    if d is None:
        return "—"
    return f"{f(d[key], n, sign)} [{f(d['ci_low'], n, sign)}, {f(d['ci_high'], n, sign)}]"


def run_dates(docs):
    stamps = sorted(d["committed_at_utc"] for d in docs.values() if d.get("committed_at_utc"))
    if not stamps:
        return "—"
    a, b = stamps[0][:10], stamps[-1][:10]
    return a if a == b else f"{a} – {b[5:]}"


# ----------------------------------------------------------------- quality
def wins_of(path, role):
    """{conversation id: {judge turn: 1.0 / 0.0}} of one role in a judge_raw.jsonl."""
    out = {}
    for r in C.read_jsonl(path):
        if r["role"] == role:
            out.setdefault(r["conversation_id"], {})[r["judge_turn"]] = 1.0 if r["model_wins"] else 0.0
    return out


def scores_of(summary, role):
    s = summary["roles"][role]
    return {k: s[k] for k in ("S1", "S2", "S3", "Avg")} | {"unresolved": s.get("unresolved"), "generation_failed": s.get("generation_failed")}


def quality(res, model, index):
    """Per-method ConvBench scores (win rate, %; denominator 577) and per-conversation wins."""
    main_dir = UCC.MAIN_RUN / "judge" / model
    summary = C.read_json(main_dir / "summary.json")
    scores, wins = {}, {}
    for name, role in RECORDED_ROLE.items():
        scores[name] = scores_of(summary, role)
        wins[name] = wins_of(main_dir / "judge_raw.jsonl", role)
    identity = C.read_json(UCC.HYPER_RUN / "gates" / model / "identity.json") or {}
    hyper_judge = UCC.HYPER_RUN / "judge" / model
    if (hyper_judge / "DONE").exists():
        scores["HyperInfer"] = scores_of(C.read_json(hyper_judge / "summary.json"), UCC.HYPER)
        wins["HyperInfer"] = wins_of(hyper_judge / "judge_raw.jsonl", UCC.HYPER)
        hyper_source = "HyperInfer 실행에서 판정"
    elif identity.get("status") == "IDENTICAL":
        scores["HyperInfer"], wins["HyperInfer"] = dict(scores["IMPRESS"]), wins["IMPRESS"]
        hyper_source = f"생성 토큰이 IMPRESS 기록과 {identity['equal']:,} / {identity['requests']:,} 같아 IMPRESS의 판정을 그대로 씀"
    else:
        hyper_source = None
    out = {"scores": scores, "denominator": summary["denominator"], "hyperinfer_source": hyper_source, "ours_judged": False, "pairs": {}}
    mine = Path(res) / "judge" / model
    if (mine / "DONE").exists():
        new = C.read_json(mine / "summary.json")
        scores["Ours"] = scores_of(new, UCC.OURS)
        wins["Ours"] = wins_of(mine / "judge_raw.jsonl", UCC.OURS)
        out["ours_judged"] = True
        out["judge"] = {k: new.get(k) for k in ("conversations", "denominator", "judged_now", "extractions_now", "cache_hits")}
        ids = [c["conversation_id"] for c in index]
        for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp", PYR):
            if other not in wins:
                continue
            a = np.array([[wins["Ours"].get(c, {}).get(t, 0.0) for t, _ in STAGES] for c in ids])
            b = np.array([[wins[other].get(c, {}).get(t, 0.0) for t, _ in STAGES] for c in ids])
            per = np.stack([100 * a.sum(1), 100 * b.sum(1), np.full(len(ids), 3.0)], axis=1)
            e = UC.paired_diff(per)
            e["stage_differences"] = {label: float(100 * (a[:, i].mean() - b[:, i].mean())) for i, (_, label) in enumerate(STAGES)}
            e["conversations_with_different_outcome"] = int((np.abs(a - b).sum(axis=1) > 0).sum())
            out["pairs"][other] = e
    return out


# ------------------------------------------------------------------ system
def method_cells(model, docs_main, index):
    """{report name: cells} for the six methods; Ours from this run's main phase, the others from the earlier runs."""
    ids = {c["conversation_id"]: None for c in index}
    out = {"Ours": V.cells(V.here(UCC.OURS), docs_main)}
    for name in UCC.RECORDED:
        out[name] = V.cells(V.there(model, name), ids)
    return out


def system_row(c, docs=None):
    s = UC.summary(c) if any(k[1] > 1 for k in c) else {"requests": 0, "ttft_mean_ms": None, "ttft_p50_ms": None, "ttft_p95_ms": None,
                                                         "ssd_mb_per_followup": None, "read_calls_per_followup": None}
    s.pop("quality", None)
    t1 = [x["ttft"] for k, x in c.items() if k[1] == 1]
    s["turn1_ttft_mean_ms"] = float(np.mean(t1)) if t1 else None
    s["ttft_mean_by_turn_ms"] = {f"T{t}": (float(np.mean([x["ttft"] for k, x in c.items() if k[1] == t])) if any(k[1] == t for k in c) else None) for t in (2, 3)}
    return s


def paired_system(a, b):
    per = UC.per_cluster(a, b, "ttft")
    if not len(per):
        return None
    return {"ttft_diff_ms": UC.paired_diff(per), "ttft_ratio": UC.paired_ratio(per),
            "followup_tokens_equal": int(sum(k in b and a[k]["tokens"] == b[k]["tokens"] for k in a if k[1] > 1)),
            "followup_requests": int(per[:, 2].sum()), "conversations": int(len(per))}


def model_report(res, model, index):
    res = Path(res)
    g = res / "gates"
    out = {"model": model, "label": C.MODEL_NAME[model],
           "gates": {"gate": C.read_json(g / model / "gate_gate.json"), "pilot": C.read_json(g / model / "gate_pilot.json"),
                     "admission": C.read_json(g / model / "admission.json"), "overflow": C.read_json(g / model / "overflow.json")},
           "main_done": C.phase_complete(res, model, "main")}
    if not out["main_done"]:
        return out
    docs = C.committed(res, model, "main", index)
    cells = method_cells(model, docs, index)
    rec_main = {c["conversation_id"]: UCC.recorded_doc(model, c["conversation_id"]) for c in index}
    rec_hyper = {c["conversation_id"]: UCC.recorded_doc(model, c["conversation_id"], UCC.HYPER_RUN) for c in index}
    dates = {"Ours": run_dates(docs), "HyperInfer": run_dates(rec_hyper)}
    for name in ("ReComp", "FullLoad", "IMPRESS", PYR):
        dates[name] = run_dates(rec_main)
    q = quality(res, model, index)
    arms = {}
    for name in ORDER + (PYR,):
        arms[name] = dict(system_row(cells[name]), measured_utc=dates[name], this_run=name == "Ours", scores=q["scores"].get(name))
    arms["Ours"]["failed_requests"] = sum(1 for d in docs.values() for r in d["rows"] if r["status"] != "ok")
    arms["Ours"]["requests_above_4096"] = sum(1 for d in docs.values() for r in d["rows"] if r["status"] == "ok" and r["input_above_4096"])
    arms["Ours"]["generated_tokens_mean"] = float(np.mean([r["generated_tokens"] for d in docs.values() for r in d["rows"] if r["status"] == "ok"]))
    paired = {}
    for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp", PYR):
        p = paired_system(cells["Ours"], cells[other]) or {}
        p["quality_diff_pp"] = q["pairs"].get(other)
        paired[other] = p
    geometry = [d["geometry"] for d in docs.values() if d.get("geometry")]
    n = np.array([x["n_spatial"] for x in geometry]) if geometry else np.array([0])
    out.update(arms=arms, paired=paired, quality=q, conversations=len(docs), requests=sum(len(d["rows"]) for d in docs.values()),
               conversations_with_failures=sum(bool(d["failures"]) for d in docs.values()),
               geometry={"N_min": int(n.min()), "N_max": int(n.max()), "k_min": UC.uniform_count(int(n.min())) if n.min() else None,
                         "k_max": UC.uniform_count(int(n.max())) if n.max() else None},
               store_write_gb_per_conversation=float(np.mean([sum(int(s.get("os_write_bytes") or 0) for s in d["stores"].values()) for d in docs.values()]) / 1e9))
    return out


# ---------------------------------------------------------------- markdown
def gate_cell(doc, key):
    if doc is None:
        return "기록 없음"
    g = doc.get("gates", {}).get(key)
    if g is None:
        return doc.get("status", "?")
    status = "PASS" if g.get("ok") else "FAIL"
    if key == "gate1_layer_budget":
        detail = f"대화 {g['conversations_pass']} / {g['conversation_count']}, 요청 {g['followup_requests'] - g['byte_mismatches']:,} / {g['followup_requests']:,}"
    elif key == "gate2_rows_equal_fullload_store":
        detail = f"대화 {g['conversations_pass']} / {g['conversation_count']}, K·V 행 {g['kv_rows_compared']:,}개 중 다른 행 {g['kv_rows_different']:,}"
        if g.get("separator_rows_compared"):
            detail += f", separator 행 {g['separator_rows_compared']:,}개 중 {g['separator_rows_different']:,}"
    elif key == "gate3_question_independent":
        detail = f"대화 {g.get('conversations_pass', 0)} / {g.get('conversation_count', 0)}"
    elif key == "gate5_turn1_tokens_equal_earlier_runs":
        detail = f"대화 {g['conversations'] - g['mismatches']:,} / {g['conversations']:,}"
    else:
        detail = f"{g['requests'] - g['mismatches']:,} / {g['requests']:,}"
    return f"{status} ({detail})"


def gates_md(r, tests, check):
    L = ["| gate | 4 conversations | 파일럿 40 conversations |", "|---|---|---|"]
    for key, label in GATE_ROWS:
        L.append(f"| {label} | {gate_cell(r['gates']['gate'], key)} | {gate_cell(r['gates']['pilot'], key)} |")
    L.append(f"| 6. 기존 테스트에 새 실패 없음 | {(tests or {}).get('status', '기록 없음')} | (두 모델 공통) |")
    c = ((check or {}).get("models") or {}).get(r["model"])
    cell = "기록 없음" if c is None else f"{c['status']} (판정 {c['identical']} / {c['stage_judgments_compared']} 글자까지 동일)"
    L.append(f"| 7. 판정기가 기존 판정을 글자까지 재현 | {cell} | (파일럿 대화 {(check or {}).get('conversations_per_model', '—')}개) |")
    L.append("")
    L.append(f"admission: **{(r['gates']['admission'] or {}).get('status', '기록 없음')}**")
    L.append("")
    for name, label in (("gate", "4 conversations"), ("pilot", "파일럿")):
        g = r["gates"][name]
        if not g:
            continue
        qs = (g["gates"].get("gate3_question_independent") or {}).get("payload_summary")
        if qs:
            L.append(f"- {label}, gate 3 참고(판정 아님): 질문 쌍 {qs['question_pairs']}개 중 프롬프트 토큰 길이가 같은 쌍 {qs['equal_prompt_length_pairs']}개는 payload까지 같은 쌍이 "
                     f"{qs['equal_prompt_length_pairs_with_equal_payload']}개, 길이가 다른 쌍 {qs['different_prompt_length_pairs']}개는 {qs['different_prompt_length_pairs_with_equal_payload']}개다.")
        if g.get("failed"):
            L.append(f"- {label}: FAIL 항목 {', '.join(g['failed'])}. 자세한 내용은 `gates/{r['model']}/gate_{name}.json`.")
    o = r["gates"]["overflow"]
    if o:
        L.append(f"- 4096 토큰을 넘는 입력(기록, admission 조건 아님): {o['status']}"
                 + (f", 요청 {o.get('requests')}개 중 4096 초과 {o.get('requests_above_4096')}개, 실패 {len(o.get('failed_requests') or [])}개" if "requests" in o else "") + ".")
    L.append("")
    return L


def model_md(r, tests, check, res):
    model = r["model"]
    pyr = UC.PYR_VECTOR[UCC.MODEL_KEY[model]]
    L = [f"## {r['label']}", ""]
    if not r["main_done"]:
        L.append(f"본실험(main)을 실행하지 않았거나 끝나지 않았다. admission: **{(r['gates']['admission'] or {}).get('status', '기록 없음')}**.")
        L.append("")
        L.append("### gate")
        L.append("")
        return L + gates_md(r, tests, check)
    A, P, q = r["arms"], r["paired"], r["quality"]
    o = A["Ours"]
    L.append("### 요약")
    L.append("")
    sc = o["scores"]
    L.append(f"- Ours(균등 25%): " + (f"ConvBench Avg {f(sc['Avg'], 2)} (S1 {f(sc['S1'], 2)} / S2 {f(sc['S2'], 2)} / S3 {f(sc['S3'], 2)}), " if sc else "판정 미완료, ")
             + f"followup TTFT 평균 {f(o['ttft_mean_ms'])} ms (p50 {f(o['ttft_p50_ms'])}, p95 {f(o['ttft_p95_ms'])}), SSD {f(o['ssd_mb_per_followup'])} MB/followup, "
             f"읽기 호출 {f(o['read_calls_per_followup'])}회/followup. {r['conversations']} conversations, {r['requests']:,}요청, 실패한 요청 {o['failed_requests']}개.")
    for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp"):
        p = P[other]
        L.append(f"- Ours − {other}: 품질(Avg) {ci(p.get('quality_diff_pp'))} pp, TTFT 비율 Ours / {other} {ci(p.get('ttft_ratio'), 3, False, 'ratio')}.")
    p = P[PYR]
    L.append(f"- 참고(기존 Ours `{pyr}` 대비): 품질(Avg) {ci(p.get('quality_diff_pp'))} pp, TTFT 비율 {ci(p.get('ttft_ratio'), 3, False, 'ratio')}, 읽기 바이트는 모든 요청에서 같다(gate 1).")
    L.append("- 상대 방법의 값은 다른 날짜에 잰 기록이다(아래 표의 실행일). 날짜 간 변동은 파일럿의 FullLoad 재측정 값을 본다.")
    L.append("")
    L.append("### 1. 결과 표")
    L.append("")
    L.append("| 방법 | 실행일 (UTC) | S1 | S2 | S3 | Avg | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ORDER:
        a = A[name]
        s = a["scores"] or {}
        L.append(f"| {name} | {a['measured_utc']}{' (이번 실행)' if a['this_run'] else ''} | {f(s.get('S1'), 2)} | {f(s.get('S2'), 2)} | {f(s.get('S3'), 2)} | {f(s.get('Avg'), 2)} | "
                 f"{f(a['ttft_mean_ms'])} | {f(a['ttft_p50_ms'])} | {f(a['ttft_p95_ms'])} | {f(a['ssd_mb_per_followup'])} | {f(a['read_calls_per_followup'])} |")
    L.append("")
    L.append(f"S1–S3, Avg는 ConvBench 승률(%, 분모 {q['denominator']})이다. TTFT와 읽기량은 재사용 턴(T2–T3) 기준이다. Ours만 이번 실행의 값이고 "
             f"ReComp·FullLoad·IMPRESS는 `{UCC.MAIN_RUN.relative_to(ROOT)}`, HyperInfer는 `{UCC.HYPER_RUN.relative_to(ROOT)}`의 같은 대화·턴 기록이다. "
             + (f"HyperInfer의 품질: {q['hyperinfer_source']}. " if q["hyperinfer_source"] else "")
             + (f"Ours의 답은 이번 실행에서 같은 판정기로 새로 판정했다(새 판정 {q['judge']['judged_now']:,}건, 2차 추출 {q['judge']['extractions_now']:,}건). " if q["ours_judged"] else "Ours의 판정은 아직 없다. ")
             + f"Ours의 T1(픽셀부터 계산) TTFT 평균은 {f(o['turn1_ttft_mean_ms'])} ms, T2 {f(o['ttft_mean_by_turn_ms']['T2'])} / T3 {f(o['ttft_mean_by_turn_ms']['T3'])} ms, "
             f"생성 토큰 수 평균 {f(o['generated_tokens_mean'])}, 4096 토큰을 넘는 입력 {o['requests_above_4096']}건이다. "
             f"이미지의 N은 {r['geometry']['N_min']:,}–{r['geometry']['N_max']:,}, layer당 저장 행 수 k는 {r['geometry']['k_min']:,}–{r['geometry']['k_max']:,}다.")
    L.append("")
    L.append("### 2. 짝지은 비교 (대화 단위 bootstrap 10,000회, seed 1234, 95% CI)")
    L.append("")
    L.append("| 비교 | 품질 차이, Avg (pp) [95% CI] | 결과가 다른 대화 | TTFT 차이 (ms) [95% CI] | TTFT 비율 [95% CI] | 생성 토큰이 같은 followup |")
    L.append("|---|---|---:|---|---|---:|")
    for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp"):
        p = P[other]
        qd = p.get("quality_diff_pp")
        L.append(f"| Ours − {other} | {ci(qd)} | {qd['conversations_with_different_outcome'] if qd else '—'} | {ci(p.get('ttft_diff_ms'), 1)} | "
                 f"{ci(p.get('ttft_ratio'), 3, False, 'ratio')} | {p.get('followup_tokens_equal', 0):,} / {p.get('followup_requests', 0):,} |")
    L.append("")
    L.append("차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다. 같은 대화·턴끼리 짝지었다. 품질 차이는 대화마다 세 stage의 승패 평균을 뺀 값이다. "
             "**날짜가 다른 실행끼리의 비교다**: Ours는 이번 실행, 상대는 위 표의 실행일에 잰 기록이다. 또 이번 본실험은 Ours 한 arm만 돌았고, "
             "기존 본실험은 대화마다 4 arm을 번갈아 돌렸다(HyperInfer 실행은 한 arm).")
    L.append("")
    L.append("### 3. gate")
    L.append("")
    L += gates_md(r, tests, check)
    pilot = (r["gates"]["pilot"] or {}).get("pilot_table")
    if pilot:
        L.append("### 4. 파일럿(40 conversations): FullLoad를 같은 세션에서 다시 잼")
        L.append("")
        L.append("| 방법 | followup 요청 | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for name, s in pilot["methods"].items():
            if name.startswith(PYR) or not s.get("requests"):
                continue
            L.append(f"| {name} | {s['requests']} | {f(s['ttft_mean_ms'])} | {f(s['ttft_p50_ms'])} | {f(s['ttft_p95_ms'])} | {f(s['ssd_mb_per_followup'])} |")
        fl = pilot["fullload_this_session_over_recorded"]
        L.append("")
        L.append(f"날짜 간 변동: 같은 파일럿 요청에서 FullLoad의 followup TTFT는 이번 세션 / 기존 기록 = {ci(fl['followup_ttft_ratio'], 3, False, 'ratio')}, "
                 f"T1 TTFT는 {ci(fl['turn1_ttft_ratio'], 3, False, 'ratio')}다. 생성 토큰은 {fl['tokens_equal']:,} / {fl['requests']:,}요청에서 기존 기록과 같다. "
                 f"같은 세션 안에서 Ours / FullLoad TTFT 비율은 {ci(pilot['ours_over_fullload_same_session_ttft_ratio'], 3, False, 'ratio')}다. "
                 "이 단계는 4 arm(FullLoad, Ours 동기, Ours, Ours 두 번째)을 번갈아 돌렸다. 품질(판정)은 본실험 답에 대해서만 낸다.")
        L.append("")
    a, p = A[PYR], P[PYR]
    s = a["scores"] or {}
    L.append("### 부록. 참고 행: 기존 Ours (PyramidKV식 배분)")
    L.append("")
    L.append("| 방법 | 실행일 (UTC) | S1 | S2 | S3 | Avg | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |")
    L.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    L.append(f"| {PYR_LABEL} (`{pyr}`) | {a['measured_utc']} | {f(s.get('S1'), 2)} | {f(s.get('S2'), 2)} | {f(s.get('S3'), 2)} | {f(s.get('Avg'), 2)} | {f(a['ttft_mean_ms'])} | "
             f"{f(a['ttft_p50_ms'])} | {f(a['ttft_p95_ms'])} | {f(a['ssd_mb_per_followup'])} | {f(a['read_calls_per_followup'])} |")
    L.append("")
    L.append(f"Ours(균등) − 기존 Ours: 품질(Avg) {ci(p.get('quality_diff_pp'))} pp, TTFT 차이 {ci(p.get('ttft_diff_ms'), 1)} ms, TTFT 비율 {ci(p.get('ttft_ratio'), 3, False, 'ratio')}, "
             f"생성 토큰이 같은 followup {p.get('followup_tokens_equal', 0):,} / {p.get('followup_requests', 0):,}. 이 행은 비교표에 넣지 않는다. 날짜가 다른 실행끼리의 비교다.")
    L.append("")
    return L


def render(res, R):
    res = Path(res)
    config, status = R["config"], R["status"]
    L = [f"# ConvBench: Ours를 균등 25%로 바꿔 다시 측정 ({res.name})", ""]
    L.append(f"작성 {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC. 계약: `docs/convbench_uniform_contract.md` "
             f"(SHA256 `{config['contract_sha256'][:16]}…`). 측정 보고이며 GO/NO-GO 판정은 없다.")
    L.append("")
    L.append("Ours에서 PyramidKV식 layer 배분(LLaVA-NeXT `PYR-beta-raw`, LLaVA-1.5 `PYR-b20`)을 뺐다. 새 Ours는 모든 layer에서 k_l = ceil(0.25·N)개를 남긴다. "
             "중요도(image-only VisionZip), 원래 토큰 순서 저장, packed store, 비동기 읽기는 그대로다. 이번에 새로 잰 것은 Ours뿐이고 새로 판정한 것도 Ours의 답뿐이다. "
             "나머지 방법은 기존 실행의 같은 대화·턴 기록과 판정이다.")
    L.append("")
    L.append(f"드라이버 상태: `{status.get('stage')}`. 누적 장치 쓰기량(드라이버 시작 이후, 장치 전체 커널 카운터): {status.get('ssd_written_gb', '—')} GB "
             f"(예상 store 쓰기량 {status.get('expected_ssd_write_tb', '—')} TB).")
    L.append("")
    tests, check = R["tests"], R["check"]
    if tests and tests.get("suites"):
        L.append("공통 gate:")
        L.append("")
        for s in tests["suites"]:
            L.append(f"- 테스트, transformers {s['transformers']}: {s['ran']}개 실행, 새 실패 {len(s['new_failures'])}개, 이전부터 실패하던 테스트 {len(s['failed']) - len(s['new_failures'])}개.")
        L.append(f"- 새 테스트 `tests/{V.NEW_TEST}`: {tests['new_unit_tests']['ran']}개, {'통과' if tests['new_unit_tests']['ok'] else '실패'}.")
        if check:
            L.append(f"- 판정기 확인(gate 7): {check['status']}. 본실험 기록의 Ours 답을 빈 cache로 다시 판정해 기록된 판정과 비교했다(모델당 파일럿 대화 {check['conversations_per_model']}개, "
                     f"새 판정 {check.get('judged_now')}건).")
        L.append("")
    for model in C.MODELS:
        L += model_md(R["models"][model], tests, check, res)
    post = R["posthoc"]
    if post:
        L.append("## 본실험 전체 확인 (posthoc, 판정 아님)")
        L.append("")
        for model in C.MODELS:
            m = post["models"].get(model) or {}
            g1, g5 = m.get("gate1_layer_budget_all_conversations"), m.get("gate5_turn1_tokens_all_conversations")
            if g1:
                L.append(f"- {C.MODEL_NAME[model]}: 모든 layer k_l = ceil(0.25·N)인 대화 {g1['conversations_pass']} / {g1['conversation_count']}, "
                         f"읽기 바이트가 기존 Ours 기록과 같은 followup {g1['followup_requests'] - g1['byte_mismatches']:,} / {g1['followup_requests']:,}, "
                         f"T1 생성 토큰이 기존 다섯 기록과 모두 같은 대화 {g5['conversations'] - g5['mismatches']:,} / {g5['conversations']:,}, 실패한 요청 {m.get('failed_requests')}개.")
        L.append(f"- 이 실행 밖의 `results/`, `runs/`, `kvstore*` 기존 파일: {'변경 없음' if post.get('existing_files_unchanged') else '목록이 달라짐(추가된 파일은 다른 작업; gates/posthoc.json 참고)'}.")
        L.append("")
    L.append("## 재현")
    L.append("")
    L.append(f"- 실행: `scripts/run_convbench_uniform.sh results/{res.name}` (freeze → 사전 점검 → 테스트 → 판정기 확인 → 모델별 gate → 파일럿 → admission → main → 판정 → posthoc → 보고서).")
    L.append("- 코드: `scripts/ours_uniform_common.py`(벡터 교체, store 검사, 통계), `scripts/convbench_uniform_common.py`, `scripts/260`(실행), `261`(gate), `262`(판정), "
             "`263`(보고서), `264`(드라이버), 테스트 `tests/test_convbench_uniform.py`.")
    L.append(f"- 요청별 기록: `results/{res.name}/<model>/<phase>/conversations/<conversation>.json.gz`, 판정: `results/{res.name}/judge/<model>/`, gate: `results/{res.name}/gates/`.")
    L.append("")
    return "\n".join(L)


def write_csv(res, R):
    res = Path(res)
    with (res / "arms.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "method", "role", "measured_utc", "measured_in_this_run", "followup_requests", "S1", "S2", "S3", "Avg",
                    "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ssd_mb_per_followup", "read_calls_per_followup"])
        for model in C.MODELS:
            r = R["models"][model]
            if not r["main_done"]:
                continue
            for name in ORDER + (PYR,):
                a = r["arms"][name]
                s = a["scores"] or {}
                num = lambda x, n=3: "" if x is None else f"{x:.{n}f}"      # noqa: E731
                w.writerow([r["label"], "ConvBench", "Ours(PYR)" if name == PYR else name, "appendix reference row" if name == PYR else "main table",
                            a["measured_utc"], int(a["this_run"]), a["requests"], num(s.get("S1"), 4), num(s.get("S2"), 4), num(s.get("S3"), 4), num(s.get("Avg"), 4),
                            num(a["ttft_mean_ms"]), num(a["ttft_p50_ms"]), num(a["ttft_p95_ms"]), num(a["ssd_mb_per_followup"]), num(a["read_calls_per_followup"])])
    with (res / "paired.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "comparison", "role", "metric", "value", "ci_low", "ci_high", "clusters_conversations", "resamples", "seed",
                    "measured_on_different_days"])
        for model in C.MODELS:
            r = R["models"][model]
            if not r["main_done"]:
                continue
            for other, p in r["paired"].items():
                label = "Ours(PYR)" if other == PYR else other
                for metric, key in (("quality_diff_pp", "diff"), ("ttft_diff_ms", "diff"), ("ttft_ratio", "ratio")):
                    d = p.get(metric)
                    if not d:
                        continue
                    w.writerow([r["label"], "ConvBench", f"Ours - {label}" if key == "diff" else f"Ours / {label}", "appendix reference" if other == PYR else "main",
                                metric, f"{d[key]:.6f}", f"{d['ci_low']:.6f}", f"{d['ci_high']:.6f}", d["clusters"], d["resamples"], d["seed"], 1])


def plain(o):
    if isinstance(o, dict):
        return {str(k): plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [plain(v) for v in o]
    if isinstance(o, np.ndarray):
        return plain(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def write_summary(res, R):
    """summary.json: the numbers of the report's tables (what a combined table of several runs reads)."""
    res = Path(res)
    summary = {"run": res.name, "dataset": "ConvBench",
               "models": {m: {k: R["models"][m].get(k) for k in ("label", "main_done", "arms", "paired", "conversations", "requests")}
                          | {"pilot": ((R["models"][m]["gates"]["pilot"] or {}).get("pilot_table")),
                             "gates": {k: (v or {}).get("status") for k, v in R["models"][m]["gates"].items()}} for m in C.MODELS},
               "gates": {"tests": (R["tests"] or {}).get("status"), "judge_check": (R["check"] or {}).get("status")}}
    C.atomic_json(res / "summary.json", plain(summary))
    return summary


def build(res):
    res = Path(res)
    config = json.loads((res / "config.json").read_text())
    index, _ = C.load_index()
    return {"config": config, "status": read_status(res), "tests": C.read_json(res / "gates" / "tests.json"),
            "check": C.read_json(res / "gates" / "judge_check.json"), "posthoc": C.read_json(res / "gates" / "posthoc.json"),
            "models": {m: model_report(res, m, index) for m in C.MODELS}}


def read_status(res):
    return C.read_json(Path(res) / "status.json") or {}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True)
    args = p.parse_args()
    res = args.res.resolve()
    assert res.parent == ROOT / "results" and res.name.startswith(C.RUN_PREFIX)
    R = build(res)
    (res / "report.md").write_text(render(res, R), encoding="utf-8")
    if any(R["models"][m]["main_done"] for m in C.MODELS):
        write_csv(res, R)
        write_summary(res, R)
    print(json.dumps({"report": str(res / "report.md"), "main_done": {m: R["models"][m]["main_done"] for m in C.MODELS}}))


if __name__ == "__main__":
    main()
