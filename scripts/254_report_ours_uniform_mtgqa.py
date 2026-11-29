#!/usr/bin/env python3
"""Report of an MT-GQA run with the uniform Ours (scripts/252): results/<run>/report.md, arms.csv, paired.csv, summary.json.

Reads committed rows only.  Ours is this run's main phase; ReComp, FullLoad, IMPRESS, HyperInfer and the earlier Ours
(PyramidKV-style allocation; appendix only) are the earlier runs' rows of the same image, dialogue and turn.
A measurement report: no GO / NO-GO verdict.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import ours_uniform_common as UC  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V = load_script("_ours_uniform_mtgqa_gates", "253_validate_ours_uniform_mtgqa.py")
E = V.E
ORDER = ("ReComp", "FullLoad", "IMPRESS", "HyperInfer", "Ours")
PYR = "Ours(PYR)"
GATE_ROWS = (("gate1_layer_budget", "1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours"),
             ("gate2_rows_equal_fullload_store", "2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 단위)"),
             ("gate3_question_independent", "3. 질문 무관 (인덱스 표·행 수·배치)"),
             ("gate4_sync_equals_async", "4a. Ours 동기 = 비동기"),
             ("gate4_repeat", "4b. Ours 두 번 실행 동일"),
             ("gate5_turn1_tokens_equal_earlier_runs", "5. T1 생성 토큰 = 기존 다섯 기록"))


def utc_day(ts):
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def days(cells_rows):
    ts = [r["completed_at_unix"] for r in cells_rows]
    a, b = utc_day(min(ts)), utc_day(max(ts))
    return a if a == b else f"{a} – {b[5:]}"


def f(x, n=1, sign=False):
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def ci(d, n=2, sign=True, key="diff"):
    return f"{f(d[key], n, sign)} [{f(d['ci_low'], n, sign)}, {f(d['ci_high'], n, sign)}]"


def gate_cell(doc, key):
    if doc is None:
        return "기록 없음"
    g = doc.get("gates", {}).get(key)
    if g is None:
        return doc.get("status", "?")
    if key == "gate1_layer_budget":
        detail = f"이미지 {g['images_pass']} / {g['image_count']}, 요청 {g['followup_requests'] - g['byte_mismatches']:,} / {g['followup_requests']:,}"
    elif key == "gate2_rows_equal_fullload_store":
        detail = f"이미지 {g['images_pass']} / {g['image_count']}, K·V 행 {g['kv_rows_compared']:,}개 중 다른 행 {g['kv_rows_different']:,}"
        if g.get("separator_rows_compared"):
            detail += f", separator 행 {g['separator_rows_compared']:,}개 중 {g['separator_rows_different']:,}"
    elif key == "gate3_question_independent":
        detail = f"이미지 {g.get('images_pass', 0)} / {g.get('image_count', 0)}"
    elif key == "gate5_turn1_tokens_equal_earlier_runs":
        detail = f"대화 {g['dialogues'] - g['mismatches']:,} / {g['dialogues']:,}"
    else:
        detail = f"{g['requests'] - g['mismatches']:,} / {g['requests']:,}"
    return f"{g['status']} ({detail})"


def build(top):
    top = Path(top)
    model = E.model_of(top)
    config = V.frozen(top)
    cfg = config["models"][model]
    manifest = json.loads((top / "manifest.json").read_text())
    sub = top / E.MODEL_DIR[model]
    gates = {}
    for name in ("tests", "gate", "dev", "admission", "posthoc"):
        p = top / "gates" / f"{name}.json"
        gates[name] = json.loads(p.read_text()) if p.exists() else None
    status = json.loads((ROOT / "results" / top.name / "status.json").read_text()) if (ROOT / "results" / top.name / "status.json").exists() else {}
    main_done = (sub / "main_execution_complete.json").exists()
    out = {"run": top.name, "model": model, "label": cfg["label"], "config": config, "cfg": cfg, "gates": gates, "status": status,
           "main_done": main_done, "manifest": manifest}
    if not main_done:
        return out
    image_of = {d["dialog_id"]: d["image_id"] for d in manifest["dialogues"]}
    keys = sorted((d, t) for d in manifest["phase_dialogue_ids"]["main"] for t in (1, 2, 3))
    rows = V.committed_rows(sub, "main")
    ours = {(d, t): rows[(cfg["ours"], d, t)] for d, t in keys}
    ref = V.reference_rows(model, manifest["phase_images"]["main"])
    raw = {**{k: v for k, v in ref.items()}, "Ours": ours}
    cells = {name: V.cells_of(r, image_of) for name, r in raw.items()}
    arms = {}
    for name in ORDER + (PYR,):
        s = UC.summary(cells[name])
        by_turn = {t: float(100 * np.mean([c["score"] for k, c in cells[name].items() if k[1] == t])) for t in (1, 2, 3)}
        t1 = np.array([c["ttft"] for k, c in cells[name].items() if k[1] == 1])
        arms[name] = dict(s, em_by_turn=by_turn, turn1_ttft_mean_ms=float(t1.mean()), measured_utc=days(raw[name].values()),
                          this_run=name == "Ours", requests_all_turns=len(cells[name]))
    paired = {}
    for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp", PYR):
        a, b = cells["Ours"], cells[other]
        em = UC.per_cluster(a, b, "score")
        tt = UC.per_cluster(a, b, "ttft")
        paired[other] = {"em_diff_pp": UC.paired_diff(em * [100, 100, 1]), "ttft_diff_ms": UC.paired_diff(tt), "ttft_ratio": UC.paired_ratio(tt),
                         "followup_tokens_equal": int(sum(a[k]["tokens"] == b[k]["tokens"] for k in a if k[1] > 1)),
                         "followup_requests": int(sum(1 for k in a if k[1] > 1)),
                         "only_ours_correct": int(sum(a[k]["score"] > b[k]["score"] for k in a if k[1] > 1)),
                         "only_other_correct": int(sum(a[k]["score"] < b[k]["score"] for k in a if k[1] > 1))}
    n = np.array([r["N_content"] for r in ours.values()])
    t1 = [r for (d, t), r in ours.items() if t == 1]
    out.update(arms=arms, paired=paired, requests=len(ours), images=len(manifest["phase_images"]["main"]),
               dialogues=len(manifest["phase_dialogue_ids"]["main"]),
               geometry={"N_min": int(n.min()), "N_max": int(n.max()), "k_min": UC.uniform_count(int(n.min())), "k_max": UC.uniform_count(int(n.max()))},
               wall_hours=(max(r["completed_at_unix"] for r in ours.values()) - min(r["completed_at_unix"] for r in ours.values())) / 3600,
               t1_ttft_mean_ms=float(np.mean([r["ttft_ms"] for r in t1])))
    return out


def write_csv(top, R):
    res = ROOT / "results" / top.name
    with (res / "arms.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "method", "role", "measured_utc", "measured_in_this_run", "followup_requests", "followup_em", "em_t1", "em_t2", "em_t3",
                    "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ssd_mb_per_followup", "read_calls_per_followup"])
        for name in ORDER + (PYR,):
            a = R["arms"][name]
            w.writerow([R["label"], "MT-GQA", name, "appendix reference row" if name == PYR else "main table", a["measured_utc"], int(a["this_run"]), a["requests"],
                        f"{a['quality']:.4f}", f"{a['em_by_turn'][1]:.4f}", f"{a['em_by_turn'][2]:.4f}", f"{a['em_by_turn'][3]:.4f}",
                        f"{a['ttft_mean_ms']:.3f}", f"{a['ttft_p50_ms']:.3f}", f"{a['ttft_p95_ms']:.3f}", f"{a['ssd_mb_per_followup']:.3f}",
                        f"{a['read_calls_per_followup']:.3f}"])
    with (res / "paired.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["model", "dataset", "comparison", "role", "metric", "value", "ci_low", "ci_high", "clusters_images", "followup_requests", "resamples", "seed",
                    "measured_on_different_days"])
        for other, p in R["paired"].items():
            for metric, key in (("em_diff_pp", "diff"), ("ttft_diff_ms", "diff"), ("ttft_ratio", "ratio")):
                d = p[metric]
                w.writerow([R["label"], "MT-GQA", f"Ours - {other}" if key == "diff" else f"Ours / {other}", "appendix reference" if other == PYR else "main",
                            metric, f"{d[key]:.6f}", f"{d['ci_low']:.6f}", f"{d['ci_high']:.6f}", d["clusters"], p["followup_requests"], d["resamples"], d["seed"], 1])


def render(top, R):
    cfg, gates, model = R["cfg"], R["gates"], R["model"]
    pyr = UC.PYR_VECTOR[model]
    L = []
    L.append(f"# {R['label']} × MT-GQA: Ours를 균등 25%로 바꿔 다시 측정 ({R['run']})")
    L.append("")
    L.append(f"작성 {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC. 계약: `docs/ours_uniform_mtgqa_{model}_contract.md` "
             f"(SHA256 `{R['config']['contract_sha256'][:16]}…`). 측정 보고이며 GO/NO-GO 판정은 없다.")
    L.append("")
    L.append(f"Ours에서 PyramidKV식 layer 배분(`{pyr}`)을 뺐다. 새 Ours는 모든 layer에서 k_l = ceil(0.25·N)개를 남긴다(균등 문서 "
             f"`{cfg['vector']['source']}`). 중요도(image-only VisionZip), 원래 토큰 순서 저장, packed store, 비동기 읽기는 그대로다. "
             "이번에 새로 잰 것은 Ours뿐이고, 나머지 방법은 기존 실행의 같은 이미지·대화·턴 기록이다.")
    L.append("")
    if not R["main_done"]:
        adm = gates["admission"]
        L.append("## 상태")
        L.append("")
        L.append(f"본실험(main)을 실행하지 않았거나 끝나지 않았다. admission: **{(adm or {}).get('status', '기록 없음')}**. "
                 f"드라이버 상태: `{R['status'].get('stage')}`. 아래 gate 결과를 본다.")
        L.append("")
    else:
        A, P = R["arms"], R["paired"]
        o = A["Ours"]
        L.append("## 요약")
        L.append("")
        L.append(f"- Ours(균등 25%): followup EM {f(o['quality'], 2)}%, TTFT 평균 {f(o['ttft_mean_ms'])} ms (p50 {f(o['ttft_p50_ms'])}, p95 {f(o['ttft_p95_ms'])}), "
                 f"SSD {f(o['ssd_mb_per_followup'])} MB/followup, 읽기 호출 {f(o['read_calls_per_followup'])}회/followup. "
                 f"{R['images']} images, {R['dialogues']:,} dialogues, {R['requests']:,}요청.")
        for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp"):
            p = P[other]
            L.append(f"- Ours − {other}: EM {ci(p['em_diff_pp'])} pp, TTFT 비율 Ours / {other} {ci(p['ttft_ratio'], 3, False, 'ratio')}.")
        p = P[PYR]
        L.append(f"- 참고(기존 Ours `{pyr}` 대비): EM {ci(p['em_diff_pp'])} pp, TTFT 비율 {ci(p['ttft_ratio'], 3, False, 'ratio')}, "
                 f"읽기 바이트는 모든 요청에서 같다(gate 1).")
        L.append("- 상대 방법의 값은 다른 날짜에 잰 기록이다(아래 표의 실행일). 날짜 간 변동은 4절의 FullLoad 재측정 값을 본다.")
        L.append("")
        L.append("## 1. 결과 표")
        L.append("")
        L.append("| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        for name in ORDER:
            a = A[name]
            L.append(f"| {name} | {a['measured_utc']}{' (이번 실행)' if a['this_run'] else ''} | {f(a['quality'], 2)} | {f(a['ttft_mean_ms'])} | {f(a['ttft_p50_ms'])} | "
                     f"{f(a['ttft_p95_ms'])} | {f(a['ssd_mb_per_followup'])} | {f(a['read_calls_per_followup'])} |")
        L.append("")
        L.append(f"EM, TTFT, 읽기량은 재사용 턴(T2–T3, {o['requests']:,}요청) 기준이다. Ours만 이번 실행의 값이고 나머지는 기존 실행의 같은 이미지·대화·턴 기록이다 "
                 f"(ReComp·FullLoad·IMPRESS: `{cfg['reference_rows']['main']['run']}`, HyperInfer: `{cfg['reference_rows']['hyperinfer']['run']}`). "
                 f"Ours의 턴별 EM은 T1 {f(o['em_by_turn'][1], 2)} / T2 {f(o['em_by_turn'][2], 2)} / T3 {f(o['em_by_turn'][3], 2)}, T1(픽셀부터 계산) TTFT 평균은 {f(R['t1_ttft_mean_ms'])} ms다. "
                 f"이미지의 N은 {R['geometry']['N_min']:,}–{R['geometry']['N_max']:,}, layer당 저장 행 수 k는 {R['geometry']['k_min']:,}–{R['geometry']['k_max']:,}다.")
        L.append("")
        L.append("## 2. 짝지은 비교 (이미지 단위 bootstrap 10,000회, seed 1234, 95% CI)")
        L.append("")
        L.append("| 비교 | EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 [95% CI] | Ours만 정답 / 상대만 정답 | 생성 토큰이 같은 followup |")
        L.append("|---|---|---|---|---:|---:|")
        for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp"):
            p = P[other]
            L.append(f"| Ours − {other} | {ci(p['em_diff_pp'])} | {ci(p['ttft_diff_ms'], 1)} | {ci(p['ttft_ratio'], 3, False, 'ratio')} | "
                     f"{p['only_ours_correct']:,} / {p['only_other_correct']:,} | {p['followup_tokens_equal']:,} / {p['followup_requests']:,} |")
        L.append("")
        L.append("차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다. 같은 이미지·대화·턴끼리 짝지었다. **날짜가 다른 실행끼리의 비교다**: Ours는 이번 실행, "
                 "상대는 위 표의 실행일에 잰 기록이다. 또 이번 본실험은 Ours 한 arm만 돌았고, 기존 본실험은 대화마다 4 arm을 번갈아 돌렸다(HyperInfer 실행은 한 arm).")
        L.append("")
    # ---- gates
    L.append("## 3. gate" if R["main_done"] else "## gate")
    L.append("")
    L.append("| gate | 4장 | DEV 40장 |")
    L.append("|---|---|---|")
    for key, label in GATE_ROWS:
        L.append(f"| {label} | {gate_cell(gates['gate'], key)} | {gate_cell(gates['dev'], key)} |")
    t = gates["tests"]
    L.append(f"| 6. 기존 테스트에 새 실패 없음 | {(t or {}).get('status', '기록 없음')} | (공통) |")
    L.append("")
    L.append(f"admission: **{(gates['admission'] or {}).get('status', '기록 없음')}**")
    L.append("")
    if t:
        for s in t["suites"]:
            L.append(f"- 테스트, transformers {s['transformers']}: {s['ran']}개 실행, 새 실패 {len(s['new_failures'])}개, 이전부터 실패하던 테스트 {len(s['failed']) - len(s['new_failures'])}개.")
        L.append(f"- 새 테스트 `tests/{V.NEW_TEST}`: {t['new_unit_tests']['ran']}개, {'통과' if t['new_unit_tests']['ok'] else '실패'}.")
    for name, label in (("gate", "4장"), ("dev", "DEV 40장")):
        g = gates[name]
        if not g or "gates" not in g:
            continue
        q = g["gates"]["gate3_question_independent"].get("payload_summary")
        if q:
            L.append(f"- {label}, gate 3 참고(판정 아님): 질문 쌍 {q['question_pairs']}개 중 프롬프트 토큰 길이가 같은 쌍 {q['equal_prompt_length_pairs']}개는 payload까지 같은 쌍이 "
                     f"{q['equal_prompt_length_pairs_with_equal_payload']}개, 길이가 다른 쌍 {q['different_prompt_length_pairs']}개는 {q['different_prompt_length_pairs_with_equal_payload']}개다.")
        failed = g.get("failed") or []
        if failed:
            L.append(f"- {label}: FAIL 항목 {', '.join(failed)}. 자세한 내용은 `runs/{R['run']}/gates/{name}.json`.")
    L.append("")
    # ---- pilot
    pilot = (gates["dev"] or {}).get("pilot_table")
    if pilot:
        L.append("## 4. 파일럿(DEV 40장): FullLoad를 같은 세션에서 다시 잼" if R["main_done"] else "## 파일럿(DEV 40장)")
        L.append("")
        L.append("| 방법 | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |")
        L.append("|---|---:|---:|---:|---:|---:|")
        for name, s in pilot["methods"].items():
            if PYR in name:
                continue
            L.append(f"| {name} | {f(s['quality'], 2)} | {f(s['ttft_mean_ms'])} | {f(s['ttft_p50_ms'])} | {f(s['ttft_p95_ms'])} | {f(s['ssd_mb_per_followup'])} |")
        fl = pilot["fullload_this_session_over_earlier_record"]
        L.append("")
        L.append(f"날짜 간 변동: 같은 DEV 요청에서 FullLoad의 followup TTFT는 이번 세션 / 기존 기록 = {ci(fl['followup_ttft_ratio'], 3, False, 'ratio')}, "
                 f"T1 TTFT는 {ci(fl['turn1_ttft_ratio'], 3, False, 'ratio')}다. 생성 토큰은 {fl['tokens_equal']:,} / {fl['requests']:,}요청에서 기존 기록과 같다. "
                 f"같은 세션 안에서 Ours / FullLoad TTFT 비율은 {ci(pilot['ours_over_fullload_same_session_ttft_ratio'], 3, False, 'ratio')}다. "
                 "이 단계는 4 arm(FullLoad, Ours 동기, Ours, Ours 두 번째)을 번갈아 돌렸다.")
        L.append("")
    if R["main_done"]:
        A, P = R["arms"], R["paired"]
        post = gates["posthoc"] or {}
        L.append("## 5. 본실험 전체 확인 (posthoc, 판정 아님)")
        L.append("")
        g1, g5 = post.get("gate1_layer_budget_all_images"), post.get("gate5_turn1_tokens_all_dialogues")
        if g1:
            L.append(f"- layer 배분: {g1['images_pass']} / {g1['image_count']} 이미지에서 모든 layer k_l = ceil(0.25·N). "
                     f"읽기 바이트가 기존 Ours 기록과 같은 followup {g1['followup_requests'] - g1['byte_mismatches']:,} / {g1['followup_requests']:,}.")
        if g5:
            L.append(f"- T1 생성 토큰이 기존 다섯 기록(ReComp, FullLoad, IMPRESS, 기존 Ours, HyperInfer)과 모두 같은 대화 {g5['dialogues'] - g5['mismatches']:,} / {g5['dialogues']:,}.")
        if post:
            L.append(f"- 이 실행 밖의 `results/`, `runs/`, `kvstore*` 기존 파일: {'변경 없음' if post.get('existing_files_unchanged') else '목록이 달라짐(추가된 파일은 다른 작업; gates/posthoc.json 참고)'}.")
        L.append(f"- 본실험 요청 구간 {f(R['wall_hours'], 2)}시간. 누적 장치 쓰기량(드라이버 시작 이후, 장치 전체 커널 카운터): {R['status'].get('ssd_written_gb', '?')} GB.")
        L.append("")
        a, p = A[PYR], P[PYR]
        L.append("## 부록. 참고 행: 기존 Ours (PyramidKV식 배분)")
        L.append("")
        L.append("| 방법 | 실행일 (UTC) | followup EM (%) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |")
        L.append("|---|---|---:|---:|---:|---:|---:|---:|")
        L.append(f"| 기존 Ours (`{pyr}`) | {a['measured_utc']} | {f(a['quality'], 2)} | {f(a['ttft_mean_ms'])} | {f(a['ttft_p50_ms'])} | {f(a['ttft_p95_ms'])} | "
                 f"{f(a['ssd_mb_per_followup'])} | {f(a['read_calls_per_followup'])} |")
        L.append("")
        L.append(f"Ours(균등) − 기존 Ours: EM {ci(p['em_diff_pp'])} pp, TTFT 차이 {ci(p['ttft_diff_ms'], 1)} ms, TTFT 비율 {ci(p['ttft_ratio'], 3, False, 'ratio')}. "
                 f"Ours만 정답 {p['only_ours_correct']:,} / 기존 Ours만 정답 {p['only_other_correct']:,}, 생성 토큰이 같은 followup {p['followup_tokens_equal']:,} / {p['followup_requests']:,}. "
                 "이 행은 비교표에 넣지 않는다. 날짜가 다른 실행끼리의 비교다.")
        L.append("")
    L.append("## 재현")
    L.append("")
    L.append(f"- 실행: `scripts/run_ours_uniform_mtgqa.sh runs/{R['run']}` (freeze → 테스트 → gate → dev → admission → main → posthoc → 보고서).")
    L.append("- 코드: `scripts/ours_uniform_common.py`(벡터 교체, store 검사, 통계), `scripts/252`(실행), `253`(gate), `254`(보고서), 테스트 `tests/test_ours_uniform.py`.")
    L.append(f"- 요청별 기록: `runs/{R['run']}/{E.MODEL_DIR[model]}/<phase>/images/<image>/<attempt>/raw.jsonl.gz`, gate: `runs/{R['run']}/gates/`.")
    L.append("")
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    top = args.run.resolve()
    R = build(top)
    res = ROOT / "results" / top.name
    res.mkdir(parents=True, exist_ok=True)
    (res / "report.md").write_text(render(top, R))
    if R["main_done"]:
        write_csv(top, R)
        E.atomic_json(res / "summary.json", {"run": R["run"], "model": R["model"], "label": R["label"], "dataset": "MT-GQA", "arms": R["arms"], "paired": R["paired"],
                                             "requests": R["requests"], "images": R["images"], "dialogues": R["dialogues"],
                                             "pilot": (R["gates"]["dev"] or {}).get("pilot_table"),
                                             "gates": {k: (v or {}).get("status") for k, v in R["gates"].items()}})
    print(json.dumps({"report": str(res / "report.md"), "main_done": R["main_done"]}))


if __name__ == "__main__":
    main()
