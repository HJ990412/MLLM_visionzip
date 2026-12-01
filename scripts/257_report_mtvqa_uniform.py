#!/usr/bin/env python3
"""Report of the MT-VQA run with the uniform Ours (scripts/255): results/<run>/report.md, arms.csv, paired.csv, summary.json.

Reads committed rows only; written again after each model's main phase.  LLaVA-1.5: HyperInfer and Ours are this
run's rows, ReComp / FullLoad / IMPRESS the rows of the 2026-11-18 run (same image, dialogue, turn).  LLaVA-NeXT:
ReComp, FullLoad, HyperInfer, Ours are this run's rows; IMPRESS exists only in the dev phase (40 images).
The earlier Ours (PyramidKV-style allocation) is an appendix reference row.  A measurement report: no verdict.
"""
from __future__ import annotations

import argparse
import csv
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

import mtvqa_uniform_common as MC  # noqa: E402
import ours_uniform_common as UC  # noqa: E402
from mmimpress.mtvqa25k.adapter import read_rows  # noqa: E402
from mmimpress.mtvqa25k.scorer import independent_score  # noqa: E402

MODEL_DIR = {"next": "llava_next", "l15": "llava15"}
LABEL = {"next": "LLaVA-NeXT-7B", "l15": "LLaVA-1.5-7B"}
L15_REF_RUN = ROOT / "runs/llava15_mtvqa_impress_code_20261118T053221Z"
ORDER = ("ReComp", "FullLoad", "IMPRESS", "HyperInfer", "Ours")
PYR = "Ours(PYR)"
GATE_ROWS = (("U1_layer_budget", "U1. 모든 layer k_l = ceil(0.25·N), 읽기 바이트 = 기존 Ours"),
             ("U2_rows_equal_fullload_store", "U2. Ours store의 K·V 행 = FullLoad store의 같은 토큰 행"),
             ("U3_question_independent", "U3. 질문 무관"),
             ("U4_sync_equals_async", "U4a. Ours 동기 = 비동기"), ("U4_repeat", "U4b. Ours 두 번 실행 동일"),
             ("U5_turn1_tokens", "U5. T1 생성 토큰"),
             ("H1_hyperinfer_equals_impress", "H1. HyperInfer 출력 = IMPRESS"), ("H2_prefetch_off_equals_impress", "H2. prefetch 끔 ≡ IMPRESS"),
             ("H3_unread_rows_not_used", "H3. 읽지 않은 KV를 쓰지 않음"), ("H4_hyperinfer_repeat", "H4. HyperInfer 두 번 실행"),
             ("H5_no_read_started_after_stop", "H5. 멈춤 확인"), ("H6_hyperinfer_tokens_equal_recorded_impress", "H6. HyperInfer 토큰 = 11/18 IMPRESS 기록"))


def _cell(r):
    return (r["method_id"], r["dialog_id"], r["turn_id"], r["image_id"], float(r["score"]),
            float(independent_score(r["prediction"].lower(), r["annotation"])["vqa_score"]), float(r["ttft_ms"]), int(r["ssd_read_bytes"]),
            int(r.get("ssd_preads") or 0), tuple(r["generated_token_ids"]), float(r.get("completed_at_unix") or 0.0))


def _image(args):
    folder, methods, style = Path(args[0]), args[1], args[2]
    try:
        if style == "pyr":
            from mmimpress.mtvqa25k_packed import reference as REF
            rows = REF.committed_raw(folder)[0]
        else:
            commit = json.loads((folder / "COMMITTED.json").read_text())
            rows = read_rows(folder / commit["attempt_id"] / "raw.jsonl")
        return [_cell(r) for r in rows if r["method_id"] in methods]
    except Exception as exc:      # noqa: BLE001  (recorded)
        return [("ERROR", folder.name, 0, repr(exc))]


def load_cells(folder, images, methods, style="run"):
    """{method: {(dialog, turn): cell}} of the committed images of a phase folder (<...>/images)."""
    out, errors = {m: {} for m in methods}, []
    with Pool(12) as pool:
        for batch in pool.imap(_image, [(str(Path(folder) / i), tuple(methods), style) for i in images], chunksize=64):
            for c in batch:
                if c[0] == "ERROR":
                    errors.append(c[1:]); continue
                out[c[0]][(c[1], c[2])] = {"cluster": c[3], "score": c[4], "lower": c[5], "ttft": c[6], "bytes": c[7], "calls": c[8], "tokens": c[9], "at": c[10]}
    return out, errors


def commit_days(folder, images):
    """Date range of an earlier run's phase folder, from the mtime of its per-image commit records (its rows carry no wall-clock time)."""
    ts = [p.stat().st_mtime for p in (Path(folder) / i / "COMMITTED.json" for i in images) if p.exists()]
    return _span(ts) if ts else "?"


def _span(ts):
    a, b = (time.strftime("%Y-%m-%d", time.gmtime(x)) for x in (min(ts), max(ts)))
    return a if a == b else f"{a} – {b[5:]}"


def days(cells, fallback=None):
    ts = [c["at"] for c in cells.values() if c["at"]]
    if not ts:
        return fallback or "?"
    a, b = (time.strftime("%Y-%m-%d", time.gmtime(x)) for x in (min(ts), max(ts)))
    return a if a == b else f"{a} – {b[5:]}"


def f(x, n=1, sign=False):
    return f"{x:+.{n}f}" if sign else f"{x:.{n}f}"


def ci(d, n=2, sign=True, key="diff"):
    return f"{f(d[key], n, sign)} [{f(d['ci_low'], n, sign)}, {f(d['ci_high'], n, sign)}]"


def arm_summary(cells, this_run, fallback=None):
    s = UC.summary(cells)
    s.update(quality_lower=float(100 * np.mean([c["lower"] for k, c in cells.items() if k[1] > 1])),
             quality_by_turn={t: float(100 * np.mean([c["score"] for k, c in cells.items() if k[1] == t])) for t in (1, 2, 3)},
             turn1_ttft_mean_ms=float(np.mean([c["ttft"] for k, c in cells.items() if k[1] == 1])), measured_utc=days(cells, fallback), this_run=this_run)
    return s


def pair(a, b):
    em = UC.per_cluster(a, b, "score"); lo = UC.per_cluster(a, b, "lower"); tt = UC.per_cluster(a, b, "ttft")
    fu = [k for k in a if k[1] > 1 and k in b]
    return {"score_diff_pp": UC.paired_diff(em * [100, 100, 1]), "score_lower_diff_pp": UC.paired_diff(lo * [100, 100, 1]),
            "ttft_diff_ms": UC.paired_diff(tt), "ttft_ratio": UC.paired_ratio(tt), "followup_requests": len(fu),
            "followup_tokens_equal": int(sum(a[k]["tokens"] == b[k]["tokens"] for k in fu))}


def model_result(top, model, config, manifest):
    sub = top / MODEL_DIR[model]
    gates = {}
    for name in ("gate", "dev", "admission"):
        p = top / "gates" / f"{model}_{name}.json"
        gates[name] = json.loads(p.read_text()) if p.exists() else None
    out = {"model": model, "label": LABEL[model], "gates": gates, "main_done": (sub / "main_execution_complete.json").exists()}
    if not out["main_done"]:
        prog = sub / "main_progress.json"
        out["progress"] = json.loads(prog.read_text()) if prog.exists() else None
        return out
    images = manifest["phase_images"]["main"]
    mine = config["models"][model]["phases"]["main"]["methods"]
    cells, errors = load_cells(sub / "main" / "images", images, mine)
    named = {MC.MAIN_DISPLAY[m]: cells[m] for m in mine}
    this = set(named)
    if model == "l15":
        old, e2 = load_cells(L15_REF_RUN / "main" / "images", images, [MC.RECOMP, MC.FULL, MC.IMPRESS, MC.L15_PYR_OURS])
        old_days = commit_days(L15_REF_RUN / "main" / "images", images)
        errors += e2
        named.update({"ReComp": old[MC.RECOMP], "FullLoad": old[MC.FULL], "IMPRESS": old[MC.IMPRESS], PYR: old[MC.L15_PYR_OURS]})
    else:
        old, e2 = load_cells(MC.NEXT_PYR_RUN / "llava" / "main" / "main" / "images", images, [MC.NEXT_PYR_OURS], style="pyr")
        old_days = commit_days(MC.NEXT_PYR_RUN / "llava" / "main" / "main" / "images", images)
        errors += e2
        named[PYR] = old[MC.NEXT_PYR_OURS]
    arms = {name: arm_summary(c, name in this, None if name in this else old_days) for name, c in named.items() if c}
    paired = {other: pair(named["Ours"], named[other]) for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp", PYR) if named.get(other)}
    ours = named["Ours"]
    out.update(arms=arms, paired=paired, images=len({c["cluster"] for c in ours.values()}), requests={n: len(c) for n, c in named.items()},
               read_errors=errors[:20], read_error_count=len(errors),
               wall_hours=(max(c["at"] for c in ours.values()) - min(c["at"] for c in ours.values())) / 3600)
    return out


def gate_cell(doc, key):
    if doc is None:
        return "기록 없음"
    g = doc.get("gates", {}).get(key)
    if g is None:
        return "—" if "gates" in doc else doc.get("status", "?")
    if "images_pass" in g:
        return f"{g['status']} (이미지 {g['images_pass']} / {g['image_count']})"
    if "dialogues" in g and "requests" not in g:
        return f"{g['status']} (대화 {g['dialogues'] - g['mismatches']:,} / {g['dialogues']:,})"
    if "requests" in g and "mismatches" in g:
        return f"{g['status']} ({g['requests'] - g['mismatches']:,} / {g['requests']:,})"
    return g["status"]


def render(top, config, results, status, prerun):
    L = [f"# MT-VQA 25k: Ours를 균등 25%로 바꾼 본실험 ({top.name})", "",
         f"작성 {time.strftime('%Y-%m-%d %H:%M', time.gmtime())} UTC. 계약: `docs/mtvqa_uniform_contract.md` (SHA256 `{config['contract_sha256'][:16]}…`). "
         "측정 보고이며 GO/NO-GO 판정은 없다.", "",
         "Ours에서 PyramidKV식 layer 배분을 뺐다. 새 Ours는 모든 layer에서 k_l = ceil(0.25·N)개를 남긴다. 중요도(image-only VisionZip), 원래 토큰 순서 저장, "
         "packed store, 비동기 읽기는 그대로다. LLaVA-1.5는 HyperInfer와 Ours를 새로 쟀고 ReComp·FullLoad·IMPRESS는 2026-11-18 기록과 짝지었다. "
         "LLaVA-NeXT는 원본 LLaVA 토큰열로 ReComp, FullLoad, HyperInfer, Ours를 한 실행에서 쟀다(IMPRESS는 dev 40장에서만).", ""]
    L += ["## 진행 상태", "",
          f"- 드라이버 단계: `{status.get('stage')}`, 완료 요청 {status.get('completed_requests', 0):,} / {status.get('expected_requests', 0):,}, "
          f"누적 장치 쓰기량 {status.get('ssd_written_gb', '?')} GB(드라이버 시작 이후, 장치 전체 커널 카운터)."]
    if prerun:
        w, d = prerun["expected_ssd_write"], prerun["expected_duration"]
        L.append(f"- 실행 전 예상: 요청 {prerun['expected_requests_total']:,}개, 쓰기량 {w['total_tb']:.2f} TB "
                 f"(LLaVA-1.5 {w['per_model_tb']['l15']:.2f} TB, LLaVA-NeXT {w['per_model_tb']['next']:.2f} TB), 소요 {d['total_hours']:.0f}시간({d['total_days']:.1f}일).")
    for g, label in (("tests", "테스트"), ("tokens", "tokens (LLaVA-NeXT T1 프롬프트 = 원본 LLaVA 토큰 ID)")):
        p = top / "gates" / f"{g}.json"
        doc = json.loads(p.read_text()) if p.exists() else None
        extra = ""
        if doc and g == "tokens":
            extra = f" ({doc['next_turn1']['match']:,} / {doc['next_turn1']['prompts']:,}; T2–T3 대리 이력 {doc['next_followup_proxy']['match']:,} / {doc['next_followup_proxy']['prompts']:,})"
        if doc and g == "tests":
            extra = " (" + "; ".join(f"transformers {s['transformers']}: {s['ran']}개 실행, 새 실패 {len(s['new_failures'])}개" for s in doc["suites"]) + ")"
        L.append(f"- gate {label}: **{(doc or {}).get('status', '기록 없음')}**{extra}")
    L.append("")
    for R in results:
        model = R["model"]
        L += [f"## {R['label']}", ""]
        if not R["main_done"]:
            p = R.get("progress") or {}
            L += [f"main이 끝나지 않았다(커밋된 이미지 {p.get('completed_images', 0):,} / {p.get('images', 25000):,}). 부분 결과는 표로 내지 않는다. "
                  f"admission: **{(R['gates']['admission'] or {}).get('status', '기록 없음')}**.", ""]
        else:
            A, P = R["arms"], R["paired"]
            L += ["### 결과 표", "", "| 방법 | 실행일 (UTC) | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출 수/followup |",
                  "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
            for name in ORDER:
                if name not in A:
                    continue
                a = A[name]
                L.append(f"| {name} | {a['measured_utc']}{' (이번 실행)' if a['this_run'] else ''} | {f(a['quality'], 2)} | {f(a['quality_lower'], 2)} | {f(a['ttft_mean_ms'])} | "
                         f"{f(a['ttft_p50_ms'])} | {f(a['ttft_p95_ms'])} | {f(a['ssd_mb_per_followup'])} | {f(a['read_calls_per_followup'])} |")
            o = A["Ours"]
            L += ["", f"{R['images']:,} images, followup(T2–T3) {o['requests']:,}요청 기준. Ours의 턴별 점수는 T1 {f(o['quality_by_turn'][1], 2)} / T2 {f(o['quality_by_turn'][2], 2)} / "
                  f"T3 {f(o['quality_by_turn'][3], 2)}, T1 TTFT 평균 {f(o['turn1_ttft_mean_ms'])} ms. main 요청 구간 {f(R['wall_hours'], 1)}시간."
                  + (" ReComp·FullLoad·IMPRESS는 2026-11-18 실행의 같은 이미지·대화·턴 기록이다(**날짜가 다른 실행끼리의 비교**)." if model == "l15"
                     else " 네 방법 모두 이번 실행에서 대화마다 번갈아 쟀다. IMPRESS는 main에 없다(아래 파일럿 표)."), ""]
            L += ["### 짝지은 비교 (이미지 단위 bootstrap 10,000회, seed 1234, 95% CI)", "",
                  "| 비교 | VQA score 차이 (pp) | (소문자 보조) | TTFT 차이 (ms) | TTFT 비율 | 생성 토큰이 같은 followup |", "|---|---|---|---|---|---:|"]
            for other in ("HyperInfer", "IMPRESS", "FullLoad", "ReComp"):
                if other not in P:
                    continue
                p = P[other]
                L.append(f"| Ours − {other} | {ci(p['score_diff_pp'])} | {ci(p['score_lower_diff_pp'])} | {ci(p['ttft_diff_ms'], 1)} | {ci(p['ttft_ratio'], 3, False, 'ratio')} | "
                         f"{p['followup_tokens_equal']:,} / {p['followup_requests']:,} |")
            L += ["", "차이는 Ours − 상대, 비율은 Ours / 상대(평균의 비)다."
                  + (" HyperInfer는 같은 실행, ReComp·FullLoad·IMPRESS는 2026-11-18 기록이다. 날짜 간 변동은 아래 파일럿의 재측정 값을 본다." if model == "l15"
                     else " 모두 같은 실행 안의 비교다. Ours − IMPRESS는 dev 40장 값만 있다(아래)."), ""]
        L += ["### gate", "", "| gate | 4장 | 40장 |", "|---|---|---|"]
        for key, label in GATE_ROWS:
            if key.startswith("H6") and model != "l15":
                continue
            L.append(f"| {label} | {gate_cell(R['gates']['gate'], key)} | {gate_cell(R['gates']['dev'], key)} |")
        L += ["", f"admission: **{(R['gates']['admission'] or {}).get('status', '기록 없음')}**", ""]
        dev = R["gates"]["dev"] or {}
        table = dev.get("dev_table")
        if table:
            L += ["### 파일럿 (dev 40장, 같은 세션)", "", "| 방법 | followup VQA score | (소문자 보조) | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup |", "|---|---:|---:|---:|---:|---:|---:|"]
            for m in table["methods"].values():
                L.append(f"| {m['display']} | {f(m['vqa_score'], 2)} | {f(m['vqa_score_case_insensitive'], 2)} | {f(m['ttft_mean_ms'])} | {f(m['ttft_p50_ms'])} | {f(m['ttft_p95_ms'])} | "
                         f"{f(m['ssd_mb_per_followup'])} |")
            L += ["", f"같은 세션의 TTFT 비율: Ours / HyperInfer {ci(table['ttft_ratio_ours_over_hyperinfer'], 3, False, 'ratio')}, "
                  f"Ours / FullLoad {ci(table['ttft_ratio_ours_over_fullload'], 3, False, 'ratio')}, "
                  f"HyperInfer / IMPRESS {ci(table['ttft_ratio_hyperinfer_over_impress'], 3, False, 'ratio')}. 이 단계는 {len(config['models'][model]['phases']['dev']['methods'])} arm을 번갈아 돌렸다."]
            cont = dev.get("continuity_with_20261118")
            if cont:
                for m, label in ((MC.FULL, "FullLoad"), (MC.IMPRESS, "IMPRESS")):
                    c = cont["methods"][m]
                    L.append(f"- 날짜 간 변동, {label}: 이번 세션 / 2026-11-18 기록의 followup TTFT 비율 {ci(c['followup']['ratio_of_means'], 3, False, 'ratio')}, "
                             f"T1 {ci(c['turn1']['ratio_of_means'], 3, False, 'ratio')}; 생성 토큰이 같은 요청 {c['tokens_equal_to_earlier_run']['equal']} / {c['tokens_equal_to_earlier_run']['requests']}.")
            v3 = dev.get("recomp_turn1_vs_v3")
            if v3 and "dialogues_with_a_v3_record" in v3:
                L.append(f"- 참고: ReComp T1 토큰이 v3 기록(legacy 토큰열)과 같은 대화 {v3['turn1_tokens_equal_to_v3']} / {v3['dialogues_with_a_v3_record']} (판정 아님).")
            L.append("")
        if R["main_done"] and PYR in R["arms"]:
            a, p = R["arms"][PYR], R["paired"][PYR]
            src = "2026-11-18 실행의 Ours(`PYR-b20`, 재배열 저장)" if model == "l15" else "2026-11-14 실행의 Ours(`PYR-beta-raw`, legacy 토큰열)"
            L += ["### 부록. 참고 행: 기존 Ours (PyramidKV식 배분)", "",
                  f"{src}: followup VQA score {f(a['quality'], 2)}, TTFT 평균 {f(a['ttft_mean_ms'])} ms, SSD {f(a['ssd_mb_per_followup'])} MB/followup ({a['measured_utc']}). "
                  f"Ours(균등) − 기존 Ours: 점수 {ci(p['score_diff_pp'])} pp, TTFT 비율 {ci(p['ttft_ratio'], 3, False, 'ratio')}. 비교표에는 넣지 않는다. "
                  "날짜·실행 조건이 다른 기록과의 비교다.", ""]
    post = top / "gates" / "posthoc.json"
    if post.exists():
        d = json.loads(post.read_text())
        L += ["## 실행 뒤 확인 (판정 아님)", "", f"- main 이미지의 layer 배분: {json.dumps(d.get('uniform_counts_main'), ensure_ascii=False)}",
              f"- 이 실행 밖의 기존 파일: {'변경 없음' if d.get('existing_files_unchanged') else '목록이 달라짐(추가된 파일은 다른 작업; gates/posthoc.json 참고)'}", ""]
    L += ["## 재현", "", f"- 실행: `scripts/run_mtvqa_uniform.sh runs/{top.name}`.",
          "- 코드: `scripts/mtvqa_uniform_common.py`, `scripts/ours_uniform_common.py`, `scripts/255`(실행; `249`를 불러 씀), `256`(gate), `257`(보고서), "
          "테스트 `tests/test_mtvqa_uniform.py`.", ""]
    return "\n".join(L)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    top = args.run.resolve()
    res = ROOT / "results" / top.name
    res.mkdir(parents=True, exist_ok=True)
    config = json.loads((top / "config.json").read_text())
    manifest = json.loads((top / "manifest.json").read_text())
    status = json.loads((res / "status.json").read_text()) if (res / "status.json").exists() else {}
    prerun = json.loads((res / "prerun.json").read_text()) if (res / "prerun.json").exists() else None
    results = [model_result(top, m, config, manifest) for m in MC.MODELS]
    (res / "report.md").write_text(render(top, config, results, status, prerun))
    done = [R for R in results if R["main_done"]]
    if done:
        with (res / "arms.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "dataset", "method", "role", "measured_utc", "measured_in_this_run", "followup_requests", "followup_vqa_score",
                        "followup_vqa_score_case_insensitive", "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "ssd_mb_per_followup", "read_calls_per_followup"])
            for R in done:
                for name, a in R["arms"].items():
                    w.writerow([R["label"], "MT-VQA 25k", name, "appendix reference row" if name == PYR else "main table", a["measured_utc"], int(a["this_run"]),
                                a["requests"], f"{a['quality']:.4f}", f"{a['quality_lower']:.4f}", f"{a['ttft_mean_ms']:.3f}", f"{a['ttft_p50_ms']:.3f}",
                                f"{a['ttft_p95_ms']:.3f}", f"{a['ssd_mb_per_followup']:.3f}", f"{a['read_calls_per_followup']:.3f}"])
        with (res / "paired.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["model", "dataset", "comparison", "role", "metric", "value", "ci_low", "ci_high", "clusters_images", "followup_requests", "resamples", "seed",
                        "other_measured_in_this_run"])
            for R in done:
                for other, pr in R["paired"].items():
                    for metric, key in (("score_diff_pp", "diff"), ("score_lower_diff_pp", "diff"), ("ttft_diff_ms", "diff"), ("ttft_ratio", "ratio")):
                        d = pr[metric]
                        w.writerow([R["label"], "MT-VQA 25k", f"Ours - {other}" if key == "diff" else f"Ours / {other}", "appendix reference" if other == PYR else "main",
                                    metric, f"{d[key]:.6f}", f"{d['ci_low']:.6f}", f"{d['ci_high']:.6f}", d["clusters"], pr["followup_requests"], d["resamples"], d["seed"],
                                    int(R["arms"][other]["this_run"])])
        summary = {"run": top.name, "dataset": "MT-VQA 25k",
                   "models": {R["model"]: {"label": R["label"], "arms": R["arms"], "paired": R["paired"], "images": R["images"],
                                           "pilot": (R["gates"]["dev"] or {}).get("dev_table")} for R in done}}
        tmp = res / ".summary.json.tmp"
        tmp.write_text(json.dumps(summary, ensure_ascii=False, indent=1)); tmp.replace(res / "summary.json")
    print(json.dumps({"report": str(res / "report.md"), "models_with_main": [R["model"] for R in done]}))


if __name__ == "__main__":
    main()
