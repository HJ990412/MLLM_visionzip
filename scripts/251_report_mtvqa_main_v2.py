#!/usr/bin/env python3
"""Report of the MT-VQA main v2 run (contract docs/mtvqa_main_v2_contract.md, section 9).

Reads committed rows only (this run's main phase; for LLaVA-1.5 also the ReComp / FullLoad / IMPRESS rows
of runs/llava15_mtvqa_impress_code_20261118T053221Z) and the recorded gate files; writes
results/<run>/report.md and report.json.  Not part of the freeze.  Can be run on a partial main phase
(the tables then cover the committed images and say so).

  python scripts/251_report_mtvqa_main_v2.py --run runs/mtvqa_main_v2_<UTC>
"""
from __future__ import annotations

import argparse
import hashlib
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

from mmimpress.mtvqa25k.adapter import read_rows  # noqa: E402
from mmimpress.mtvqa25k.scorer import independent_score  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V = load_script("_mtvqa_main_v2_report_gates", "250_validate_mtvqa_main_v2.py")
E = V.E
RECOMP, FULL, IMPRESS, HYPER = E.RECOMP, E.FULL, E.IMPRESS, E.HYPER
NAMES = ("ReComp", "FullLoad", "IMPRESS", "HyperInfer", "Ours")
H_KEYS = ("prefetched_bytes", "sync_bytes", "probe_wait_ms", "inflight_wait_ms", "sync_wait_ms", "select_ms", "sync_read_ms", "window_ms")
REF_DATE = "2026-11-18"


def method_id(model, name):
    return {"ReComp": RECOMP, "FullLoad": FULL, "IMPRESS": IMPRESS, "HyperInfer": HYPER, "Ours": E.OURS[model]}[name]


# ----------------------------------------------------------------- reading
def _slim(r):
    h = (r.get("result") or {}).get("hyperinfer") or {}
    return {"image": r["image_id"], "score": float(r["score"]), "lower": float(independent_score(r["prediction"].lower(), r["annotation"])["vqa_score"]),
            "ttft": float(r["ttft_ms"]), "bytes": int(r["ssd_read_bytes"]), "reads": int(r["ssd_preads"]),
            "tok": hashlib.sha1(json.dumps(r["generated_token_ids"]).encode()).hexdigest()[:16],
            "h": {k: h.get(k) for k in H_KEYS} if h else None}


def _image(args):
    folder, methods = Path(args[0]), set(args[1])
    cp = folder / "COMMITTED.json"
    if not cp.exists():
        return None
    commit = json.loads(cp.read_text())
    out = {}
    for r in read_rows(folder / commit["attempt_id"] / "raw.jsonl"):
        if r["method_id"] in methods:
            out[(r["method_id"], r["dialog_id"], r["turn_id"])] = _slim(r)
    return {"image": folder.name, "rows": out, "resumed": commit.get("resumed_inside_image", 0)}


def collect(phase_dir, images, methods, workers=12):
    cells, resumed, committed = {}, 0, 0
    with Pool(workers) as pool:
        for rec in pool.imap(_image, [(str(Path(phase_dir) / "images" / i), list(methods)) for i in images], chunksize=32):
            if rec is None:
                continue
            committed += 1; resumed += int(bool(rec["resumed"]))
            for (m, d, t), c in rec["rows"].items():
                cells.setdefault(m, {})[(d, t)] = c
    return cells, committed, resumed


# -------------------------------------------------------------------- stats
def summary(cells):
    fu = [c for (d, t), c in cells.items() if t > 1]
    t1 = [c for (d, t), c in cells.items() if t == 1]
    if not fu:
        return None
    ttft = np.array([c["ttft"] for c in fu])
    return {"followup_requests": len(fu), "vqa": 100 * float(np.mean([c["score"] for c in fu])), "vqa_lower": 100 * float(np.mean([c["lower"] for c in fu])),
            "t1_vqa": 100 * float(np.mean([c["score"] for c in t1])) if t1 else None,
            "ttft_mean": float(ttft.mean()), "ttft_p50": float(np.median(ttft)), "ttft_p95": float(np.percentile(ttft, 95)),
            "ssd_mb": float(np.mean([c["bytes"] for c in fu]) / 1e6), "reads": float(np.mean([c["reads"] for c in fu]))}


def per_image_sums(cells, images, key):
    acc = {i: 0.0 for i in images}
    for (d, t), c in cells.items():
        if t > 1 and c["image"] in acc:
            acc[c["image"]] += c[key]
    return np.array([acc[i] for i in images], dtype=np.float64)


def restrict_common(cells, names):
    """Keep, for every method, only the dialogues present (all three turns) for every method in ``names``."""
    dialogs = set.intersection(*({d for (d, t) in cells[n]} for n in names))
    dialogs = {d for d in dialogs if all((d, t) in cells[n] for n in names for t in (1, 2, 3))}
    for n in names:
        cells[n] = {k: v for k, v in cells[n].items() if k[0] in dialogs}
    return len(dialogs)


def bootstrap(model, cells, names, diffs, ratios):
    """Image-cluster paired bootstrap (10,000 resamples, seed 1234) over the images present for every method in ``names``
    (``restrict_common`` first).  One set of resample indices serves every comparison."""
    images = sorted({c["image"] for c in cells[names[0]].values()})
    if not images:
        return {}, 0
    count = per_image_sums({k: dict(v, one=1.0) for k, v in cells[names[0]].items()}, images, "one")
    S = {(n, key): per_image_sums(cells[n], images, key) for n in names for key in ("score", "lower", "ttft")}
    boot = {("d", a, b, key): [] for a, b in diffs for key in ("score", "lower")}
    boot.update({("r", a, b, "ttft"): [] for a, b in ratios})
    for idx in V.cluster_resamples(len(images)):
        c = count[idx].sum(1)
        s = {k: v[idx].sum(1) for k, v in S.items()}
        for a, b in diffs:
            for key in ("score", "lower"):
                boot[("d", a, b, key)].append(100 * (s[(a, key)] - s[(b, key)]) / c)
        for a, b in ratios:
            boot[("r", a, b, "ttft")].append(s[(a, "ttft")] / s[(b, "ttft")])
    out = {}
    for (kind, a, b, key), vals in boot.items():
        vals = np.concatenate(vals)
        lo, hi = np.percentile(vals, [2.5, 97.5])
        point = (100 * (S[(a, key)].sum() - S[(b, key)].sum()) / count.sum()) if kind == "d" else (S[(a, key)].sum() / S[(b, key)].sum())
        out[f"{kind}:{a}:{b}:{key}"] = {"value": float(point), "ci_low": float(lo), "ci_high": float(hi)}
    return out, len(images)


def prefetch(cells):
    hs = [c["h"] for (d, t), c in cells.items() if t > 1 and c.get("h")]
    if not hs:
        return None
    tot = lambda k: float(sum(h.get(k) or 0 for h in hs))      # noqa: E731
    mean = lambda k: float(np.mean([h[k] for h in hs if h.get(k) is not None])) if any(h.get(k) is not None for h in hs) else None      # noqa: E731
    pre, syn = tot("prefetched_bytes"), tot("sync_bytes")
    return {"requests": len(hs), "prefetched_share_of_kv_bytes": pre / (pre + syn) if pre + syn else None,
            **{f"mean_{k}": mean(k) for k in ("probe_wait_ms", "inflight_wait_ms", "sync_wait_ms", "select_ms", "sync_read_ms", "window_ms")}}


# --------------------------------------------------------------- per model
DIFFS = {"next": [("Ours", "HyperInfer"), ("Ours", "FullLoad"), ("Ours", "ReComp"), ("HyperInfer", "FullLoad"), ("HyperInfer", "ReComp"),
                  ("FullLoad", "ReComp")],
         "l15": [("Ours", "HyperInfer"), ("Ours", "FullLoad"), ("Ours", "ReComp"), ("Ours", "IMPRESS"), ("HyperInfer", "IMPRESS"),
                 ("HyperInfer", "FullLoad"), ("FullLoad", "ReComp"), ("IMPRESS", "FullLoad")]}
RATIOS = {"next": [("Ours", "HyperInfer"), ("Ours", "FullLoad"), ("Ours", "ReComp"), ("HyperInfer", "FullLoad")],
          "l15": [("Ours", "HyperInfer"), ("Ours", "FullLoad"), ("HyperInfer", "IMPRESS"), ("Ours", "IMPRESS"), ("Ours", "ReComp"),
                  ("HyperInfer", "FullLoad")]}


def restarted_images(sub, phase):
    log = sub / "resume_log.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines() if x.strip()] if log.exists() else []
    return len({x["image_id"] for x in rows if x.get("phase") == phase and x.get("mode") in ("fresh", "continue")})


def model_report(top, model, config, manifest):
    sub = top / E.MODEL_DIR[model]
    images = manifest["phase_images"]["main"]
    mine = config["models"][model]["phases"]["main"]["methods"]
    cells, committed, resumed = collect(sub / "main", images, mine)
    named = {n: cells.get(method_id(model, n), {}) for n in NAMES if method_id(model, n) in mine}
    source = {n: f"이번 run ({top.name})" for n in named}
    ref_info = None
    if model == "l15":
        ref_cells, ref_committed, _ = collect(E.L15_REF_RUN / "main", images, E.L15_REUSED)
        for n in ("ReComp", "FullLoad", "IMPRESS"):
            named[n] = ref_cells.get(method_id(model, n), {})
            source[n] = f"11/18 run ({E.L15_REF_RUN.name}, {REF_DATE})"
        ref_info = {"run": str(E.L15_REF_RUN.relative_to(ROOT)), "images_committed": ref_committed}
        # HyperInfer tokens against the reused IMPRESS rows (reported)
        hyper, imp = named["HyperInfer"], named["IMPRESS"]
        ref_info["hyperinfer_tokens_equal_impress_1118"] = {"requests": sum(1 for k in hyper if k in imp),
                                                             "equal": sum(1 for k in hyper if k in imp and hyper[k]["tok"] == imp[k]["tok"])}
    order = [n for n in NAMES if n in named]
    present = [n for n in order if any(t > 1 for (d, t) in named[n])]
    common_dialogues = restrict_common(named, present) if present else 0
    table = {n: summary(named[n]) for n in order}
    present = [n for n in present if table[n]]
    diffs = [p for p in DIFFS[model] if p[0] in present and p[1] in present]
    ratios = [p for p in RATIOS[model] if p[0] in present and p[1] in present]
    boot, n_images = bootstrap(model, named, present, diffs, ratios) if present else ({}, 0)
    expected = manifest["expected_requests"][model]["main"]
    done = json.loads((sub / "main_execution_complete.json").read_text()) if (sub / "main_execution_complete.json").exists() else None
    gates = {}
    for name in (f"{model}_gate", f"{model}_dev", f"{model}_admission"):
        p = top / "gates" / f"{name}.json"
        gates[name] = json.loads(p.read_text()) if p.exists() else None
    return {"model": model, "label": E.MODEL_LABEL[model], "main_images": len(images), "main_images_committed": committed,
            "main_images_resumed_inside": resumed, "main_expected_requests": expected, "main_complete": bool(done), "source": source,
            "common_dialogues": common_dialogues, "main_images_restarted": restarted_images(sub, "main"),
            "table": table, "order": order, "bootstrap": boot, "bootstrap_images": n_images, "diffs": diffs, "ratios": ratios,
            "prefetch": prefetch(named.get("HyperInfer", {})), "reference": ref_info, "gates": gates}


# ----------------------------------------------------------------- markdown
def f(x, d=2):
    return "—" if x is None else f"{x:,.{d}f}"


def ci(b, d=2, sign=False):
    if not b:
        return "—"
    s = "+" if sign else ""
    return f"{b['value']:{s},.{d}f} [{b['ci_low']:{s},.{d}f}, {b['ci_high']:{s},.{d}f}]"


GATE_ROWS = [("1. HyperInfer ≡ IMPRESS", "gate1_hyperinfer_equals_impress"), ("2. prefetch 끔 ≡ IMPRESS", "gate2_prefetch_off_equals_impress"),
             ("3. NaN guard", "gate3_unread_rows_not_used"), ("4. HyperInfer 두 번 실행", "gate4_hyperinfer_repeat"),
             ("5. 멈춤 뒤 읽기 시작 0", "gate5_no_read_started_after_stop"), ("6. Ours 두 번 실행", "gate6_ours_repeat"),
             ("7. T1 토큰 일치", "gate7_turn1_tokens_identical")]


def gate_cell(g):
    if g is None:
        return "—"
    if "mismatches" in g:
        n = g.get("requests", g.get("dialogues"))
        return f"{g['status']} ({g['mismatches']}/{n} 불일치)"
    if "violations" in g:
        return f"{g['status']} (위반 {g['violations']})"
    if "guard_failures" in g:
        return f"{g['status']} (guard 실패 {g['guard_failures']}/{g['requests']})"
    return g["status"]


def model_md(r):
    m = r["model"]
    lines = [f"## {r['label']}", ""]
    state = "완료" if r["main_complete"] else f"**부분 집계** (커밋된 이미지 {r['main_images_committed']:,} / {r['main_images']:,})"
    lines += [f"본실험: {state}. 중단 후 다시 시작한 이미지 {r['main_images_restarted']}장(T1부터, store 재작성). 짝지은 대화 {r['common_dialogues']:,}개, "
              f"bootstrap 이미지 {r['bootstrap_images']:,}장.", ""]
    lines += ["### 결과 표 (T2–T3)", "",
              "| 방법 | VQA score (공식) | VQA score (대소문자 무시) | T1 VQA | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | followup 요청 | 출처 |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for n in r["order"]:
        t = r["table"][n]
        if not t:
            lines.append(f"| {n} | — | — | — | — | — | — | — | 0 | {r['source'][n]} |"); continue
        lines.append(f"| {n} | {f(t['vqa'])} | {f(t['vqa_lower'])} | {f(t['t1_vqa'])} | {f(t['ttft_mean'], 1)} | {f(t['ttft_p50'], 1)} | "
                     f"{f(t['ttft_p95'], 1)} | {f(t['ssd_mb'], 1)} | {t['followup_requests']:,} | {r['source'][n]} |")
    lines += ["", "### TTFT 비율 (평균의 비, 같은 요청, 이미지 cluster bootstrap 95% CI)", "", "| 비율 | 값 [95% CI] |", "|---|---|"]
    for a, b in r["ratios"]:
        lines.append(f"| {a} / {b} | {ci(r['bootstrap'].get(f'r:{a}:{b}:ttft'), 3)} |")
    if m == "next":
        dev = (r["gates"].get("next_dev") or {}).get("dev_table")
        if dev:
            x = dev["ttft_ratio_hyperinfer_over_impress"]
            lines += ["", f"HyperInfer / IMPRESS (본실험에 IMPRESS가 없음; **dev, 같은 세션, 참고값**): "
                          f"{x['ratio']:.3f} [{x['ci_low']:.3f}, {x['ci_high']:.3f}]"]
    lines += ["", "### 점수 차이 (pp, T2–T3, 이미지 cluster bootstrap 95% CI)", "", "| 차이 | 공식 | 대소문자 무시 |", "|---|---|---|"]
    for a, b in r["diffs"]:
        lines.append(f"| {a} − {b} | {ci(r['bootstrap'].get(f'd:{a}:{b}:score'), 2, True)} | {ci(r['bootstrap'].get(f'd:{a}:{b}:lower'), 2, True)} |")
    p = r["prefetch"]
    if p:
        lines += ["", "### HyperInfer prefetch (T2–T3 평균)", "",
                  f"- prefetch로 읽은 KV 바이트 비율: {f(100 * p['prefetched_share_of_kv_bytes'] if p['prefetched_share_of_kv_bytes'] is not None else None, 1)} %",
                  f"- 요청당 probe key 대기 {f(p['mean_probe_wait_ms'])} ms, 진행 중 읽기 마무리 대기 {f(p['mean_inflight_wait_ms'])} ms, "
                  f"동기화 대기 {f(p['mean_sync_wait_ms'])} ms, 선택 {f(p['mean_select_ms'])} ms, 빠진 KV 동기 읽기 {f(p['mean_sync_read_ms'])} ms"]
    if m == "l15":
        ref = r["reference"]
        lines += ["", "### 11/18 행 재사용의 근거", "",
                  f"- 재사용 run: `{ref['run']}` (본실험 커밋 이미지 {ref['images_committed']:,}장). ReComp, FullLoad, IMPRESS 행을 같은 대화·턴으로 합쳤다.",
                  f"- 이번 HyperInfer의 생성 토큰 = 11/18 IMPRESS 기록: {ref['hyperinfer_tokens_equal_impress_1118']['equal']:,} / "
                  f"{ref['hyperinfer_tokens_equal_impress_1118']['requests']:,} 요청"]
        cont = (r["gates"].get("l15_dev") or {}).get("continuity_with_20261118")
        if cont:
            lines += ["", "dev: 이번 run의 FullLoad·IMPRESS vs 11/18 본실험의 같은 요청", "",
                      "| 방법 | 토큰 일치 (전체) | 토큰 일치 (followup) | followup TTFT 이번 / 11/18 (ms) | 비율 [95% CI] | followup VQA 이번 / 11/18 |",
                      "|---|---|---|---|---|---|"]
            for meth, label in ((FULL, "FullLoad"), (IMPRESS, "IMPRESS")):
                c = cont["methods"][meth]; fu = c["followup"]; tok = c["tokens_equal_to_earlier_run"]; rr = fu["ratio_of_means"]
                lines.append(f"| {label} | {tok['equal']}/{tok['requests']} | {tok['followup_equal']}/{tok['followup_requests']} | "
                             f"{fu['this_run_mean_ms']:.1f} / {fu['earlier_run_mean_ms']:.1f} | {rr['ratio']:.3f} [{rr['ci_low']:.3f}, {rr['ci_high']:.3f}] | "
                             f"{c['vqa_score_followup']['this_run']:.2f} / {c['vqa_score_followup']['earlier_run']:.2f} |")
            h = cont["methods"]["hyperinfer_tokens_vs_earlier_impress"]
            lines += ["", f"dev HyperInfer 토큰 = 11/18 IMPRESS 토큰: {h['equal']}/{h['requests']}"]
    return lines


def gates_md(top, config):
    lines = ["## Gate 결과", ""]
    for name in ("tests", "tokens"):
        p = top / "gates" / f"{name}.json"
        g = json.loads(p.read_text()) if p.exists() else None
        if g is None:
            lines.append(f"- {name}: 기록 없음"); continue
        if name == "tests":
            s = "; ".join(f"transformers {x['transformers']}: {x['ran']}개 실행, 새 실패 {len(x['new_failures'])}" for x in g["suites"])
            lines.append(f"- tests: **{g['status']}** ({s})")
        else:
            t1, px, l15 = g["next_turn1"], g["next_followup_proxy"], g["l15_reused_rows"]
            lines.append(f"- tokens: **{g['status']}** — LLaVA-NeXT T1 {t1['match']:,}/{t1['prompts']:,} 일치(판정); 대리 이력 T2/T3 {px['match']:,}/{px['prompts']:,} 일치(보고); "
                         f"LLaVA-1.5 11/18 행 프롬프트 {l15['match']:,}/{l15['prompts']:,} 일치(보고)")
    lines += ["", "| gate | " + " | ".join(f"{E.MODEL_LABEL[m]} {ph}" for m in E.MODELS for ph in ("gate", "dev")) + " |",
              "|---|" + "---|" * (2 * len(E.MODELS))]
    docs = {}
    for m in E.MODELS:
        for ph in ("gate", "dev"):
            p = top / "gates" / f"{m}_{ph}.json"
            docs[(m, ph)] = json.loads(p.read_text()) if p.exists() else None
    for label, key in GATE_ROWS:
        cells = [gate_cell(((docs[(m, ph)] or {}).get("gates") or {}).get(key)) for m in E.MODELS for ph in ("gate", "dev")]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    adm = []
    for m in E.MODELS:
        p = top / "gates" / f"{m}_admission.json"
        adm.append(f"{E.MODEL_LABEL[m]} {json.loads(p.read_text())['status'] if p.exists() else '기록 없음'}")
    lines += ["", "admission: " + ", ".join(adm)]
    for m in E.MODELS:
        dev = (docs[(m, "dev")] or {}).get("dev_table")
        if not dev:
            continue
        lines += ["", f"dev 표 ({E.MODEL_LABEL[m]}, {len(json.loads((top / 'manifest.json').read_text())['phase_images']['dev'])}장, 참고): " + "; ".join(
            f"{v['display']} VQA {v['vqa_score']:.2f} / 대소문자 무시 {v['vqa_score_case_insensitive']:.2f} / TTFT {v['ttft_mean_ms']:.1f} ms"
            for v in dev["methods"].values())]
    return lines


def execution_md(top, config, manifest):
    res = ROOT / "results" / top.name
    lines = ["## 실행 사실", ""]
    pre = json.loads((res / "prerun.json").read_text()) if (res / "prerun.json").exists() else {}
    if pre:
        w = pre["expected_ssd_write"]
        lines.append(f"- 예상 요청 수 {pre['expected_requests_total']:,}; 예상 store 쓰기 {w['total_tb']:.2f} TB "
                     f"({', '.join(f'{E.MODEL_LABEL[m]} {v:.2f} TB' for m, v in w['per_model_tb'].items())}); 예상 소요 {pre['expected_duration']['total_hours']:.1f} h")
    samples = top / "ssd_samples.jsonl"
    if samples.exists():
        rows = [json.loads(s) for s in samples.read_text().splitlines() if s.strip()]
        if rows:
            last = rows[-1]
            temps = [x["ssd_temperature_c"] for x in rows if x.get("ssd_temperature_c") is not None]
            lines.append(f"- 장치 쓰기 카운터(커널, 모든 프로세스, 드라이버 첫 시작부터): {(last.get('run_written_bytes') or 0) / 1e12:.3f} TB "
                         f"(표본 {len(rows):,}개, 마지막 {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(last['at_unix']))}); "
                         f"SSD 온도 최고 {max(temps) if temps else '—'} °C")
    for label in ("before", "after"):
        p = res / f"smart_{label}.json"
        if p.exists():
            s = json.loads(p.read_text())
            lines.append(f"- SMART {label}: {s.get('status')} {json.dumps({k: v for k, v in s.items() if k not in ('status',)}, ensure_ascii=False)[:300]}")
    inv = top / "driver_invocations.jsonl"
    if inv.exists():
        lines.append(f"- 드라이버 실행 횟수: {sum(1 for s in inv.read_text().splitlines() if s.strip())}")
    for m in E.MODELS:
        sub = top / E.MODEL_DIR[m]
        log = sub / "resume_log.jsonl"
        n = sum(1 for s in log.read_text().splitlines() if s.strip()) if log.exists() else 0
        starts = sorted(p.name for p in sub.glob("main_start_*.json"))
        lines.append(f"- {E.MODEL_LABEL[m]}: main 프로세스 시작 {len(starts)}회, 재개 기록 {n}건")
    post = top / "gates" / "posthoc.json"
    if post.exists():
        p = json.loads(post.read_text())
        lines.append(f"- 기존 파일 보호(posthoc): 기존 파일 변경 없음 = {p['existing_files_unchanged']}; 동결 소스 변경 {p['frozen_source_changed']}")
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    args = ap.parse_args()
    top = args.run.resolve()
    config = json.loads((top / "config.json").read_text())
    manifest = json.loads((top / "manifest.json").read_text())
    t0 = time.time()
    reports = {m: model_report(top, m, config, manifest) for m in E.MODELS}
    lines = [f"# MT-VQA(25k) 본실험 v2 보고서 — `{top.name}`", "",
             f"작성 {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}. 계약: `docs/mtvqa_main_v2_contract.md` (SHA256 `{config['contract_sha256'][:12]}…`). "
             "측정 보고이며 GO/NO-GO 판정은 없다. 주 점수 = 공식 VQA scorer, 보조 = 대소문자 무시(예측 소문자화). TTFT와 점수는 T2–T3 기준.", ""]
    if "_dev_" in top.name:
        lines += ["> **리허설 run (`_dev_`)이다. 측정이 아니며 숫자를 인용하지 않는다.**", ""]
    for m in E.MODELS:
        lines += model_md(reports[m]) + [""]
    lines += gates_md(top, config) + [""]
    lines += execution_md(top, config, manifest) + [""]
    lines += ["## 지시와 다르게 했거나 지시에 없던 것", "", "계약 §11을 그대로 따른다(스크립트 번호 249–251, tokens gate, 11/18 프롬프트 토큰 대조, dev 비교 기준 = 11/18 본실험 행, "
              "gate 6의 범위, 기준 실패 목록, 본실험 실패 처리, 증거 파일 보존, HyperInfer가 IMPRESS store를 씀, arm rotation 규칙).", ""]
    res = ROOT / "results" / top.name
    res.mkdir(parents=True, exist_ok=True)
    (res / "report.md").write_text("\n".join(lines) + "\n")
    (res / "report.json").write_text(json.dumps({"run": top.name, "models": reports, "seconds": time.time() - t0}, indent=1, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"report": str(res / "report.md"), "seconds": round(time.time() - t0, 1),
                      "committed": {m: reports[m]["main_images_committed"] for m in E.MODELS}}))


if __name__ == "__main__":
    main()
