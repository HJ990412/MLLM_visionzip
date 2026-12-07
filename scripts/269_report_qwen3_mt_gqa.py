#!/usr/bin/env python3
"""Reports of the Qwen3-VL-8B x MT-GQA run (docs/qwen3_mtgqa_contract.md).

  --pilot   gate results, the DEV-40 table (with IMPRESS), the per-layer HyperInfer figures next to
            LLaVA-NeXT's and LLaVA-1.5's DEV-40 figures, and the estimate of the main run
            -> results/<run>/pilot_report.md, pilot.json
  --final   the main run -> results/<run>/report.md, arms.csv, paired.csv, report.json

Method names in the reports: ReComp, FullLoad, IMPRESS, HyperInfer, Ours.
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


def load_script(name, filename):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


E = load_script("_qwen3_eval", "267_eval_qwen3_mt_gqa.py")
RECOMP, FULL, HYPER, OURS, IMPRESS = E.RECOMP, E.FULL, E.HYPER, E.OURS, E.IMPRESS
LABEL = E.LABEL
LLAVA_RUN = ROOT / "runs/mt_gqa_hyperinfer_v2_20261125T034057Z"
LLAVA = {"LLaVA-NeXT-7B": "llava_next", "LLaVA-1.5-7B": "llava15"}
BOOT, SEED = 10000, 1234
PAIRS = [(OURS, HYPER), (OURS, FULL), (OURS, RECOMP), (HYPER, FULL)]


def load_phase(run, phase):
    rows, commits = [], {}
    for cp in sorted((run / phase / "images").glob("*/COMMITTED.json")):
        commits[cp.parent.name] = json.loads(cp.read_text())
        rows += E.read_jsonl(cp.parent / "raw.jsonl.gz")
    return rows, commits


def pct(xs, q):
    return float(np.percentile(np.asarray(xs, dtype=np.float64), q))


def arm_stats(rows, method):
    mine = [r for r in rows if r["method"] == method]
    fu = [r for r in mine if r["turn"] > 1]
    t1 = [r for r in mine if r["turn"] == 1 and not r["capture"]]
    ttft = [r["ttft_ms"] for r in fu]
    out = {"method": LABEL.get(method, method), "images": len({r["image_id"] for r in mine}), "dialogues": len({r["dialog_id"] for r in mine}),
           "followup_requests": len(fu), "em_followup": 100 * float(np.mean([r["em"] for r in fu])),
           "em_T1": 100 * float(np.mean([r["em"] for r in mine if r["turn"] == 1])),
           "em_T2": 100 * float(np.mean([r["em"] for r in mine if r["turn"] == 2])),
           "em_T3": 100 * float(np.mean([r["em"] for r in mine if r["turn"] == 3])),
           "ttft_mean_ms": float(np.mean(ttft)), "ttft_p50_ms": pct(ttft, 50), "ttft_p95_ms": pct(ttft, 95),
           "ssd_mb_per_followup": float(np.mean([r.get("ssd_read_bytes", 0) for r in fu])) / 1e6,
           "read_calls_per_followup": float(np.mean([r.get("read_calls", 0) for r in fu])),
           "t1_ttft_mean_ms": float(np.mean([r["ttft_ms"] for r in t1])) if t1 else None, "t1_requests_without_capture": len(t1),
           "e2e_mean_ms": float(np.mean([r["request_e2e_ms"] for r in fu]))}
    return out


def paired(rows, a, b, images):
    """Image-level paired bootstrap of follow-up EM and TTFT: a - b and a / b."""
    key = {}
    for r in rows:
        if r["turn"] > 1 and r["method"] in (a, b):
            key[(r["method"], r["dialog_id"], r["turn"])] = r
    idx = {img: i for i, img in enumerate(images)}
    n = len(images)
    cnt, em_a, em_b, tt_a, tt_b = (np.zeros(n) for _ in range(5))
    for (m, d, t), r in key.items():
        if m != a:
            continue
        o = key[(b, d, t)]
        i = idx[r["image_id"]]
        cnt[i] += 1
        em_a[i] += r["em"]
        em_b[i] += o["em"]
        tt_a[i] += r["ttft_ms"]
        tt_b[i] += o["ttft_ms"]
    rng = np.random.default_rng(SEED)
    pick = rng.integers(0, n, size=(BOOT, n))
    c = cnt[pick].sum(1)
    ea, eb, ta, tb = em_a[pick].sum(1) / c, em_b[pick].sum(1) / c, tt_a[pick].sum(1) / c, tt_b[pick].sum(1) / c

    def ci(x):
        return float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))
    total = cnt.sum()
    out = {"a": LABEL[a], "b": LABEL[b], "images": n, "followup_requests": int(total),
           "em_diff_pp": 100 * float((em_a.sum() - em_b.sum()) / total), "ttft_diff_ms": float((tt_a.sum() - tt_b.sum()) / total),
           "ttft_ratio": float(tt_a.sum() / tt_b.sum())}
    out["em_diff_ci_low"], out["em_diff_ci_high"] = (100 * v for v in ci(ea - eb))
    out["ttft_diff_ci_low"], out["ttft_diff_ci_high"] = ci(ta - tb)
    out["ttft_ratio_ci_low"], out["ttft_ratio_ci_high"] = ci(ta / tb)
    return out


# ------------------------------------------------------------ per-layer figures
def layers_qwen(rows, method=HYPER):
    fu = [r for r in rows if r["method"] == method and r["turn"] > 1]
    L = len(fu[0]["layer_sim"])
    sim = np.array([r["layer_sim"] for r in fu], dtype=np.float64)
    fb = np.array([r["layer_fallback"] for r in fu], dtype=np.float64)
    ratio = np.array([[c / r["chunks_per_layer"] for c in r["layer_k_chunks"]] for r in fu])
    hl = [r["hyperinfer_layers"] for r in fu]
    hit = np.array([h["hit_tokens"] for h in hl], dtype=np.float64)
    used = np.array([h["used_tokens"] for h in hl], dtype=np.float64)
    win = np.array([[np.nan if x is None else x for x in h["window_ms"]] for h in hl], dtype=np.float64)
    return summarize_layers(L, sim, fb, ratio, hit, used, win, len(fu),
                            chunks=float(np.mean([r["chunks_per_layer"] for r in fu])), n_image=float(np.mean([r["N_image"] for r in fu])))


def layers_llava(sub):
    fu = []
    for cp in sorted((LLAVA_RUN / sub / "dev" / "images").glob("*/COMMITTED.json")):
        c = json.loads(cp.read_text())
        for r in E.read_jsonl(cp.parent / c["attempt_id"] / "raw.jsonl.gz"):
            if r["method_id"] == "hyperinfer_async" and r["turn_id"] > 1:
                fu.append(r)
    res = [r["result"] for r in fu]
    L = len(res[0]["layer_log"])
    sim = np.array([[x["sim"] for x in r["layer_log"]] for r in res], dtype=np.float64)
    fb = np.array([[x["mode"] == "fallback" for x in r["layer_log"]] for r in res], dtype=np.float64)
    ratio = np.array([[x["k_chunks"] / r["hyperinfer"]["chunks_per_layer"] for x in r["layer_log"]] for r in res])
    vratio = np.array([[x["v_chunks"] / r["hyperinfer"]["chunks_per_layer"] for x in r["layer_log"]] for r in res])
    assert np.array_equal(ratio, vratio)
    hl = [r["hyperinfer"]["layers"] for r in res]
    hit = np.array([h["hit_tokens"] for h in hl], dtype=np.float64)
    used = np.array([h["used_tokens"] for h in hl], dtype=np.float64)
    win = np.array([[np.nan if x is None else x for x in h["window_ms"]] for h in hl], dtype=np.float64)
    out = summarize_layers(L, sim, fb, ratio, hit, used, win, len(fu),
                           chunks=float(np.mean([r["hyperinfer"]["chunks_per_layer"] for r in res])),
                           n_image=float(np.mean([r["N_content"] for r in fu])))
    out["ttft_mean_ms"] = float(np.mean([r["ttft_ms"] for r in fu]))
    out["images"] = len({r["image_id"] for r in fu})
    return out


def summarize_layers(L, sim, fb, ratio, hit, used, win, n, chunks, n_image):
    per = []
    for li in range(L):
        per.append({"layer": li, "mean_jaccard": float(sim[:, li].mean()), "fallback_rate": float(fb[:, li].mean()),
                    "kv_chunk_read_ratio": float(ratio[:, li].mean()),
                    "prefetch_fill": float(hit[:, li].sum() / used[:, li].sum()) if li > 0 else None,
                    "window_ms": float(np.nanmean(win[:, li])) if li > 0 else None})
    return {"requests": n, "layers": L, "chunks_per_layer_mean": chunks, "image_tokens_mean": n_image, "per_layer": per,
            "mean_jaccard": float(sim.mean()), "fallback_rate": float(fb.mean()), "kv_chunk_read_ratio": float(ratio.mean()),
            "prefetch_fill": float(hit[:, 1:].sum() / used[:, 1:].sum()), "window_ms": float(np.nanmean(win[:, 1:])),
            "window_ms_request_total": float(np.nansum(win[:, 1:], axis=1).mean())}


def hyper_summary(rows, method=HYPER):
    fu = [r for r in rows if r["method"] == method and r["turn"] > 1]
    h = [r["hyperinfer"] for r in fu]
    lay = layers_qwen(rows, method)
    return {"requests": len(fu), "fallback_rate": lay["fallback_rate"], "mean_jaccard": lay["mean_jaccard"],
            "prefetch_fill": lay["prefetch_fill"], "kv_chunk_read_ratio": lay["kv_chunk_read_ratio"], "window_ms": lay["window_ms"],
            "prefetched_mb": float(np.mean([x["prefetched_bytes"] for x in h])) / 1e6,
            "wasted_mb": float(np.mean([x["wasted_bytes"] for x in h])) / 1e6, "sync_mb": float(np.mean([x["sync_bytes"] for x in h])) / 1e6,
            "select_ms": float(np.mean([x["select_ms"] for x in h])), "sync_read_ms": float(np.mean([x["sync_read_ms"] for x in h])),
            "gpu_load_ms": float(np.mean([x["gpu_load_ms"] for x in h])), "sync_wait_ms": float(np.mean([x["sync_wait_ms"] for x in h])),
            "probe_wait_ms": float(np.mean([x["probe_wait_ms"] for x in h])), "probe_sync_ms": float(np.mean([x["probe_sync_ms"] for x in h])),
            "hook_ms": float(np.mean([r["hook_ms"] for r in fu])), "late_starts": int(sum(x["late_starts"] for x in h)),
            "jobs": int(sum(x["jobs"] for x in h)), "jobs_exhausted": int(sum(x["jobs_exhausted"] for x in h)),
            "k_read_ms_mean": float(np.mean([r["hyperinfer_read_ms"]["k_mean"] for r in fu if r["hyperinfer_read_ms"]["k_mean"] is not None])),
            "probe_read_ms_mean": float(np.mean([r["hyperinfer_read_ms"]["probe_mean"] for r in fu])),
            "per_layer": lay["per_layer"], "layers": lay}


def f(x, d=2):
    return "—" if x is None else f"{x:.{d}f}"


def arms_table(stats):
    out = ["| 방법 | followup EM | T1 EM | T2 EM | T3 EM | TTFT 평균 (ms) | p50 | p95 | SSD MB/followup | 읽기 호출/followup | T1 TTFT 평균 (ms) |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for s in stats:
        out.append(f"| {s['method']} | {f(s['em_followup'])} | {f(s['em_T1'])} | {f(s['em_T2'])} | {f(s['em_T3'])} | {f(s['ttft_mean_ms'], 1)} | "
                   f"{f(s['ttft_p50_ms'], 1)} | {f(s['ttft_p95_ms'], 1)} | {f(s['ssd_mb_per_followup'])} | {f(s['read_calls_per_followup'], 1)} | "
                   f"{f(s['t1_ttft_mean_ms'], 1)} |")
    return out


def paired_table(ps):
    out = ["| 비교 (A − B) | followup EM 차이 (pp) [95% CI] | TTFT 차이 (ms) [95% CI] | TTFT 비율 A/B [95% CI] |", "|---|---|---|---|"]
    for p in ps:
        out.append(f"| {p['a']} − {p['b']} | {p['em_diff_pp']:+.2f} [{p['em_diff_ci_low']:+.2f}, {p['em_diff_ci_high']:+.2f}] | "
                   f"{p['ttft_diff_ms']:+.1f} [{p['ttft_diff_ci_low']:+.1f}, {p['ttft_diff_ci_high']:+.1f}] | "
                   f"{p['ttft_ratio']:.3f} [{p['ttft_ratio_ci_low']:.3f}, {p['ttft_ratio_ci_high']:.3f}] |")
    return out


def gates_block(run):
    lines, docs = [], {}
    for name in ("tests", "logic", "gate", "dev", "admission"):
        p = run / "gates" / f"{name}.json"
        docs[name] = json.loads(p.read_text()) if p.exists() else None
    t = docs["tests"]
    if t:
        for s in t["suites"]:
            lines.append(f"- 기존 테스트 (transformers {s['transformers']}): {s['ran']}개 실행, 실패 {len(s['failed'])}개 — 모두 이 작업 전부터 있던 실패"
                         f"({len(s['failures_that_existed_before_this_work'])}개 목록), 새 실패 {len(s['new_failures'])}개 → **{s['status']}**")
    g = docs["logic"]
    if g:
        lines.append(f"- 선택 로직 대조 (`tests/test_qwen3_port.py`, 공개 코드 checkout `{g['public_checkout_head'][:7]}`): {g['ran']}개 실행, skip {g['skipped']}개"
                     f" + 공유 함수 대조 테스트 {g['shared_function_tests']['ran']}개 → **{g['status']}**")
    names = {"consistency_store_readback_equals_forward_kv": "SSD에서 조립한 KV = 같은 프롬프트 forward의 KV (비트 일치, store 3종)",
             "ours_k_is_ceil_quarter_in_every_layer": "Ours: 모든 layer k = ceil(0.25·N)",
             "ours_rows_equal_fullload_store_rows": "Ours: store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 일치)",
             "ours_selection_independent_of_question": "Ours: 선택이 질문과 무관 (다른 대화의 T1 forward에서 다시 계산)",
             "ours_sync_equals_async": "Ours: 동기 = 비동기 (토큰, 읽기 바이트·호출)", "ours_repeat": "Ours: 두 번 실행 동일",
             "hyperinfer_keep100_equals_fullload_loader_same_store": "HyperInfer: 유지 100% = 같은 store의 FullLoad loader",
             "hyperinfer_prefetch_off_equals_impress": "HyperInfer: prefetch 끔 ≡ IMPRESS (토큰, 선택, 바이트, 읽기 호출)",
             "hyperinfer_output_equals_impress": "HyperInfer: 출력·선택 = 같은 세션의 IMPRESS",
             "hyperinfer_unread_rows_not_used": "HyperInfer: 읽지 않은 KV를 쓰지 않음 (NaN 주입)",
             "hyperinfer_no_read_starts_after_the_stop": "HyperInfer: 계산이 끝난 뒤 새 읽기를 시작하지 않음",
             "hyperinfer_repeat": "HyperInfer: 두 번 실행 동일", "turn1_tokens_identical_four_methods": "T1 생성 토큰이 네 방법에서 같음",
             "turn1_tokens_identical_all_arms": "T1 생성 토큰이 gate용 arm까지 모두 같음"}
    lines += ["", "| gate | 4장 (49대화) | DEV 40장 (378대화) |", "|---|---|---|"]

    def cell(g):
        if g is None:
            return "—"
        extra = ""
        if "requests" in g and "mismatch_count" in g:
            extra = f" (요청 {g['requests']}, 불일치 {g['mismatch_count']})"
        elif "stores" in g:
            extra = f" (store {g['stores']}, 불일치 {g['mismatch_count']})"
        elif "images_checked" in g:
            extra = f" (이미지 {g['images_checked']}, 질문이 다른 경우 {g['with_a_different_question']}, 중요도 비트까지 같음 {g['same_importance_bits']})"
        elif "jobs" in g:
            extra = f" (작업 {g['jobs']}, 멈춘 뒤 시작한 읽기 {g['reads_started_after_stop']})"
        elif "dialogues" in g:
            extra = f" (대화 {g['dialogues']}, 불일치 {g['mismatch_count']})"
        elif "images" in g:
            extra = f" (이미지 {g['images']}, 불일치 {len(g['mismatches'])})"
        if "unread_rows_used" in g:
            extra = f" (요청 {g['requests_checked']}, 읽지 않고 쓴 행 {g['unread_rows_used']}, NaN이 남아 있던 요청 {g['requests_where_unread_rows_held_nan']})"
        return f"**{g['status']}**{extra}"
    for key, label in names.items():
        a = docs["gate"]["gates"].get(key) if docs["gate"] else None
        b = docs["dev"]["gates"].get(key) if docs["dev"] else None
        lines.append(f"| {label} | {cell(a)} | {cell(b)} |")
    for name, label in (("gate", "4장"), ("dev", "DEV 40장")):
        d = docs[name]
        if d:
            c = d["gates"]["consistency_fullload_vs_recomp_tokens"]
            lines.append(f"- FullLoad의 생성 토큰 = ReComp ({label}, followup {c['followup_requests']}요청): {c['identical']}건 일치 "
                         f"({100 * c['rate']:.2f}%). 이력이 같은 {c['followup_requests_with_identical_history']}요청 안에서는 "
                         f"{100 * c['rate_given_identical_history']:.2f}%. (보고 항목)")
    if docs["admission"]:
        lines.append(f"- 본실험 진입 판정: **{docs['admission']['status']}** ({docs['admission']['steps']})")
    return lines, docs


def layer_block(q, others):
    head = "| layer | " + " | ".join(f"{n}: Jaccard | fallback | K·V chunk 읽기 | prefetch 채움 | 계산 시간 (ms)" for n in ["Qwen3-VL-8B"] + list(others)) + " |"
    cols = 1 + 5 * (1 + len(others))
    lines = [head, "|" + "---|" * cols]
    models = [q] + list(others.values())
    L = max(m["layers"] for m in models)

    def cells(p):
        if p is None:
            return ["", "", "", "", ""]
        return [f(p["mean_jaccard"], 3), f"{100 * p['fallback_rate']:.0f}%", f"{100 * p['kv_chunk_read_ratio']:.1f}%",
                "—" if p["prefetch_fill"] is None else f"{100 * p['prefetch_fill']:.1f}%", f(p["window_ms"], 2)]
    for li in range(L):
        row = [str(li)]
        for m in models:
            row += cells(m["per_layer"][li] if li < m["layers"] else None)
        lines.append("| " + " | ".join(row) + " |")
    row = ["**전체**"]
    for m in models:
        row += [f"**{m['mean_jaccard']:.3f}**", f"**{100 * m['fallback_rate']:.1f}%**", f"**{100 * m['kv_chunk_read_ratio']:.1f}%**",
                f"**{100 * m['prefetch_fill']:.1f}%**", f"**{m['window_ms']:.2f}**"]
    lines.append("| " + " | ".join(row) + " |")
    return lines


def device_writes(run):
    p = run / "ssd_samples.jsonl"
    samples = E.read_jsonl(p) if p.exists() else []
    return {s["label"]: s for s in samples}, samples


# ------------------------------------------------------------------- pilot
def pilot(run, res, phase="dev"):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    rows, commits = load_phase(run, phase)
    images = manifest["phase_images"][phase]
    methods = [RECOMP, FULL, IMPRESS, HYPER, OURS]
    stats = [arm_stats(rows, m) for m in methods]
    pairs = [paired(rows, a, b, images) for a, b in [(HYPER, IMPRESS)] + PAIRS]
    q = layers_qwen(rows)
    qi = hyper_summary(rows)
    others = {name: layers_llava(sub) for name, sub in LLAVA.items()}
    gate_lines, gate_docs = gates_block(run)

    # ---- estimate of the main run
    n_dev = len(rows)
    e2e = {}
    for r in rows:
        e2e.setdefault((r["method"], r["turn"] > 1), []).append(r["request_e2e_ms"])
    wall = sum(c["image_seconds"] for c in commits.values())
    overhead = (wall - sum(r["request_e2e_ms"] for r in rows) / 1e3) / n_dev
    n_main_dialogs = len(manifest["phase_dialogue_ids"]["main"])
    per_dialog = sum(np.mean(e2e[(m, False)]) + 2 * np.mean(e2e[(m, True)]) for m in E.MAIN_METHODS) / 1e3
    main_requests = manifest["expected_requests"]["main"]
    seconds = n_main_dialogs * per_dialog + overhead * main_requests + 120
    store_bytes = float(np.mean([sum(s["bytes"] for s in c["stores"].values()) for c in commits.values()]))
    labels, samples = device_writes(run)
    dev_written = None
    if f"{phase}_start" in labels and f"{phase}_end" in labels:
        dev_written = labels[f"{phase}_end"]["run_written_bytes"] - labels[f"{phase}_start"]["run_written_bytes"]
    other_per_request = max(0.0, (dev_written - store_bytes * len(commits)) / n_dev) if dev_written is not None else 16384.0
    n_main_images = len(manifest["phase_images"]["main"])
    writes = store_bytes * n_main_images + other_per_request * main_requests
    estimate = {"main_requests": main_requests, "seconds_per_request": seconds / main_requests, "hours": seconds / 3600,
                "request_e2e_seconds_per_dialogue_4_arms": per_dialog, "overhead_seconds_per_request": overhead,
                "store_bytes_per_image": store_bytes, "other_written_bytes_per_request": other_per_request,
                "dev_device_written_bytes": dev_written, "device_write_gb": writes / 1e9,
                "store_write_gb": store_bytes * n_main_images / 1e9, "basis": "DEV 40 images of this run"}
    ours_read = [r["packed_read_ms"] for r in rows if r["method"] == OURS and r["turn"] > 1]
    ours_bytes = [r["ssd_read_bytes"] for r in rows if r["method"] == OURS and r["turn"] > 1]
    device = {"ours_packed_read_ms": {"mean": float(np.mean(ours_read)), "p50": pct(ours_read, 50), "p95": pct(ours_read, 95),
                                      "p99": pct(ours_read, 99), "max": float(np.max(ours_read))},
              "ours_read_mb_mean": float(np.mean(ours_bytes)) / 1e6,
              "share_over_20ms": float(np.mean(np.asarray(ours_read) > 20.0))}
    doc = {"run": run.name, "arms": stats, "paired": pairs, "qwen3_layers": q, "hyperinfer": {k: v for k, v in qi.items() if k not in ("layers",)},
           "llava_layers": others, "estimate": estimate, "device": device, "config_sha256": E.sha(run / "config.json"),
           "gates": {k: (v["status"] if v else None) for k, v in gate_docs.items()}}
    E.atomic_json(res / "pilot.json", doc, replace=True)

    n_tokens = [c["N_image"] for c in commits.values()]
    L = ["# Qwen3-VL-8B × MT-GQA: gate와 DEV 40장 파일럿 (" + run.name + ")", "",
         f"계약 `docs/qwen3_mtgqa_contract.md` (SHA-256 `{config['contract_sha256']}`), 모델 `{config['model']['model_id']}` "
         f"revision `{config['model']['checkpoint_revision']}`, NF4 / eager attention, transformers 4.57.6.", "",
         "## 1. gate 결과", ""] + gate_lines + ["",
         "## 2. DEV 40장 표 (378대화 × 3턴, IMPRESS는 이 파일럿에서만 실행)", "",
         f"이미지당 visual token 수 N: 최소 {min(n_tokens)} / 중앙 {int(np.median(n_tokens))} / 평균 {np.mean(n_tokens):.1f} / 최대 {max(n_tokens)}.", ""]
    L += arms_table(stats) + ["", "짝지은 비교 (이미지 단위 paired bootstrap 10,000회, seed 1234):", ""] + paired_table(pairs) + ["",
         "## 3. HyperInfer의 layer별 값: Qwen3-VL-8B와 LLaVA 두 모델 (모두 DEV 40장, followup 요청 평균)", "",
         f"- Qwen3-VL-8B: 이 실행의 HyperInfer arm, followup {q['requests']}요청, layer 36개, 이미지 토큰 평균 {q['image_tokens_mean']:.0f}개, "
         f"layer당 chunk {q['chunks_per_layer_mean']:.1f}개(64토큰).",
         "- LLaVA-NeXT-7B, LLaVA-1.5-7B: `runs/mt_gqa_hyperinfer_v2_20261125T034057Z`의 DEV 40장 HyperInfer arm(같은 40장, 같은 대화) — "
         + ", ".join(f"{n}: followup {o['requests']}요청, 이미지 토큰 평균 {o['image_tokens_mean']:.0f}개, layer당 chunk {o['chunks_per_layer_mean']:.1f}개"
                     for n, o in others.items()) + ".",
         "- **Jaccard** = probe head 세 개의 상위 25% 집합 사이 평균 pairwise Jaccard(선택 규칙의 기준값, ≥ 0.3이면 투표 선택). "
         "**fallback** = 그 layer가 전체를 mask 없이 쓴 요청의 비율. **K·V chunk 읽기** = 그 layer에서 읽은 chunk 수 / 전체 chunk 수"
         "(K와 V는 같은 chunk를 읽으므로 한 값). **prefetch 채움** = 사용 집합(선택 토큰 + 항상 읽는 토큰) 중 K·V가 모두 prefetch로 "
         "들어온 토큰의 비율(layer 0에는 prefetch가 없음). **계산 시간** = prefetch 제출부터 다음 layer에서 GPU 동기화가 끝날 때까지.", ""]
    L += layer_block(q, others) + ["",
         f"- Qwen3-VL-8B HyperInfer 요청 평균: 선택 계산 {qi['select_ms']:.1f} ms, 빠진 KV 동기 읽기 {qi['sync_read_ms']:.1f} ms, GPU 적재 "
         f"{qi['gpu_load_ms']:.1f} ms, GPU 동기화 대기 {qi['sync_wait_ms']:.1f} ms, hook 합계 {qi['hook_ms']:.1f} ms. prefetch로 읽은 양 "
         f"{qi['prefetched_mb']:.2f} MB, 읽고 쓰지 않은 양 {qi['wasted_mb']:.3f} MB, 동기로 읽은 양 {qi['sync_mb']:.2f} MB/followup. "
         f"worker의 probe key 읽기 평균 {qi['probe_read_ms_mean']:.3f} ms, K chunk 읽기 하나 평균 {qi['k_read_ms_mean']:.3f} ms. "
         f"예측 chunk를 모두 읽고 끝난 작업 {qi['jobs_exhausted']}/{qi['jobs']}.", "",
         "## 4. 장치 읽기 지연 확인", "",
         f"- Ours의 packed 파일 읽기(한 번의 preadv, 평균 {device['ours_read_mb_mean']:.1f} MB): 평균 {device['ours_packed_read_ms']['mean']:.2f} ms, "
         f"p50 {device['ours_packed_read_ms']['p50']:.2f}, p95 {device['ours_packed_read_ms']['p95']:.2f}, p99 {device['ours_packed_read_ms']['p99']:.2f}, "
         f"최대 {device['ours_packed_read_ms']['max']:.2f} ms. 20 ms를 넘은 요청의 비율 {100 * device['share_over_20ms']:.2f}%.",
         "- 이 SSD(SK hynix P41, APST 사용)는 약 80 ms 이상 쉬고 난 뒤의 첫 읽기에 40–65 ms의 복귀 지연이 붙는다(별도 측정, 계약 5절). "
         "요청 직전에 기록 한 줄을 fsync하므로(LLaVA 실행과 같은 절차) 측정 요청의 첫 읽기는 그 지연을 받지 않는다. 위 분포가 그 확인이다.", "",
         "## 5. 본실험 예상", "",
         f"- 요청 수 {main_requests:,} (398장 / {n_main_dialogs:,}대화 × 3턴 × 4 arm).",
         f"- 예상 소요 시간: **약 {estimate['hours']:.1f}시간** (요청당 {estimate['seconds_per_request']:.3f} s = 요청 자체 "
         f"{per_dialog / 12:.3f} s + 요청 사이 작업 {overhead:.3f} s; DEV 40장 실측 기준).",
         f"- 예상 장치 쓰기량: **약 {estimate['device_write_gb']:.1f} GB** (store 3종 이미지당 {store_bytes / 1e6:.1f} MB × 398장 = "
         f"{estimate['store_write_gb']:.1f} GB + 기록·상태 파일 등 요청당 {other_per_request / 1e3:.1f} kB; 커널의 장치 전체 쓰기 카운터 기준이라 "
         "다른 프로세스의 쓰기도 포함).", ""]
    (res / "pilot_report.md").write_text("\n".join(L) + "\n")
    E.STATUS.update(run, expected_total_hours=round(estimate["hours"], 2), expected_ssd_write_gb=round(estimate["device_write_gb"], 1),
                    pilot_report=str((res / "pilot_report.md").relative_to(ROOT)))
    print(json.dumps({"pilot_report": str(res / "pilot_report.md"), "estimate": estimate}, indent=1))


# ------------------------------------------------------------------- final
def final(run, res):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    rows, commits = load_phase(run, "main")
    images = manifest["phase_images"]["main"]
    complete = (run / "main_complete.json").exists()
    images = [i for i in images if i in commits]
    stats = [arm_stats(rows, m) for m in E.MAIN_METHODS]
    pairs = [paired(rows, a, b, images) for a, b in PAIRS]
    hs = hyper_summary(rows)
    key = {(r["method"], r["dialog_id"], r["turn"]): r for r in rows}
    dialogs = sorted({r["dialog_id"] for r in rows})
    t1_same = sum(len({tuple(key[(m, d, 1)]["generated_token_ids"]) for m in E.MAIN_METHODS}) == 1 for d in dialogs)
    fu = [(d, t) for d in dialogs for t in (2, 3)]
    match = {}
    for m in (FULL, HYPER, OURS):
        same = sum(key[(m, d, t)]["generated_token_ids"] == key[(RECOMP, d, t)]["generated_token_ids"] for d, t in fu)
        match[LABEL[m]] = same / len(fu)
    stores = {"readback_bit_equal": sum(all(s["readback_bit_equal_to_forward"] for s in c["stores"].values()) for c in commits.values()),
              "ours_rows_equal_fullload": sum(c["ours_rows_equal_fullload_store"] is True for c in commits.values()),
              "t1_identical_images": sum(bool(c["t1_tokens_identical_across_arms"]) for c in commits.values()),
              "bytes_per_image": {k: float(np.mean([c["stores"][k]["bytes"] for c in commits.values()])) for k in ("raster", "official", "packed")},
              "build_ms": {k: float(np.mean([c["stores"][k]["build_ms"] for c in commits.values()])) for k in ("raster", "official", "packed")}}
    n_tokens = [c["N_image"] for c in commits.values()]
    labels, samples = device_writes(run)
    written = samples[-1]["run_written_bytes"] if samples else None
    main_written = None
    if "main_start" in labels and "main_end" in labels:
        main_written = labels["main_end"]["run_written_bytes"] - labels["main_start"]["run_written_bytes"]
    done = json.loads((run / "main_complete.json").read_text()) if complete else None
    starts = sorted((run / "main").glob("start_*.json"))
    ours_read = [r["packed_read_ms"] for r in rows if r["method"] == OURS and r["turn"] > 1]
    pilot_doc = json.loads((res / "pilot.json").read_text()) if (res / "pilot.json").exists() else None
    doc = {"run": run.name, "complete": complete, "images": len(commits), "dialogues": len(dialogs), "requests": len(rows),
           "arms": stats, "paired": pairs, "hyperinfer": {k: v for k, v in hs.items() if k != "layers"},
           "t1_tokens_identical_dialogues": int(t1_same), "token_match_with_recomp_followup": match, "stores": stores,
           "device_written_bytes_run": written, "device_written_bytes_main": main_written,
           "main_process_starts": len(starts), "config_sha256": E.sha(run / "config.json"), "contract_sha256": config["contract_sha256"]}
    E.atomic_json(res / "report.json", doc, replace=True)
    with open(res / "arms.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats)
    with open(res / "paired.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(pairs[0].keys()))
        w.writeheader()
        w.writerows(pairs)
    by = {s["method"]: s for s in stats}
    ratio = {(p["a"], p["b"]): p for p in pairs}
    gate_lines, gate_docs = gates_block(run)
    L = ["# Qwen3-VL-8B × MT-GQA 본실험 보고 (" + run.name + ")", "",
         "측정 보고이며 GO/NO-GO 판정은 두지 않는다.", "",
         "## 요약", "",
         f"- 모델 `{config['model']['model_id']}` (revision `{config['model']['checkpoint_revision']}`), NF4 / eager attention, transformers 4.57.6. "
         f"MT-GQA {len(commits)}장 / {len(dialogs):,}대화 × 3턴, 네 방법을 한 실행에서 대화마다 순서를 돌려 가며 실행 ({len(rows):,}요청"
         + ("" if complete else ", **미완료**") + ").",
         f"- followup EM: ReComp {by['ReComp']['em_followup']:.2f} / FullLoad {by['FullLoad']['em_followup']:.2f} / HyperInfer "
         f"{by['HyperInfer']['em_followup']:.2f} / Ours {by['Ours']['em_followup']:.2f}.",
         f"- followup TTFT 평균 (ms): ReComp {by['ReComp']['ttft_mean_ms']:.1f} / FullLoad {by['FullLoad']['ttft_mean_ms']:.1f} / HyperInfer "
         f"{by['HyperInfer']['ttft_mean_ms']:.1f} / Ours {by['Ours']['ttft_mean_ms']:.1f}.",
         f"- TTFT 비율: Ours/HyperInfer {ratio[('Ours', 'HyperInfer')]['ttft_ratio']:.3f}, Ours/FullLoad {ratio[('Ours', 'FullLoad')]['ttft_ratio']:.3f}, "
         f"Ours/ReComp {ratio[('Ours', 'ReComp')]['ttft_ratio']:.3f}, HyperInfer/FullLoad {ratio[('HyperInfer', 'FullLoad')]['ttft_ratio']:.3f}.",
         f"- HyperInfer: fallback 비율 {100 * hs['fallback_rate']:.1f}% (layer·요청 평균), 평균 Jaccard {hs['mean_jaccard']:.3f}, "
         f"prefetch로 채운 비율 {100 * hs['prefetch_fill']:.1f}%.", "",
         "## 1. 결과 표", "",
         f"이미지당 visual token 수 N: 최소 {min(n_tokens)} / 중앙 {int(np.median(n_tokens))} / 평균 {np.mean(n_tokens):.1f} / 최대 {max(n_tokens)} "
         f"(min/max pixels = {config['model']['min_pixels']:,} / {config['model']['max_pixels']:,}: 256–1024 토큰 범위).", ""]
    L += arms_table(stats) + ["",
         "- followup = T2, T3. EM은 정규화(소문자, 구두점 제거, a/an/the 제거) 후 정답과 완전 일치. T2–T3는 각 방법 자신의 생성 이력을 쓴다.",
         "- T1 TTFT는 store를 만들기 위한 capture가 붙지 않은 T1 요청만의 평균이다(모든 방법이 픽셀부터 계산).",
         "- SSD MB/followup, 읽기 호출/followup은 요청 안에서 실제로 한 `pread`/`preadv`의 합이다(page cache를 비운 뒤). ReComp는 store를 읽지 않는다.", "",
         "## 2. 짝지은 차이 (이미지 단위 paired bootstrap 10,000회, seed 1234, 95% CI)", ""]
    L += paired_table(pairs) + ["",
         "- 같은 (대화, 턴)의 두 방법 요청을 짝지었고, 398장을 복원 추출해 요청 평균을 다시 계산했다.", "",
         "## 3. HyperInfer 세부", "",
         "| 항목 | 값 |", "|---|---|",
         f"| fallback 비율 (layer·요청 평균) | {100 * hs['fallback_rate']:.1f}% |",
         f"| 평균 Jaccard (probe head 3개의 상위 25% 집합, layer·요청 평균) | {hs['mean_jaccard']:.3f} |",
         f"| prefetch로 채운 비율 (layer 1 이후 사용 집합 중) | {100 * hs['prefetch_fill']:.1f}% |",
         f"| K·V chunk 읽기 비율 | {100 * hs['kv_chunk_read_ratio']:.1f}% |",
         f"| prefetch로 읽은 양 / 읽고 쓰지 않은 양 / 동기로 읽은 양 (MB/followup) | {hs['prefetched_mb']:.2f} / {hs['wasted_mb']:.3f} / {hs['sync_mb']:.2f} |",
         f"| layer당 계산 시간 (ms) | {hs['window_ms']:.2f} |",
         f"| 선택 계산 / 빠진 KV 동기 읽기 / GPU 적재 / hook 합계 (ms, 요청 평균) | {hs['select_ms']:.1f} / {hs['sync_read_ms']:.1f} / {hs['gpu_load_ms']:.1f} / {hs['hook_ms']:.1f} |",
         f"| 멈춘 뒤 시작한 읽기 | {hs['late_starts']} (작업 {hs['jobs']:,}개) |", "",
         "layer별 (followup 요청 평균):", "",
         "| layer | Jaccard | fallback | K·V chunk 읽기 | prefetch 채움 | 계산 시간 (ms) |", "|---|---|---|---|---|---|"]
    for p in hs["per_layer"]:
        L.append(f"| {p['layer']} | {p['mean_jaccard']:.3f} | {100 * p['fallback_rate']:.0f}% | {100 * p['kv_chunk_read_ratio']:.1f}% | "
                 + ("—" if p["prefetch_fill"] is None else f"{100 * p['prefetch_fill']:.1f}%") + f" | {f(p['window_ms'], 2)} |")
    L += ["", "## 4. 확인 항목 (본실험 전체)", "",
          f"- T1 생성 토큰이 네 방법에서 같은 대화: {t1_same:,} / {len(dialogs):,}.",
          f"- store를 디스크에서 다시 읽어 조립한 KV = 그 store를 만든 forward의 KV (비트 일치): {stores['readback_bit_equal']} / {len(commits)}장 (store 3종 모두).",
          f"- Ours store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 일치): {stores['ours_rows_equal_fullload']} / {len(commits)}장.",
          "- followup 생성 토큰이 ReComp와 같은 비율: " + ", ".join(f"{k} {100 * v:.2f}%" for k, v in match.items()) + " (각 방법 자신의 이력 기준).",
          f"- store 크기 (이미지당 평균): FullLoad {stores['bytes_per_image']['raster'] / 1e6:.1f} MB, HyperInfer {stores['bytes_per_image']['official'] / 1e6:.1f} MB "
          f"(probe key 사본 포함), Ours {stores['bytes_per_image']['packed'] / 1e6:.1f} MB. 쓰기 시간 평균 {stores['build_ms']['raster']:.0f} / "
          f"{stores['build_ms']['official']:.0f} / {stores['build_ms']['packed']:.0f} ms (TTFT 밖).",
          f"- Ours의 packed 읽기(preadv 1회): 평균 {np.mean(ours_read):.2f} ms, p95 {pct(ours_read, 95):.2f} ms, 20 ms 초과 {100 * np.mean(np.asarray(ours_read) > 20):.2f}%.", "",
          "## 5. gate (본실험 전)", ""] + gate_lines + ["",
          "## 6. 실행 기록", "",
          f"- 본실험 프로세스 시작 횟수: {len(starts)}" + (f", 완료 {done['finished_at_utc']}" if done else ", 미완료") + ".",
          f"- 장치 쓰기량(커널의 장치 전체 카운터, 다른 프로세스 포함): 본실험 구간 "
          + (f"{main_written / 1e9:.1f} GB" if main_written is not None else "—") + ", 실행 전체(gate·DEV 포함) "
          + (f"{written / 1e9:.1f} GB" if written is not None else "—") + "."
          + (f" 본실험 전 예상: {pilot_doc['estimate']['device_write_gb']:.1f} GB, {pilot_doc['estimate']['hours']:.1f}시간." if pilot_doc else ""),
          f"- 계약 `docs/qwen3_mtgqa_contract.md` SHA-256 `{config['contract_sha256']}`, config SHA-256 `{doc['config_sha256']}`.", ""]
    notes = ROOT / "docs/qwen3_mtgqa_report_notes.md"
    if notes.exists():
        L += [notes.read_text().rstrip(), ""]
    (res / "report.md").write_text("\n".join(L) + "\n")
    print(json.dumps({"report": str(res / "report.md"), "complete": complete, "requests": len(rows)}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--pilot", action="store_true")
    g.add_argument("--final", action="store_true")
    ap.add_argument("--phase", default="dev", help="--pilot only; the contract's pilot is the DEV phase")
    a = ap.parse_args()
    run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
    res = ROOT / "results" / run.name
    res.mkdir(parents=True, exist_ok=True)
    LABEL.setdefault(IMPRESS, "IMPRESS")
    if a.pilot:
        pilot(run, res, a.phase)
    else:
        final(run, res)


if __name__ == "__main__":
    main()
