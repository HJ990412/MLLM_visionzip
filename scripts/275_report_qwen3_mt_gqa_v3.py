#!/usr/bin/env python3
"""Reports of the third Qwen3-VL-8B x MT-GQA measurement (docs/qwen3_mtgqa_v3_contract.md): README 60's
measurement with the Ours hook's blocking GPU copy (the call LLaVA's Ours and every FullLoad use).

  --pilot   gate results; the DEV-40 table of the arms run side by side in one session (HyperInfer
            with the KV-head rule / with the previous rule, IMPRESS, Ours with the layer-ordered
            read / one read, FullLoad) next to the first run's and README 60's DEV-40 records; the HyperInfer and Ours detail tables; the estimate of the
            main run -> results/<run>/pilot_report.md, pilot.json
  --final   the main run: HyperInfer and Ours of this run, ReComp and FullLoad from the first run's
            records of the same image, dialogue and turn -> results/<run>/report.md, arms.csv,
            paired.csv, report.json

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
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


X = load_script("_qwen3_eval_v3", "273_eval_qwen3_mt_gqa_v3.py")
R1 = load_script("_qwen3_report", "269_report_qwen3_mt_gqa.py")
REF, REF2 = X.REF_RUN, X.REF2_RUN
HYPER, OURS, HYPER_QH, IMPRESS, OURS_ONCE, FULL = X.HYPER, X.OURS, X.HYPER_QH, X.IMPRESS, X.OURS_ONCE, X.FULL
S_HYPER, S_OURS, S_OURS_BLOCK = "hyperinfer", "ours", "ours_blocking_copy"          # arm names of README 60's run (ours = non-blocking GPU copy)
R_RECOMP, R_FULL, R_HYPER, R_OURS = "recomp", "fullload", "hyperinfer", "ours"          # arm names of the first run
BOOT, SEED = 10000, 1234
NOTES = ROOT / "docs/qwen3_mtgqa_v3_report_notes.md"
f, pct = R1.f, R1.pct


def followups(rows, method):
    return {(r["dialog_id"], r["turn"]): r for r in rows if r["method"] == method and r["turn"] > 1}


def arm(rows, method, label, run_label):
    s = R1.arm_stats(rows, method)
    s["method"] = label
    return {"run": run_label, **s}


def paired(A, B, la, lb, images):
    """Image-level paired bootstrap over the follow-up requests of two arms ({(dialogue, turn): row}): A - B and A / B."""
    if set(A) != set(B):
        raise RuntimeError(f"{la} and {lb} do not cover the same requests")
    idx = {img: i for i, img in enumerate(images)}
    n = len(images)
    cnt, em_a, em_b, tt_a, tt_b = (np.zeros(n) for _ in range(5))
    for key, r in A.items():
        o = B[key]
        if r["image_id"] != o["image_id"] or r["question_id"] != o["question_id"]:
            raise RuntimeError("paired requests are not the same question")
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
    same = sum(A[k]["generated_token_ids"] == B[k]["generated_token_ids"] for k in A)
    out = {"a": la, "b": lb, "images": n, "followup_requests": int(total),
           "em_diff_pp": 100 * float((em_a.sum() - em_b.sum()) / total), "ttft_diff_ms": float((tt_a.sum() - tt_b.sum()) / total),
           "ttft_ratio": float(tt_a.sum() / tt_b.sum())}
    out["em_diff_ci_low"], out["em_diff_ci_high"] = (100 * v for v in ci(ea - eb))
    out["ttft_diff_ci_low"], out["ttft_diff_ci_high"] = ci(ta - tb)
    out["ttft_ratio_ci_low"], out["ttft_ratio_ci_high"] = ci(ta / tb)
    out["same_tokens_share"] = same / len(A)
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def hyper_detail(rows, method):
    fu = [r for r in rows if r["method"] == method and r["turn"] > 1]
    hs = R1.hyper_summary(rows, method)
    io = [r["io_per_kind"] for r in fu]
    out = {k: v for k, v in hs.items() if k != "layers"}
    out.update(em_followup=100 * mean([r["em"] for r in fu]), ttft_mean_ms=mean([r["ttft_ms"] for r in fu]),
               prefill_ms=mean([r["timing_ms"]["prefill"] for r in fu]),
               probe_mb=mean([x["probe"]["bytes"] for x in io]) / 1e6, probe_reads=mean([x["probe"]["preads"] for x in io]),
               probe_pread_ms=mean([x["probe"]["ms"] for x in io]),
               probe_bytes_per_token_layer=mean([x["probe"]["bytes"] / (len(r["layer_sim"]) * (r["N_image"] + 1)) for x, r in zip(io, fu)]),
               kv_mb=mean([x["k"]["bytes"] + x["v"]["bytes"] for x in io]) / 1e6,
               kv_reads=mean([x["k"]["preads"] + x["v"]["preads"] for x in io]),
               kv_pread_ms=mean([x["k"]["ms"] + x["v"]["ms"] for x in io]),
               ssd_mb=mean([r["ssd_read_bytes"] for r in fu]) / 1e6, read_calls=mean([r["read_calls"] for r in fu]),
               fallback_requests_share=mean([any(r["layer_fallback"]) for r in fu]))
    return out


def ours_detail(rows, method):
    fu = [r for r in rows if r["method"] == method and r["turn"] > 1]
    t = [r["ttft_ms"] for r in fu]
    return {"requests": len(fu), "em_followup": 100 * mean([r["em"] for r in fu]), "ttft_mean_ms": mean(t), "ttft_p50_ms": pct(t, 50),
            "ttft_p95_ms": pct(t, 95), "prefill_ms": mean([r["timing_ms"]["prefill"] for r in fu]),
            "read_calls": mean([r["read_calls"] for r in fu]), "ssd_mb": mean([r["ssd_read_bytes"] for r in fu]) / 1e6,
            "packed_read_ms": mean([r["packed_read_ms"] for r in fu]), "read_blocked_ms": mean([r["read_blocked_ms"] for r in fu]),
            "hook_ms": mean([r["hook_ms"] for r in fu]), "gpu_copy_ms": mean([r.get("gpu_copy_ms") for r in fu]),
            "read_overlap_ratio": mean([r.get("read_overlap_ratio") for r in fu]),
            "layers_ready_on_arrival": mean([r.get("layers_ready_on_arrival") for r in fu]),
            "packed_read_ms_p95": pct([r["packed_read_ms"] for r in fu], 95)}


def full_detail(rows, method):
    fu = [r for r in rows if r["method"] == method and r["turn"] > 1]
    return {"requests": len(fu), "ttft_mean_ms": mean([r["ttft_ms"] for r in fu]), "prefill_ms": mean([r["timing_ms"]["prefill"] for r in fu]),
            "hook_ms": mean([r["hook_ms"] for r in fu]), "read_blocked_ms": mean([r["read_blocked_ms"] for r in fu]),
            "read_calls": mean([r["read_calls"] for r in fu]), "ssd_mb": mean([r["ssd_read_bytes"] for r in fu]) / 1e6}


GATE_NAMES = {
    "consistency_store_readback_equals_forward_kv": "SSD에서 다시 읽은 store = 그 store를 만든 forward의 KV (비트 일치; FullLoad·IMPRESS 배치 두 종류·Ours)",
    "ours_layer_stream_equals_one_read": "Ours: layer별 읽기 = 한 번 읽기 (생성 토큰, 읽기 바이트, k, cache 행)",
    "ours_sync_equals_async": "Ours: 동기 = 비동기 (토큰, 읽기 바이트·호출)",
    "ours_repeat": "Ours: 두 번 실행 동일",
    "ours_gpu_copy_is_blocking": "Ours: layer별 읽기 arm 넷(본실험 arm·동기·반복·NaN 주입)이 모두 blocking GPU 복사로 실행됨",
    "ours_rows_equal_fullload_store_rows": "Ours: store의 K·V 행 = FullLoad store의 같은 토큰 행 (비트 일치)",
    "ours_store_equals_the_first_runs_store": "Ours: store = 59절 실행의 store (파일 SHA-256, 선택 토큰, 중요도 비트)",
    "ours_k_is_ceil_quarter_in_every_layer": "Ours: 모든 layer k = ceil(0.25·N)",
    "ours_selection_independent_of_question": "Ours: 선택이 질문과 무관 (다른 대화의 T1 forward에서 다시 계산)",
    "ours_unread_layers_not_used": "Ours: 아직 읽지 않은 layer의 KV를 쓰지 않음 (NaN 주입)",
    "hyperinfer_probe_unit_and_probe_bytes": "HyperInfer: 새 규칙 arm은 KV head 단위(토큰·layer당 768 + 12 B), 이전 규칙 arm은 query head 단위(256 + 12 B)로 실행됨",
    "hyperinfer_keep100_equals_fullload_loader_same_store": "HyperInfer: 유지 100% = 같은 store의 FullLoad loader",
    "hyperinfer_prefetch_off_equals_impress": "HyperInfer: prefetch 끔 ≡ IMPRESS(새 규칙) (토큰, 선택, 바이트, 읽기 호출)",
    "hyperinfer_output_equals_impress": "HyperInfer: 출력·선택 = 같은 세션의 IMPRESS(새 규칙)",
    "hyperinfer_unread_rows_not_used": "HyperInfer: 읽지 않은 KV를 쓰지 않음 (NaN 주입)",
    "hyperinfer_no_read_starts_after_the_stop": "HyperInfer: 계산이 끝난 뒤 새 읽기를 시작하지 않음",
    "hyperinfer_repeat": "HyperInfer: 두 번 실행 동일",
    "turn1_tokens_equal_the_first_run": "T1 생성 토큰 = 59절 실행의 기록 (모든 arm)",
    "turn1_tokens_identical_all_arms": "T1 생성 토큰이 모든 arm에서 같음"}


def gates_block(run):
    lines, docs = [], {}
    for name in ("tests", "logic", "gate", "dev", "admission"):
        p = run / "gates" / f"{name}.json"
        docs[name] = json.loads(p.read_text()) if p.exists() else None
    t = docs["tests"]
    if t:
        for s in t["suites"]:
            lines.append(f"- 기존 테스트 (transformers {s['transformers']}): {s['ran']}개 실행, 실패 {len(s['failed'])}개 — 모두 Qwen3 작업 전부터 있던 실패"
                         f"({len(s['failures_that_existed_before_this_work'])}개 목록), 새 실패 {len(s['new_failures'])}개 → **{s['status']}**")
    g = docs["logic"]
    if g:
        need = g["needed_tests"]
        lines.append(f"- 1절의 테스트 (`tests/test_qwen3_v2.py`): {g['ran']}개 실행, skip {g['skipped']}개. (a) 모델 attention을 KV head별로 합친 점수·선택과 일치 "
                     f"`{need['test_scores_and_selection_equal_the_models_attention_summed_per_kv_head']}`, (b) query head 수 = KV head 수이면 새 규칙 = 기존 규칙 "
                     f"`{need['test_selection_and_output_are_the_same']}` / store 바이트 `{need['test_stores_are_the_same_bytes']}`, "
                     f"(c) 기존 공개 함수 대조 테스트(`tests/test_qwen3_port.py` + `test_impress_official.PublicEquivalenceTests` + `test_hyperinfer_v2`, "
                     f"공개 코드 checkout `{g['public_checkout_head'][:7]}`) {g['shared_function_tests']['ran']}개, skip {g['shared_function_tests']['skipped']}개 "
                     f"→ **{g['status']}**")

    def cell(g):
        if g is None:
            return "—"
        extra = ""
        if "layers_used_before_their_read" in g:
            extra = (f" (요청 {g['requests_checked']}, 읽기 전에 쓴 layer {g['layers_used_before_their_read']}, 뒤 layer가 모두 NaN이던 요청 "
                     f"{g['requests_where_every_later_layer_still_held_nan']})")
        elif "unread_rows_used" in g:
            extra = f" (요청 {g['requests_checked']}, 읽지 않고 쓴 행 {g['unread_rows_used']}, NaN이 남아 있던 요청 {g['requests_where_unread_rows_held_nan']})"
        elif "read_calls_stream_and_one_read" in g:
            extra = f" (요청 {g['requests']}, 불일치 {g['mismatch_count']}, 읽기 호출 {g['read_calls_stream_and_one_read']})"
        elif "wrong_unit" in g:
            extra = f" (followup 요청 {g['requests']}, 단위가 다른 요청 {len(g['wrong_unit'])})"
        elif "requests" in g and "mismatch_count" in g:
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
        return f"**{g['status']}**{extra}"
    lines += ["", "| gate | 4장 (49대화) | DEV 40장 (378대화) |", "|---|---|---|"]
    for key, label in GATE_NAMES.items():
        a = docs["gate"]["gates"].get(key) if docs["gate"] else None
        b = docs["dev"]["gates"].get(key) if docs["dev"] else None
        lines.append(f"| {label} | {cell(a)} | {cell(b)} |")
    if docs["admission"]:
        lines += ["", f"- 본실험 진입 판정: **{docs['admission']['status']}** ({docs['admission']['steps']})"]
    return lines, docs


def run_date(run, phase):
    """When a phase ran, in UTC: 'YYYY-MM-DD HH:MM – [YYYY-MM-DD ]HH:MM UTC' (first process start to completion)."""
    done = run / f"{phase}_complete.json"
    starts = sorted((run / phase).glob("start_*.json"))
    first = json.loads(starts[0].read_text())["at_utc"] if starts else None
    last = json.loads(done.read_text())["finished_at_utc"] if done.exists() else None
    fmt = lambda t: f"{t[:10]} {t[11:16]}"                                                    # noqa: E731
    if first and last:
        return f"{fmt(first)} – {last[11:16] if first[:10] == last[:10] else fmt(last)} UTC"
    return (fmt(first or last) + " UTC") if (first or last) else "—"


def hyper_table(cols):
    """cols: [(label, hyper_detail)]"""
    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(d) for _, d in cols) + " |"
    out = ["| 항목 (followup 요청 평균) | " + " | ".join(lab for lab, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    out += [row("followup EM", lambda d: f(d["em_followup"])),
            row("TTFT 평균 (ms)", lambda d: f(d["ttft_mean_ms"], 1)),
            row("prefill (ms)", lambda d: f(d["prefill_ms"], 1)),
            row("평균 Jaccard (layer·요청 평균)", lambda d: f(d["mean_jaccard"], 3)),
            row("fallback 비율 (layer·요청 평균)", lambda d: f"{100 * d['fallback_rate']:.1f}%"),
            row("fallback layer가 하나라도 있는 요청", lambda d: f"{100 * d['fallback_requests_share']:.1f}%"),
            row("probe 읽기 바이트 (MB) / 토큰·layer당 (B)", lambda d: f"{d['probe_mb']:.2f} / {d['probe_bytes_per_token_layer']:.0f}"),
            row("probe 읽기 호출 수 / 읽기 시간 합 (ms)", lambda d: f"{d['probe_reads']:.1f} / {d['probe_pread_ms']:.2f}"),
            row("요청 thread가 probe를 기다린 시간 (ms): prefetch 대기 + 동기 읽기", lambda d: f"{d['probe_wait_ms']:.2f} + {d['probe_sync_ms']:.2f}"),
            row("K·V chunk 읽기 비율", lambda d: f"{100 * d['kv_chunk_read_ratio']:.1f}%"),
            row("K·V 읽기 바이트 (MB) / 호출 수", lambda d: f"{d['kv_mb']:.2f} / {d['kv_reads']:.1f}"),
            row("prefetch로 채운 비율 (layer 1 이후 사용 집합 중)", lambda d: f"{100 * d['prefetch_fill']:.1f}%"),
            row("prefetch로 읽은 양 / 읽고 쓰지 않은 양 / 동기로 읽은 양 (MB)", lambda d: f"{d['prefetched_mb']:.2f} / {d['wasted_mb']:.3f} / {d['sync_mb']:.2f}"),
            row("선택 계산 시간 (ms)", lambda d: f(d["select_ms"], 2)),
            row("GPU 동기화 대기 / 빠진 KV 동기 읽기 / GPU 적재 (ms)", lambda d: f"{d['sync_wait_ms']:.1f} / {d['sync_read_ms']:.1f} / {d['gpu_load_ms']:.1f}"),
            row("hook 합계 (ms)", lambda d: f(d["hook_ms"], 1)),
            row("SSD MB / 읽기 호출", lambda d: f"{d['ssd_mb']:.2f} / {d['read_calls']:.1f}")]
    return out


def ours_table(cols):
    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(d) for _, d in cols) + " |"
    out = ["| 항목 (followup 요청 평균) | " + " | ".join(lab for lab, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    out += [row("followup EM", lambda d: f(d["em_followup"])),
            row("TTFT 평균 / p50 / p95 (ms)", lambda d: f"{d['ttft_mean_ms']:.1f} / {d['ttft_p50_ms']:.1f} / {d['ttft_p95_ms']:.1f}"),
            row("prefill (ms)", lambda d: f(d["prefill_ms"], 1)),
            row("읽기 호출 수", lambda d: f(d["read_calls"], 1)),
            row("읽은 양 (MB)", lambda d: f(d["ssd_mb"], 2)),
            row("읽기 시간 합 (ms, worker)", lambda d: f(d["packed_read_ms"], 2)),
            row("읽기 대기 시간 (ms, 요청 thread)", lambda d: f(d["read_blocked_ms"], 2)),
            row("hook 시간 (ms)", lambda d: f(d["hook_ms"], 2)),
            row("GPU 복사·cache 기록 호출 시간 (ms)", lambda d: f(d["gpu_copy_ms"], 2)),
            row("계산과 겹친 읽기의 비율 (1 − 읽기 대기 / 읽기 시간)", lambda d: "—" if d["read_overlap_ratio"] is None else f"{100 * d['read_overlap_ratio']:.1f}%"),
            row("hook이 왔을 때 이미 읽혀 있던 layer 수 (36개 중)", lambda d: f(d["layers_ready_on_arrival"], 1))]
    return out


def layer_table(cols):
    """cols: [(label, hyper_detail)] -> per-layer Jaccard / fallback / chunk ratio / prefetch fill"""
    head = "| layer | " + " | ".join(f"{lab}: Jaccard | fallback | K·V chunk 읽기 | prefetch 채움" for lab, _ in cols) + " |"
    out = [head, "|---|" + "---|" * (4 * len(cols))]
    L = len(cols[0][1]["per_layer"])
    for li in range(L):
        cells = [str(li)]
        for _, d in cols:
            p = d["per_layer"][li]
            cells += [f"{p['mean_jaccard']:.3f}", f"{100 * p['fallback_rate']:.0f}%", f"{100 * p['kv_chunk_read_ratio']:.1f}%",
                      "—" if p["prefetch_fill"] is None else f"{100 * p['prefetch_fill']:.1f}%"]
        out.append("| " + " | ".join(cells) + " |")
    cells = ["**전체**"]
    for _, d in cols:
        cells += [f"**{d['mean_jaccard']:.3f}**", f"**{100 * d['fallback_rate']:.1f}%**", f"**{100 * d['kv_chunk_read_ratio']:.1f}%**",
                  f"**{100 * d['prefetch_fill']:.1f}%**"]
    out.append("| " + " | ".join(cells) + " |")
    return out


VISION_END = ("- `<|vision_end|>`의 K/V는 packed 파일에서 **각 layer 구간의 마지막 행**이다(layer l 구간 = [K (head 8 × (k+1)행) | V (head 8 × (k+1)행)], "
              "행 k가 `<|vision_end|>`). 따라서 layer l의 `<|vision_end|>`는 layer l의 선택 토큰과 같은 읽기 호출로 들어온다. 따로 읽는 구간은 없다. "
              "이미지 앞 텍스트(system 프롬프트, `<|vision_start|>` 등)의 K/V는 59절과 같이 store를 열 때 `sys_kv.pt`에서 GPU에 올려 두며 요청 때 읽지 않는다.")


# ------------------------------------------------------------------- pilot
def pilot(run, res, phase="dev"):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    rows, commits = R1.load_phase(run, phase)
    ref_rows, _ = R1.load_phase(REF, phase)
    ref2_rows, _ = R1.load_phase(REF2, phase)
    images = manifest["phase_images"][phase]
    here, there = f"이 세션, {run_date(run, phase)}", f"59절 실행의 DEV 40장, {run_date(REF, phase)}"
    there2 = f"60절 실행의 DEV 40장, {run_date(REF2, phase)}"
    L_ = {HYPER: "HyperInfer (새 규칙: KV head 0·1·2)", HYPER_QH: "HyperInfer (이전 규칙: query head 0·1·2)", IMPRESS: "IMPRESS (새 규칙)",
          OURS: "Ours (layer별 읽기)", OURS_ONCE: "Ours (한 번 읽기)", FULL: "FullLoad"}
    order = [HYPER, HYPER_QH, IMPRESS, OURS, OURS_ONCE, FULL]
    stats = [arm(rows, m, L_[m], here) for m in order]
    ref_stats = [arm(ref_rows, m, lab, there) for m, lab in ((R_RECOMP, "ReComp"), (R_FULL, "FullLoad"), (R_HYPER, "HyperInfer (이전 규칙)"),
                                                            (R_OURS, "Ours (한 번 읽기)"))]
    ref_stats += [arm(ref2_rows, m, lab, there2) for m, lab in ((S_HYPER, "HyperInfer (새 규칙)"), (S_OURS_BLOCK, "Ours (layer별 읽기, 이 실행과 같은 구현)"),
                                                               (S_OURS, "Ours (layer별 읽기, non-blocking GPU 복사)"))]
    fu = {m: followups(rows, m) for m in order}
    rfu = {m: followups(ref_rows, m) for m in (R_RECOMP, R_FULL, R_HYPER, R_OURS)}
    sfu = {m: followups(ref2_rows, m) for m in (S_HYPER, S_OURS, S_OURS_BLOCK)}
    pairs = [paired(fu[a], fu[b], L_[a], L_[b], images) for a, b in
             [(HYPER, HYPER_QH), (HYPER, IMPRESS), (OURS, OURS_ONCE), (OURS, HYPER), (OURS, FULL), (OURS_ONCE, FULL), (HYPER, FULL)]]
    drift = [paired(fu[FULL], rfu[R_FULL], "FullLoad (이 세션)", "FullLoad (59절 실행)", images),
             paired(fu[HYPER_QH], rfu[R_HYPER], "HyperInfer (이전 규칙, 이 세션)", "HyperInfer (59절 실행)", images),
             paired(fu[OURS_ONCE], rfu[R_OURS], "Ours (한 번 읽기, 이 세션)", "Ours (59절 실행)", images),
             paired(fu[HYPER], sfu[S_HYPER], "HyperInfer (새 규칙, 이 세션)", "HyperInfer (60절 실행)", images),
             paired(fu[OURS], sfu[S_OURS_BLOCK], "Ours (layer별 읽기, 이 세션)", "Ours (같은 구현, 60절 실행)", images)]
    versus_nb = paired(fu[OURS], sfu[S_OURS], "Ours (layer별 읽기, 이 세션)", "Ours (non-blocking GPU 복사, 60절 실행)", images)
    hd = {m: hyper_detail(rows, m) for m in (HYPER, HYPER_QH)}
    od = {m: ours_detail(rows, m) for m in (OURS, OURS_ONCE)}
    od_nb = ours_detail(ref2_rows, S_OURS)
    fd = full_detail(rows, FULL)
    gate_lines, gate_docs = gates_block(run)

    # ---- estimate of the main run (two arms)
    n_dev = len(rows)
    e2e = {}
    for r in rows:
        e2e.setdefault((r["method"], r["turn"] > 1), []).append(r["request_e2e_ms"])
    wall = sum(c["image_seconds"] for c in commits.values())
    overhead = (wall - sum(r["request_e2e_ms"] for r in rows) / 1e3) / n_dev
    n_main_dialogs = len(manifest["phase_dialogue_ids"]["main"])
    per_dialog = sum(np.mean(e2e[(m, False)]) + 2 * np.mean(e2e[(m, True)]) for m in X.MAIN_METHODS) / 1e3
    main_requests = manifest["expected_requests"]["main"]
    seconds = n_main_dialogs * per_dialog + overhead * main_requests + 120
    kinds_main = sorted({X.STORE_OF[m] for m in X.MAIN_METHODS})
    store_all = float(np.mean([sum(s["bytes"] for s in c["stores"].values()) for c in commits.values()]))
    store_main = float(np.mean([sum(c["stores"][k]["bytes"] for k in kinds_main) for c in commits.values()]))
    labels, samples = R1.device_writes(run)
    dev_written = None
    if f"{phase}_start" in labels and f"{phase}_end" in labels:
        dev_written = labels[f"{phase}_end"]["run_written_bytes"] - labels[f"{phase}_start"]["run_written_bytes"]
    other = max(0.0, (dev_written - store_all * len(commits)) / n_dev) if dev_written is not None else 16384.0
    n_main_images = len(manifest["phase_images"]["main"])
    writes = store_main * n_main_images + other * main_requests
    estimate = {"main_requests": main_requests, "seconds_per_request": seconds / main_requests, "hours": seconds / 3600,
                "request_e2e_seconds_per_dialogue_2_arms": per_dialog, "overhead_seconds_per_request": overhead,
                "store_bytes_per_image_main_arms": store_main, "store_kinds_main": kinds_main, "other_written_bytes_per_request": other,
                "dev_device_written_bytes": dev_written, "device_write_gb": writes / 1e9,
                "store_write_gb": store_main * n_main_images / 1e9, "basis": "DEV 40 images of this run"}
    written_so_far = samples[-1]["run_written_bytes"] if samples else None
    doc = {"run": run.name, "arms": stats, "reference_arms": ref_stats, "paired": pairs, "drift": drift, "versus_non_blocking_copy": versus_nb,
           "hyperinfer": {m: hd[m] for m in hd}, "ours": od, "ours_non_blocking_copy_readme60_dev": od_nb, "fullload": fd, "estimate": estimate,
           "device_written_bytes_so_far": written_so_far, "config_sha256": X.sha(run / "config.json"),
           "gates": {k: (v["status"] if v else None) for k, v in gate_docs.items()}}
    X.atomic_json(res / "pilot.json", doc, replace=True)

    n_tokens = [c["N_image"] for c in commits.values()]
    new, old = hd[HYPER], hd[HYPER_QH]
    L = ["# Qwen3-VL-8B × MT-GQA 재측정(Ours의 GPU 복사를 LLaVA와 같게): gate와 DEV 40장 파일럿 (" + run.name + ")", "",
         f"계약 `docs/qwen3_mtgqa_v3_contract.md` (SHA-256 `{config['contract_sha256']}`), 모델 `{config['model']['model_id']}` "
         f"revision `{config['model']['checkpoint_revision']}`, NF4 / eager attention, transformers 4.57.6. 실행 조건은 README 59절 실행"
         f"(`{config['reference_run']['run']}`)과 같다.", "",
         "## 1. gate 결과", ""] + gate_lines + ["",
         "## 2. DEV 40장 표 (378대화 × 3턴, 여섯 arm을 한 세션에서 대화마다 순서를 돌려 가며 실행)", "",
         f"이미지당 visual token 수 N: 최소 {min(n_tokens)} / 중앙 {int(np.median(n_tokens))} / 평균 {np.mean(n_tokens):.1f} / 최대 {max(n_tokens)}.", "",
         f"이 세션 ({run_date(run, phase)}):", ""]
    L += R1.arms_table(stats) + ["", f"59절 실행({run_date(REF, phase)})과 60절 실행({run_date(REF2, phase)})의 같은 40장 기록 (참고; 위에서부터 59절 4행, 60절 3행):", ""] + R1.arms_table(ref_stats) + ["",
         "짝지은 비교 (같은 세션, 이미지 단위 paired bootstrap 10,000회, seed 1234):", ""] + R1.paired_table(pairs) + ["",
         "실행 간 변동 확인 — 같은 구현을 이 세션과 59절·60절 실행에서 잰 값의 차이(같은 40장·대화·턴):", ""] + R1.paired_table(drift) + ["",
         "- 생성 토큰이 같은 followup 요청의 비율: " + ", ".join(f"{p['a']} = {p['b']} {100 * p['same_tokens_share']:.2f}%" for p in drift) + ".", "",
         "## 3. HyperInfer: 새 규칙(KV head 0·1·2)과 이전 규칙(query head 0·1·2)", "",
         "- **새 규칙**: probe head = KV head 0·1·2. KV head g의 점수 = 그 head를 쓰는 query head 4개(4g…4g+3)의 attention 열 합을 더한 값. "
         "probe key 사본 = KV head 0·1·2의 key(토큰·layer당 768 B) + prefix 행 중요도 trailer(12 B). KV head별 상위 k = ceil(0.25·N), "
         "세 집합의 평균 pairwise Jaccard ≥ 0.3이면 투표 선택, 아니면 그 layer 전체를 mask 없이 사용. 선택은 KV head 8개 전체에 적용.",
         "- **이전 규칙**(59절): probe head = query head 0·1·2(셋 다 KV head 0의 key를 씀), probe key 사본 = KV head 0의 key(256 B) + trailer(12 B).",
         "- 두 arm의 K·V 파일·저장 순서·chunk·prefetch·멈춤은 같다. 다른 것은 probe key 사본과 선택 계산뿐이다.", ""]
    L += hyper_table([("HyperInfer (새 규칙)", new), ("HyperInfer (이전 규칙)", old)]) + ["",
         "layer별 (followup 요청 평균):", ""] + layer_table([("새 규칙", new), ("이전 규칙", old)]) + ["",
         "- **Jaccard** = probe head 세 개의 상위 25% 집합 사이 평균 pairwise Jaccard. **fallback** = 그 layer가 전체를 mask 없이 쓴 요청의 비율. "
         "**K·V chunk 읽기** = 그 layer에서 읽은 chunk 수 / 전체 chunk 수. **prefetch 채움** = 사용 집합 중 K·V가 모두 prefetch로 들어온 토큰의 비율"
         "(layer 0에는 prefetch가 없음).", "",
         "## 4. Ours: layer별 읽기와 한 번 읽기", "",
         "- **layer별 읽기**(`readahead=\"layer_stream\"`): worker 1개가 packed 파일을 layer 0, 1, …, 35의 구간 순서로 읽고(`preadv` 36회), 각 layer의 hook이 "
         "자기 구간을 받아 GPU로 복사해 그 layer의 cache에 쓴다. 읽기는 TTFT 타이머가 시작되고 프롬프트를 토큰화한 뒤에 시작한다.",
         "- **한 번 읽기**(`readahead=\"none\"`, 59절): packed 파일 전체를 `preadv` 한 번으로 읽은 뒤 cache를 만들고 계산을 시작한다.",
         "- **host → GPU 복사**: 두 방식 모두, 그리고 FullLoad도, LLaVA의 hook과 같은 blocking 호출(`Tensor.to(device)`)이다(계약 4절). "
         "60절 실행의 본실험 arm이 쓴 non-blocking 복사(`non_blocking=True`)는 이 실행에서 쓰지 않는다. 오른쪽 열은 60절 실행의 DEV 40장 기록이다(참고, 다른 세션).", "",
         VISION_END, ""]
    L += ours_table([("Ours (layer별 읽기)", od[OURS]), ("Ours (한 번 읽기)", od[OURS_ONCE]),
                     ("참고: Ours (layer별 읽기, non-blocking GPU 복사; 60절 실행)", od_nb)]) + ["",
         "이 세션의 Ours(layer별 읽기)와 60절 실행의 non-blocking 복사 arm(다른 세션):", ""] + R1.paired_table([versus_nb]) + ["",
         f"- 두 arm의 생성 토큰이 같은 followup 요청: {100 * versus_nb['same_tokens_share']:.2f}%.", "",
         f"- FullLoad(이 세션): TTFT {fd['ttft_mean_ms']:.1f} ms, prefill {fd['prefill_ms']:.1f} ms, hook {fd['hook_ms']:.1f} ms, 읽기 대기 "
         f"{fd['read_blocked_ms']:.2f} ms, 읽기 호출 {fd['read_calls']:.0f}회, {fd['ssd_mb']:.1f} MB/followup.", "",
         "## 5. 본실험 예상", "",
         f"- 요청 수 {main_requests:,} (398장 / {n_main_dialogs:,}대화 × 3턴 × 2 arm: HyperInfer(새 규칙), Ours(layer별 읽기)).",
         f"- 예상 소요 시간: **약 {estimate['hours']:.2f}시간** (요청당 {estimate['seconds_per_request']:.3f} s = 요청 자체 "
         f"{per_dialog / 6:.3f} s + 요청 사이 작업 {overhead:.3f} s; DEV 40장 실측 기준).",
         f"- 예상 장치 쓰기량: **약 {estimate['device_write_gb']:.1f} GB** (store 2종 이미지당 {store_main / 1e6:.1f} MB × 398장 = "
         f"{estimate['store_write_gb']:.1f} GB + 기록·상태 파일 등 요청당 {other / 1e3:.1f} kB; 커널의 장치 전체 쓰기 카운터 기준이라 다른 프로세스의 쓰기도 포함)."
         + (f" gate·DEV까지 이 실행이 쓴 양: {written_so_far / 1e9:.1f} GB." if written_so_far is not None else ""), ""]
    (res / "pilot_report.md").write_text("\n".join(L) + "\n")
    X.STATUS.update(run, expected_total_hours=round(estimate["hours"], 2), expected_ssd_write_gb=round(estimate["device_write_gb"], 1),
                    pilot_report=str((res / "pilot_report.md").relative_to(ROOT)))
    print(json.dumps({"pilot_report": str(res / "pilot_report.md"), "estimate": estimate}, indent=1))


# ------------------------------------------------------------------- final
def final(run, res):
    config = json.loads((run / "config.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    rows, commits = R1.load_phase(run, "main")
    complete = (run / "main_complete.json").exists()
    images = [i for i in manifest["phase_images"]["main"] if i in commits]
    ref_rows, ref_commits = R1.load_phase(REF, "main")
    ref_rows = [r for r in ref_rows if r["image_id"] in commits]
    ref2_rows, _ = R1.load_phase(REF2, "main")
    ref2_rows = [r for r in ref2_rows if r["image_id"] in commits]
    d_new, d_ref, d_ref2 = run_date(run, "main"), run_date(REF, "main"), run_date(REF2, "main")
    stats = [arm(ref_rows, R_RECOMP, "ReComp", f"59절 기록 ({d_ref})"), arm(ref_rows, R_FULL, "FullLoad", f"59절 기록 ({d_ref})"),
             arm(rows, HYPER, "HyperInfer", f"이 실행 ({d_new})"), arm(rows, OURS, "Ours", f"이 실행 ({d_new})")]
    ref_stats = [arm(ref_rows, R_HYPER, "HyperInfer (59절: query head 0·1·2)", f"59절 기록 ({d_ref})"),
                 arm(ref_rows, R_OURS, "Ours (59절: 한 번 읽기)", f"59절 기록 ({d_ref})"),
                 arm(ref2_rows, S_HYPER, "HyperInfer (60절: 같은 구현)", f"60절 기록 ({d_ref2})"),
                 arm(ref2_rows, S_OURS, "Ours (60절: layer별 읽기, non-blocking GPU 복사)", f"60절 기록 ({d_ref2})")]
    A = {HYPER: followups(rows, HYPER), OURS: followups(rows, OURS)}
    Rf = {m: followups(ref_rows, m) for m in (R_RECOMP, R_FULL, R_HYPER, R_OURS)}
    Sf = {m: followups(ref2_rows, m) for m in (S_HYPER, S_OURS)}
    pairs = [paired(A[OURS], A[HYPER], "Ours", "HyperInfer", images),
             paired(A[OURS], Rf[R_FULL], "Ours", "FullLoad (59절 기록)", images),
             paired(A[OURS], Rf[R_RECOMP], "Ours", "ReComp (59절 기록)", images),
             paired(A[HYPER], Rf[R_FULL], "HyperInfer", "FullLoad (59절 기록)", images)]
    ref_pairs = [paired(A[HYPER], Rf[R_HYPER], "HyperInfer", "HyperInfer (59절: query head 0·1·2)", images),
                 paired(A[OURS], Rf[R_OURS], "Ours", "Ours (59절: 한 번 읽기)", images),
                 paired(A[HYPER], Rf[R_RECOMP], "HyperInfer", "ReComp (59절 기록)", images),
                 paired(A[HYPER], Sf[S_HYPER], "HyperInfer", "HyperInfer (60절: 같은 구현)", images),
                 paired(A[OURS], Sf[S_OURS], "Ours", "Ours (60절: non-blocking GPU 복사)", images)]
    hs, hs_ref = hyper_detail(rows, HYPER), hyper_detail(ref_rows, R_HYPER)
    od, od_ref, od_nb = ours_detail(rows, OURS), None, ours_detail(ref2_rows, S_OURS)
    ref_ours = [r for r in ref_rows if r["method"] == R_OURS and r["turn"] > 1]
    od_ref = {"ttft_mean_ms": mean([r["ttft_ms"] for r in ref_ours]), "prefill_ms": mean([r["timing_ms"]["prefill"] for r in ref_ours]),
              "packed_read_ms": mean([r["packed_read_ms"] for r in ref_ours]), "read_blocked_ms": mean([r["read_blocked_ms"] for r in ref_ours]),
              "read_calls": mean([r["read_calls"] for r in ref_ours]), "ssd_mb": mean([r["ssd_read_bytes"] for r in ref_ours]) / 1e6,
              "em_followup": 100 * mean([r["em"] for r in ref_ours])}
    dialogs = sorted({r["dialog_id"] for r in rows})
    key = {(r["method"], r["dialog_id"], r["turn"]): r for r in rows}
    t1_same = sum(key[(HYPER, d, 1)]["generated_token_ids"] == key[(OURS, d, 1)]["generated_token_ids"] for d in dialogs)
    refs = [c["reference"] for c in commits.values()]
    kinds = sorted({X.STORE_OF[m] for m in X.MAIN_METHODS})
    checks = {"t1_dialogues": sum(r["t1_dialogues"] for r in refs), "t1_dialogues_with_other_tokens_than_first_run": sum(r["t1_dialogues_with_other_tokens"] for r in refs),
              "t1_same_two_arms": int(t1_same),
              "packed_sha256_same_images": sum(bool(r["packed_sha256_same"]) for r in refs),
              "packed_selection_same_images": sum(bool(r["packed_selection_same"]) for r in refs),
              "N_image_same_images": sum(bool(r["N_image_same"]) for r in refs),
              "readback_bit_equal_images": sum(all(s["readback_bit_equal_to_forward"] for s in c["stores"].values()) for c in commits.values()),
              "bytes_per_image": {k: float(np.mean([c["stores"][k]["bytes"] for c in commits.values()])) for k in kinds},
              "build_ms": {k: float(np.mean([c["stores"][k]["build_ms"] for c in commits.values()])) for k in kinds},
              "ref_bytes_per_image": {k: float(np.mean([c["stores"][k]["bytes"] for i, c in ref_commits.items() if i in commits]))
                                      for k in ("raster", "official", "packed")}}
    n_tokens = [c["N_image"] for c in commits.values()]
    labels, samples = R1.device_writes(run)
    written = samples[-1]["run_written_bytes"] if samples else None
    main_written = None
    if "main_start" in labels and "main_end" in labels:
        main_written = labels["main_end"]["run_written_bytes"] - labels["main_start"]["run_written_bytes"]
    done = json.loads((run / "main_complete.json").read_text()) if complete else None
    starts = sorted((run / "main").glob("start_*.json"))
    seconds = sum(c["image_seconds"] for c in commits.values())
    pilot_doc = json.loads((res / "pilot.json").read_text()) if (res / "pilot.json").exists() else None
    doc = {"run": run.name, "reference_run": REF.name, "complete": complete, "images": len(commits), "dialogues": len(dialogs), "requests": len(rows),
           "arms": stats, "reference_arms": ref_stats, "paired": pairs, "reference_paired": ref_pairs,
           "hyperinfer": hs, "hyperinfer_first_run": hs_ref, "ours": od, "ours_first_run": od_ref, "ours_readme60_non_blocking_copy": od_nb, "checks": checks,
           "reference_rows_run": REF2.name,
           "device_written_bytes_run": written, "device_written_bytes_main": main_written, "image_seconds_total": seconds,
           "main_process_starts": len(starts), "config_sha256": X.sha(run / "config.json"), "contract_sha256": config["contract_sha256"]}
    X.atomic_json(res / "report.json", doc, replace=True)
    with open(res / "arms.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(stats[0].keys()))
        w.writeheader()
        w.writerows(stats + ref_stats)
    with open(res / "paired.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind"] + list(pairs[0].keys()))
        w.writeheader()
        w.writerows([{"kind": "main", **p} for p in pairs] + [{"kind": "reference", **p} for p in ref_pairs])
    by = {s["method"]: s for s in stats}
    P = {(p["a"], p["b"]): p for p in pairs + ref_pairs}
    gate_lines, _ = gates_block(run)

    def with_run(table_stats):
        lines = R1.arms_table(table_stats)
        lines[0] = "| 방법 | 실행 " + lines[0][len("| 방법 "):]
        lines[1] = "|---" + lines[1]
        for i, s in enumerate(table_stats):
            head, rest = lines[2 + i].split(" | ", 1)
            lines[2 + i] = f"{head} | {s['run']} | {rest}"
        return lines
    oh, of_, orc, hf = (P[("Ours", "HyperInfer")], P[("Ours", "FullLoad (59절 기록)")], P[("Ours", "ReComp (59절 기록)")],
                        P[("HyperInfer", "FullLoad (59절 기록)")])
    hh, oo = P[("HyperInfer", "HyperInfer (60절: 같은 구현)")], P[("Ours", "Ours (60절: non-blocking GPU 복사)")]
    L = ["# Qwen3-VL-8B × MT-GQA 재측정 보고: HyperInfer(논문의 GQA 규칙)와 Ours(layer별 비동기 읽기, LLaVA와 같은 blocking GPU 복사) (" + run.name + ")", "",
         "측정 보고이며 판정은 두지 않는다.", "",
         "## 요약", "",
         f"- 모델 `{config['model']['model_id']}` (revision `{config['model']['checkpoint_revision']}`), NF4 / eager attention, transformers 4.57.6. "
         f"MT-GQA {len(commits)}장 / {len(dialogs):,}대화 × 3턴. 이 실행({d_new})은 HyperInfer와 Ours 두 arm을 대화마다 번갈아 돌렸다({len(rows):,}요청"
         + ("" if complete else ", **미완료**") + f"). ReComp와 FullLoad는 다시 재지 않고 README 59절 실행(`{REF.name}`, {d_ref})의 같은 이미지·대화·턴 기록과 짝지었다.",
         "- HyperInfer: 논문 IV-A의 GQA 규칙 — KV head 0·1·2 각각에 대해 그 head를 쓰는 query head 4개의 토큰 점수를 합쳐 상위 25%를 고르고, 세 집합으로 "
         "투표·fallback을 정한다. Ours: packed 파일을 layer 순서의 36개 구간으로 worker가 읽고 각 layer가 자기 구간이 오면 계산한다.",
         "- **60절 실행과 다른 점은 하나다: Ours hook의 host → GPU 복사가 LLaVA의 Ours·FullLoad, Qwen3의 FullLoad와 같은 blocking 호출(`Tensor.to(device)`)이다.** "
         "60절 실행은 Ours에만 non-blocking 복사를 썼다. HyperInfer는 60절과 같은 구현을 다시 잰 것이다.",
         f"- followup EM: ReComp {by['ReComp']['em_followup']:.2f} / FullLoad {by['FullLoad']['em_followup']:.2f} / HyperInfer "
         f"{by['HyperInfer']['em_followup']:.2f} / Ours {by['Ours']['em_followup']:.2f}.",
         f"- followup TTFT 평균 (ms): ReComp {by['ReComp']['ttft_mean_ms']:.1f} / FullLoad {by['FullLoad']['ttft_mean_ms']:.1f} / HyperInfer "
         f"{by['HyperInfer']['ttft_mean_ms']:.1f} / Ours {by['Ours']['ttft_mean_ms']:.1f}.",
         f"- TTFT 비율: Ours/HyperInfer {oh['ttft_ratio']:.3f}, Ours/FullLoad {of_['ttft_ratio']:.3f}, Ours/ReComp {orc['ttft_ratio']:.3f}, "
         f"HyperInfer/FullLoad {hf['ttft_ratio']:.3f}.",
         f"- 59절의 같은 방법과의 차이: HyperInfer EM {P[('HyperInfer', 'HyperInfer (59절: query head 0·1·2)')]['em_diff_pp']:+.2f} pp, TTFT 비율 "
         f"{P[('HyperInfer', 'HyperInfer (59절: query head 0·1·2)')]['ttft_ratio']:.3f}; Ours EM {P[('Ours', 'Ours (59절: 한 번 읽기)')]['em_diff_pp']:+.2f} pp, "
         f"TTFT 비율 {P[('Ours', 'Ours (59절: 한 번 읽기)')]['ttft_ratio']:.3f}.",
         f"- 60절의 같은 방법과의 차이: HyperInfer(같은 구현) EM {hh['em_diff_pp']:+.2f} pp, TTFT {hh['ttft_diff_ms']:+.1f} ms (비율 {hh['ttft_ratio']:.3f}), 생성 토큰이 같은 요청 "
         f"{100 * hh['same_tokens_share']:.2f}%; Ours(60절은 non-blocking 복사) EM {oo['em_diff_pp']:+.2f} pp, TTFT {oo['ttft_diff_ms']:+.1f} ms (비율 {oo['ttft_ratio']:.3f}), "
         f"생성 토큰이 같은 요청 {100 * oo['same_tokens_share']:.2f}%.",
         f"- HyperInfer: fallback 비율 {100 * hs['fallback_rate']:.1f}% (59절 {100 * hs_ref['fallback_rate']:.1f}%), 평균 Jaccard {hs['mean_jaccard']:.3f} "
         f"(59절 {hs_ref['mean_jaccard']:.3f}), prefetch로 채운 비율 {100 * hs['prefetch_fill']:.1f}% (59절 {100 * hs_ref['prefetch_fill']:.1f}%).", "",
         "## 1. 네 방법 표", "",
         f"이미지당 visual token 수 N: 최소 {min(n_tokens)} / 중앙 {int(np.median(n_tokens))} / 평균 {np.mean(n_tokens):.1f} / 최대 {max(n_tokens)} "
         f"(min/max pixels = {config['model']['min_pixels']:,} / {config['model']['max_pixels']:,}: 256–1024 토큰 범위).", ""]
    L += with_run(stats) + ["", "참고 행 — 59절 실행의 HyperInfer·Ours(이전 구현)와 60절 실행의 HyperInfer(같은 구현)·Ours(non-blocking GPU 복사):", ""] + with_run(ref_stats) + ["",
         "- followup = T2, T3. EM은 정규화(소문자, 구두점 제거, a/an/the 제거) 후 정답과 완전 일치. T2–T3는 각 방법 자신의 생성 이력을 쓴다.",
         "- T1은 모든 방법이 픽셀부터 계산한다. T1 TTFT는 store capture가 붙지 않은 T1 요청만의 평균이다.",
         "- SSD MB/followup, 읽기 호출/followup은 요청 안에서 실제로 한 `pread`/`preadv`의 합이다(page cache를 비운 뒤). ReComp는 store를 읽지 않는다.",
         "- ReComp·FullLoad 행은 다른 실행(표의 실행 시각)의 기록이다. 같은 구현을 여러 실행에서 잰 값의 차이는 6절(DEV 40장 파일럿)에 적었다.",
         "- host → GPU 복사는 FullLoad, HyperInfer, Ours 모두 blocking 호출이다(LLaVA 실험과 같음).", "",
         "## 2. 짝지은 차이 (이미지 단위 paired bootstrap 10,000회, seed 1234, 95% CI)", ""]
    L += R1.paired_table(pairs) + ["", "참고 행:", ""] + R1.paired_table(ref_pairs) + ["",
         f"- 같은 (대화, 턴)의 두 요청을 짝지었고, {len(images)}장을 복원 추출해 요청 평균을 다시 계산했다. Ours − HyperInfer는 같은 실행 안의 짝이고, "
         "나머지는 이 실행의 요청과 59절·60절 실행의 같은 요청을 짝지은 것이다.", "",
         "## 3. HyperInfer 세부 (본실험 followup 요청 평균; 오른쪽은 59절 실행의 본실험 기록)", ""]
    L += hyper_table([("HyperInfer (이 실행: KV head 0·1·2)", hs), ("HyperInfer (59절: query head 0·1·2)", hs_ref)]) + ["",
         f"- 멈춘 뒤 시작한 읽기: {hs['late_starts']} (작업 {hs['jobs']:,}개).", "",
         "layer별 (followup 요청 평균):", ""] + layer_table([("이 실행", hs), ("59절", hs_ref)]) + ["",
         "## 4. Ours 세부 (본실험 followup 요청 평균)", "",
         "| 항목 | Ours (이 실행: layer별 읽기, blocking GPU 복사) | Ours (59절: 한 번 읽기) | Ours (60절: layer별 읽기, non-blocking GPU 복사) |", "|---|---|---|---|",
         f"| TTFT 평균 (ms) | {od['ttft_mean_ms']:.1f} | {od_ref['ttft_mean_ms']:.1f} | {od_nb['ttft_mean_ms']:.1f} |",
         f"| prefill (ms) | {od['prefill_ms']:.1f} | {od_ref['prefill_ms']:.1f} | {od_nb['prefill_ms']:.1f} |",
         f"| 읽기 호출 수 | {od['read_calls']:.1f} | {od_ref['read_calls']:.1f} | {od_nb['read_calls']:.1f} |",
         f"| 읽은 양 (MB) | {od['ssd_mb']:.2f} | {od_ref['ssd_mb']:.2f} | {od_nb['ssd_mb']:.2f} |",
         f"| 읽기 시간 합 (ms, worker) | {od['packed_read_ms']:.2f} | {od_ref['packed_read_ms']:.2f} | {od_nb['packed_read_ms']:.2f} |",
         f"| 읽기 대기 시간 (ms, 요청 thread) | {od['read_blocked_ms']:.2f} | {od_ref['read_blocked_ms']:.2f} | {od_nb['read_blocked_ms']:.2f} |",
         f"| hook 시간 (ms) | {od['hook_ms']:.2f} | — | {od_nb['hook_ms']:.2f} |",
         f"| 계산과 겹친 읽기의 비율 | {100 * od['read_overlap_ratio']:.1f}% | — | {100 * od_nb['read_overlap_ratio']:.1f}% |",
         f"| hook이 왔을 때 이미 읽혀 있던 layer 수 (36개 중) | {od['layers_ready_on_arrival']:.1f} | — | {od_nb['layers_ready_on_arrival']:.1f} |", "",
         "- 이 실행의 hook 시간에는 blocking 복사가 앞 layer의 GPU 계산이 끝나기를 기다린 시간이 들어 있다(FullLoad의 hook과 같은 성질).", "",
         VISION_END, "",
         "## 5. 확인 항목 (본실험 전체)", "",
         f"- T1 생성 토큰이 59절 실행의 기록과 다른 대화: {checks['t1_dialogues_with_other_tokens_than_first_run']} / {checks['t1_dialogues']:,} "
         f"(두 arm 모두 비교). 두 arm의 T1 토큰이 서로 같은 대화: {t1_same:,} / {len(dialogs):,}.",
         f"- Ours의 store가 59절 실행의 store와 같은 이미지: 파일 SHA-256 {checks['packed_sha256_same_images']} / {len(commits)}, 선택 토큰 "
         f"{checks['packed_selection_same_images']} / {len(commits)} — 저장 형식·토큰·바이트가 59절과 같다.",
         f"- store를 디스크에서 다시 읽은 값 = 그 store를 만든 forward의 KV (비트 일치): {checks['readback_bit_equal_images']} / {len(commits)}장 (store 2종 모두).",
         f"- store 크기 (이미지당 평균): HyperInfer {checks['bytes_per_image'][X.OFFICIAL_KV] / 1e6:.1f} MB (59절 {checks['ref_bytes_per_image']['official'] / 1e6:.1f} MB; "
         f"probe key 사본이 KV head 3개분으로 늘어남), Ours {checks['bytes_per_image'][X.PACKED] / 1e6:.1f} MB (59절 {checks['ref_bytes_per_image']['packed'] / 1e6:.1f} MB).", "",
         "## 6. gate와 DEV 40장 파일럿 (본실험 전)", ""] + gate_lines + [""]
    if pilot_doc:
        L += ["DEV 40장에서 같은 세션에 나란히 잰 값(자세한 표는 `pilot_report.md`):", "",
              "| arm (DEV 40장, 같은 세션) | followup EM | TTFT 평균 (ms) | SSD MB/followup | 읽기 호출/followup |", "|---|---|---|---|---|"]
        for s in pilot_doc["arms"]:
            L.append(f"| {s['method']} | {s['em_followup']:.2f} | {s['ttft_mean_ms']:.1f} | {s['ssd_mb_per_followup']:.2f} | {s['read_calls_per_followup']:.1f} |")
        L += ["", "실행 간 변동(같은 구현, 이 세션 − 59절·60절 실행의 DEV 40장):", ""] + R1.paired_table(pilot_doc["drift"]) + [""]
    L += ["## 7. 실행 기록", "",
          f"- 본실험 프로세스 시작 횟수: {len(starts)}" + (f", 완료 {done['finished_at_utc']}" if done else ", 미완료")
          + f". 이미지 처리 시간 합 {seconds / 3600:.2f}시간.",
          "- 장치 쓰기량(커널의 장치 전체 카운터, 다른 프로세스 포함): 본실험 구간 "
          + (f"{main_written / 1e9:.1f} GB" if main_written is not None else "—") + ", 실행 전체(gate·DEV 포함) "
          + (f"{written / 1e9:.1f} GB" if written is not None else "—") + "."
          + (f" 본실험 전 예상: {pilot_doc['estimate']['device_write_gb']:.1f} GB, {pilot_doc['estimate']['hours']:.2f}시간." if pilot_doc else ""),
          f"- 계약 `docs/qwen3_mtgqa_v3_contract.md` SHA-256 `{config['contract_sha256']}`, config SHA-256 `{doc['config_sha256']}`.", ""]
    if NOTES.exists():
        L += [NOTES.read_text().rstrip(), ""]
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
    if a.pilot:
        pilot(run, res, a.phase)
    else:
        final(run, res)


if __name__ == "__main__":
    main()
