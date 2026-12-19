#!/usr/bin/env python3
"""Reports of the Qwen3-VL-8B x MT-GQA S-1280 run (docs/qwen3_mtgqa_res1280_contract.md, section 7).
This file is scripts/286_report_qwen3_mt_gqa_res.py reading scripts/298 instead of scripts/284; the summary table puts
README 64's S-low and S-high (results/qwen3_mtgqa_res_20261210T033151Z/report.json, another day) next to S-1280.

  pilot --run runs/qwen3_mtgqa_res_<setting>_<TAG>     gate results, the DEV 40 table and the estimate of the main phase
                                                       (hours, device writes) -> results/<run name>/pilot_report.md
  final --chain <TAG>                                   both settings -> results/qwen3_mtgqa_res_<TAG>/{report.md, arms.csv,
                                                       paired.csv, report.json}

A measurement report: no verdict.  Nothing here loads a model or touches the GPU.  A setting whose gate failed, or whose
main phase is not complete, is reported as such (with what exists) and has no result rows.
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


Q = load_script("_qwen3_res1280_eval", "298_eval_qwen3_mt_gqa_res1280.py")
R3 = load_script("_qwen3_res_report_v3", "275_report_qwen3_mt_gqa_v3.py")       # paired bootstrap, per-method details
R1 = R3.R1                                                                       # scripts/269: arm table, HyperInfer summary
E = Q.E
RECOMP, FULL, HYPER, OURS, IMPRESS = Q.RECOMP, Q.FULL, Q.HYPER, Q.OURS, Q.IMPRESS
LABEL = Q.LABEL
PAIRS = [(OURS, HYPER), (OURS, FULL), (OURS, RECOMP), (HYPER, FULL)]
RATIOS = [(OURS, FULL), (OURS, HYPER), (HYPER, FULL), (OURS, RECOMP)]
KV_BYTES_PER_TOKEN = 147456                                     # 36 layers x (K + V) x 8 KV heads x 128 x 2 B (bfloat16)
PREV_REPORT = ROOT / "results/qwen3_mtgqa_res_20261210T033151Z/report.json"       # README 64: S-low and S-high
LLAVA_REPORT = ROOT / "results/gpu_copy_mtgqa_20261208T081352Z/report.json"   # README 62: DEV 40 images, three models
LLAVA = [("l15", "LLaVA-1.5-7B", "llava15", {FULL: "fullload_async_ws", HYPER: "hyperinfer_async_ws",
                                             OURS: "llava15_kv_U25_origorder_packed_async_ws"}),
         ("next", "LLaVA-NeXT-7B", "llava_next", {FULL: "fullload_async_ws", HYPER: "hyperinfer_async_ws",
                                                  OURS: "ours_origorder_kv25_U_packed_async_ws"})]
f, pct = R1.f, R1.pct
GATE_NAMES = {
    "0_every_arm_ran_in_its_configuration": "0. 모든 arm이 자기 구성(worker 복사, 읽기 방식, KV head 단위)과 이 설정의 해상도로 돌았다",
    "1_store_read_back_from_ssd_equals_the_turn1_forward_kv": "1. SSD에서 조립한 KV = 그 store를 만든 T1 forward의 KV (비트 일치, store 3종)",
    "2a_ours_k_is_ceil_quarter_in_every_layer": "2a. Ours: 모든 layer k = ceil(0.25·N)",
    "2b_ours_rows_equal_fullload_store_rows": "2b. Ours: store 행 = FullLoad store의 같은 토큰 행",
    "2c_ours_selection_independent_of_question": "2c. Ours: 질문 무관",
    "2d_ours_sync_equals_async": "2d. Ours: 동기 = 비동기",
    "2e_ours_repeat": "2e. Ours: 두 번 실행 동일",
    "3a_hyperinfer_keep100_equals_fullload_loader_same_store": "3a. HyperInfer: 유지 100% = 같은 store의 FullLoad loader",
    "3b_hyperinfer_prefetch_off_equals_impress": "3b. HyperInfer: prefetch 끔 ≡ IMPRESS",
    "3c_hyperinfer_output_equals_impress": "3c. HyperInfer: 출력 = 같은 세션의 IMPRESS",
    "3d_hyperinfer_no_read_starts_after_the_stop": "3d. HyperInfer: 멈춤 뒤에 시작된 읽기 없음",
    "3e_hyperinfer_repeat": "3e. HyperInfer: 두 번 실행 동일",
    "4a_fullload_nan_before_copy": "4a. NaN 주입: FullLoad",
    "4b_ours_nan_before_read_and_copy": "4b. NaN 주입: Ours",
    "4c_hyperinfer_nan_before_read_and_copy": "4c. NaN 주입: HyperInfer",
    "5_turn1_tokens_identical_in_the_four_methods": "5. T1 생성 토큰이 네 방법에서 같다",
    "6_slow_tokens_equal_the_existing_records": "6. S-low: 생성 토큰 = 기존 기록 (ReComp·FullLoad 59절, HyperInfer·Ours 60절)",
}


def read_json(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.exists() else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def dist(xs):
    a = np.asarray(xs, dtype=np.float64)
    return {"min": float(a.min()), "p25": float(np.percentile(a, 25)), "p50": float(np.percentile(a, 50)), "mean": float(a.mean()),
            "p75": float(np.percentile(a, 75)), "max": float(a.max()), "n": int(a.size)}


def chain_tag(run):
    name = Path(run).name
    key = Q.setting_of(run)
    return name[len(f"{Q.RUN_PREFIX}{key}_"):]


# -------------------------------------------------------------------- pieces
def arms(rows, methods):
    out = []
    for m in methods:
        s = R1.arm_stats(rows, m)
        s["method"] = LABEL.get(m, m)
        s["arm"] = m
        fu = [r for r in rows if r["method"] == m and r["turn"] > 1]
        s["hook_ms"] = mean([r.get("hook_ms") for r in fu])
        s["peak_gpu_allocated_gib"] = max(r["peak_gpu_allocated_bytes"] for r in rows if r["method"] == m) / 2 ** 30
        out.append(s)
    return out


def pairs(rows, images, which=PAIRS):
    fu = {m: R3.followups(rows, m) for m in {x for p in which for x in p}}
    return [R3.paired(fu[a], fu[b], LABEL[a], LABEL[b], images) for a, b in which]


def hyper(rows, method=HYPER):
    d = R3.hyper_detail(rows, method)
    d.pop("per_layer", None)
    return d


def tokens(commits):
    n = [c["N_image"] for c in commits.values()]
    d = dist(n)
    d["visual_kv_mb_mean"] = d["mean"] * KV_BYTES_PER_TOKEN / 1e6
    d["visual_kv_mb_max"] = d["max"] * KV_BYTES_PER_TOKEN / 1e6
    d["ours_kept_tokens_mean"] = float(np.mean([int(np.ceil(0.25 * x)) for x in n]))
    return d


def stores(commits):
    kinds = sorted({k for c in commits.values() for k in c["stores"]})
    return {k: float(np.mean([c["stores"][k]["bytes"] for c in commits.values()])) for k in kinds}


def writes(run, phase):
    """Device writes of a phase: from the first process start of the phase to its end (a phase that was continued has several starts)."""
    samples = R1.device_writes(run)[1]
    a = [x for x in samples if x["label"] == f"{phase}_start"]
    b = [x for x in samples if x["label"] == f"{phase}_end"]
    if not a or not b:
        return None
    return b[-1]["run_written_bytes"] - a[0]["run_written_bytes"]


def run_writes(run):
    """Device writes of the whole run: at the first sample taken when its main phase was finished (a later driver start samples the
    device-wide counter again, after other runs have written), else at the last sample."""
    samples = R1.device_writes(run)[1]
    if not samples:
        return None
    done = [x for x in samples if x["label"] == "main_finish"]
    return (done[0] if done else samples[-1])["run_written_bytes"]


def restarts(chain_log, setting):
    """Per phase: process starts that ended with an error in the chain driver's log, and how many of them were CUDA out-of-memory."""
    out = {}
    if not chain_log.exists():
        return out
    cur, oom = None, False
    for line in chain_log.read_text(errors="replace").splitlines():
        if line.startswith("=== ") and f" START {setting} " in line and " phase " in line:
            cur, oom = line.split(f" START {setting} ")[1].split(" phase")[0], False
        elif "torch.OutOfMemoryError" in line:
            oom = True
        elif line.startswith("=== ") and f" END {setting} " in line and " phase rc=" in line and cur:
            rc = int(line.rsplit("rc=", 1)[1])
            d = out.setdefault(cur, {"starts": 0, "failed": 0, "cuda_out_of_memory": 0})
            d["starts"] += 1
            if rc != 0:
                d["failed"] += 1
                d["cuda_out_of_memory"] += int(oom)
            cur = None
    return out


def phase_seconds(run, phase):
    starts = sorted((run / phase).glob("start_*.json"))
    done = read_json(run / f"{phase}_complete.json")
    return {"process_starts": len(starts), "when": R3.run_date(run, phase),
            "seconds_per_request": done["seconds_per_request_this_process"] if done else None,
            "requests_last_process": done["requests_this_process"] if done else None}


def reference_counts(commits):
    """S-low: per main method, the requests whose tokens differ from the earlier record (README 59 / 60), from the commits."""
    refs = [c["reference"] for c in commits.values() if c.get("reference")]
    if not refs:
        return None
    out = {}
    for m in Q.MAIN_METHODS:
        per = [r["tokens"][m] for r in refs]
        out[m] = {"reference": per[0]["reference"], "requests": sum(p["requests"] for p in per),
                  "mismatch_count": sum(p["mismatch_count"] for p in per),
                  "mismatch_by_turn": {t: sum(p["mismatch_by_turn"][t] for p in per) for t in ("1", "2", "3")},
                  "images_with_a_mismatch": sum(p["mismatch_count"] > 0 for p in per)}
    return {"methods": out, "images": len(refs), "t1_dialogues_with_other_tokens": sum(r["t1_dialogues_with_other_tokens"] for r in refs),
            "packed_store_same_images": sum(bool(r["packed_sha256_same"] and r["packed_selection_same"]) for r in refs),
            "N_image_same_images": sum(bool(r["N_image_same"]) for r in refs)}


def gate_docs(run):
    return {k: read_json(run / "gates" / f"{k}.json") for k in ("gate", "dev", "admission")}


def gate_lines(run, tests):
    docs = gate_docs(run)
    names = list(GATE_NAMES)
    out = ["| gate | 4장 | DEV 40장 |", "|---|---|---|"]
    for k in names:
        cells = []
        for ph in ("gate", "dev"):
            g = (docs[ph] or {}).get("gates", {}).get(k)
            if g is None:
                cells.append("—")
            else:
                n = g.get("mismatch_count")
                cells.append(f"**{g['status']}**" + (f" (불일치 {n})" if n else ""))
        if set(cells) != {"—"}:
            out.append(f"| {GATE_NAMES[k]} | {cells[0]} | {cells[1]} |")
    t = tests["status"] if tests else "—"
    out.append(f"| 7. 기존 테스트에 새 실패가 없다 (두 환경, 체인 공통) | **{t}** | — |")
    lines = out + [""]
    for ph, lab in (("gate", "4장"), ("dev", "DEV 40장")):
        d = docs[ph]
        if d:
            lines.append(f"- {lab}: **{d['status']}** — {d['images']}장 / {d['dialogues']}대화 / {d['requests']:,}요청"
                         + (f", FAIL: {', '.join(d['failed'])}" if d["failed"] else "") + ".")
            for k in d["failed"]:
                g = d["gates"][k]
                lines.append(f"  - `{k}`: 불일치 {g.get('mismatch_count')}건, 예: `{json.dumps(g.get('mismatches', g.get('examples', []))[:3], ensure_ascii=False)}`")
    if docs["admission"]:
        lines.append(f"- 본실험 진입 판정: **{docs['admission']['status']}** ({docs['admission']['steps']})")
    return lines, docs


def tests_lines(tests):
    if not tests:
        return ["- 기존 테스트: 결과 파일 없음."]
    out = []
    for s in tests["suites"]:
        known = set(s.get("failures_that_existed_before_this_work") or [])
        failed = s.get("failed") or []
        timing = s.get("timing_dependent_existing_test_failed")
        out.append(f"- transformers {s.get('transformers', '?')}: 테스트 {s.get('ran', '?')}개, 실패·오류 {len(failed)}건 — "
                   f"이 작업 전부터 있던 것 {sum(x in known for x in failed)}건, 새 실패 **{len(s.get('new_failures') or [])}건**"
                   + (", 타이밍에 달린 기존 테스트 1건(62절 규칙대로 기록만)" if timing else "") + f" → {s['status']}")
    return out


def hyper_lines(h):
    return [f"- fallback 비율(layer·요청 평균) **{100 * h['fallback_rate']:.1f}%**, fallback layer가 하나라도 있는 요청 "
            f"{100 * h['fallback_requests_share']:.1f}%, 평균 Jaccard **{h['mean_jaccard']:.3f}**, prefetch로 채운 비율(layer 1 이후 사용 집합 중) "
            f"**{100 * h['prefetch_fill']:.1f}%**, hook 시간 **{h['hook_ms']:.1f} ms**/followup.",
            f"- K·V chunk 읽기 비율 {100 * h['kv_chunk_read_ratio']:.1f}%. prefetch로 읽은 양 {h['prefetched_mb']:.2f} MB, 읽고 쓰지 않은 양 "
            f"{h['wasted_mb']:.2f} MB, 주 thread가 동기로 읽은 양 {h['sync_mb']:.2f} MB / followup. probe 읽기 {h['probe_mb']:.2f} MB.",
            f"- hook 안: 선택 계산 {h['select_ms']:.1f} ms, 빠진 KV 동기 읽기 {h['sync_read_ms']:.1f} ms, GPU 적재 {h['gpu_load_ms']:.1f} ms, "
            f"GPU 동기화 대기 {h['sync_wait_ms']:.1f} ms. prefill {h['prefill_ms']:.1f} ms. 멈춤 뒤에 시작된 읽기 {h['late_starts']}건 / 작업 {h['jobs']:,}건."]


def token_line(t):
    return (f"이미지당 visual token 수 N: 최소 {t['min']:,.0f} / p25 {t['p25']:,.0f} / 중앙 {t['p50']:,.0f} / 평균 {t['mean']:,.1f} / p75 {t['p75']:,.0f} / "
            f"최대 {t['max']:,.0f}. 이미지당 Visual KV 평균 {t['visual_kv_mb_mean']:.1f} MB(최대 {t['visual_kv_mb_max']:.1f} MB). "
            f"Ours가 남기는 토큰 평균 {t['ours_kept_tokens_mean']:.1f}개.")


# -------------------------------------------------------------------- pilot
def estimate_main(rows, commits, manifest, run):
    """Main-phase estimate from the DEV 40 images: request time per (method, first / follow-up turn) of the four methods,
    plus the time between requests as (per request) x requests + (per image) x images, fitted over the DEV images."""
    e2e = {}
    for r in rows:
        e2e.setdefault((r["method"], r["turn"] > 1), []).append(r["request_e2e_ms"])
    per_image = {}
    for r in rows:
        per_image.setdefault(r["image_id"], []).append(r["request_e2e_ms"])
    n = np.array([len(per_image[i]) for i in commits], dtype=np.float64)
    gap = np.array([commits[i]["image_seconds"] - sum(per_image[i]) / 1e3 for i in commits], dtype=np.float64)
    per_request, per_img = float(gap.sum() / n.sum()), 0.0
    if len(n) >= 5 and np.ptp(n) > 0:
        a, b = np.polyfit(n, gap, 1)
        if a > 0 and b > 0:
            per_request, per_img = float(a), float(b)
    dialogs = len(manifest["phase_dialogue_ids"]["main"])
    images = len(manifest["phase_images"]["main"])
    requests = manifest["expected_requests"]["main"]
    # ReComp: every turn from pixels; the other three: turn 1 from pixels, two stored follow-ups
    per_dialog = sum(np.mean(e2e[(m, False)]) + 2 * np.mean(e2e[(m, True)]) for m in Q.MAIN_METHODS) / 1e3
    seconds = dialogs * per_dialog + per_request * requests + per_img * images + 180
    store = stores(commits)
    store_bytes = sum(store.values())
    dev_written = writes(run, "dev")
    n_dev = len(rows)
    # the phase also writes one throw-away store set in its warm-up
    other = max(0.0, (dev_written - store_bytes * (len(commits) + 1)) / n_dev) if dev_written is not None else 20e3
    total = store_bytes * (images + 1) + other * requests
    return {"main_requests": requests, "hours": seconds / 3600, "seconds_per_request": seconds / requests,
            "request_seconds_per_dialogue_4_arms": per_dialog, "between_requests_seconds_per_request": per_request,
            "between_requests_seconds_per_image": per_img, "store_bytes_per_image": store_bytes, "store_bytes_by_kind": store,
            "other_written_bytes_per_request": other, "dev_device_written_bytes": dev_written, "device_write_gb": total / 1e9,
            "store_write_gb": store_bytes * images / 1e9, "basis": "DEV 40 images of this run"}


def pilot(run):
    run = Path(run)
    res = ROOT / "results" / run.name
    res.mkdir(parents=True, exist_ok=True)
    config, manifest = read_json(run / "config.json"), read_json(run / "manifest.json")
    setting = config["setting"]
    tag = chain_tag(run)
    tests = read_json(ROOT / "results" / f"{Q.RUN_PREFIX}{tag}" / "gates" / "tests.json")
    rows, commits = R1.load_phase(run, "dev")
    images = manifest["phase_images"]["dev"]
    methods = [RECOMP, FULL, IMPRESS, HYPER, OURS]
    stats = arms(rows, methods)
    ps = pairs(rows, images, [(HYPER, IMPRESS)] + PAIRS)
    h = hyper(rows)
    tok = tokens(commits)
    est = estimate_main(rows, commits, manifest, run)
    glines, gdocs = gate_lines(run, tests)
    prerun = read_json(res / "prerun.json") or {}
    spent = {ph: phase_seconds(run, ph) for ph in ("gate", "dev")}
    written = {ph: writes(run, ph) for ph in ("gate", "dev")}
    doc = {"run": run.name, "setting": setting["label"], "arms": stats, "paired": ps, "hyperinfer": h, "tokens": tok,
           "estimate": est, "gates": {k: (v["status"] if v else None) for k, v in gdocs.items()},
           "reference": reference_counts(commits), "phases": spent, "device_written_bytes": written,
           "peak_gpu_allocated_gib": max(c["peak_gpu_allocated_bytes"] for c in commits.values()) / 2 ** 30,
           "peak_gpu_reserved_gib": max(c["peak_gpu_reserved_bytes"] for c in commits.values()) / 2 ** 30,
           "config_sha256": E.sha(run / "config.json")}
    E.atomic_json(res / "pilot.json", doc, replace=True)
    n_dialogs, n_images = len(manifest["phase_dialogue_ids"]["main"]), len(manifest["phase_images"]["main"])
    L = [f"# Qwen3-VL-8B × MT-GQA, {setting['label']}: gate와 DEV 40장 파일럿 ({run.name})", "",
         f"계약 `docs/qwen3_mtgqa_res1280_contract.md` (SHA-256 `{config['contract_sha256']}`). 설정 {setting['label']}: min_pixels "
         f"{setting['min_pixels']:,} / max_pixels {setting['max_pixels']:,}. 최종 구성(`gpu_copy=\"worker_stream\"`). 측정 보고이며 판정은 없다.", "",
         "## 1. gate 결과", ""] + glines + [""] + tests_lines(tests) + ["",
         f"## 2. DEV 40장 표 ({len(manifest['phase_dialogue_ids']['dev'])}대화 × 3턴; IMPRESS는 gate용으로 여기서만 실행)", "", token_line(tok), ""]
    L += R1.arms_table(stats) + ["", "짝지은 차이 (같은 (대화, 턴), 이미지 단위 bootstrap 10,000회, seed 1234):", ""] + R1.paired_table(ps) + ["",
         "HyperInfer (followup 요청 평균):", ""] + hyper_lines(h) + ["",
         f"- GPU 메모리 최대 할당 {doc['peak_gpu_allocated_gib']:.2f} GiB, 최대 예약 {doc['peak_gpu_reserved_gib']:.2f} GiB (gate용 arm 포함).", ""]
    ref = doc["reference"]
    if ref:
        L += ["기존 기록과의 대조 (DEV 40장, 네 방법의 T1–T3 모든 요청):", ""]
        L += [f"- {LABEL[m]} ({v['reference']}): 불일치 {v['mismatch_count']} / {v['requests']:,}요청" for m, v in ref["methods"].items()]
        L += [f"- packed store가 59절 실행의 store와 같은 이미지(파일 SHA-256, 선택 토큰): {ref['packed_store_same_images']} / {ref['images']}장.", ""]
    L += ["## 3. 본실험 예상", "",
          f"- 요청 수 {est['main_requests']:,} ({n_images}장 / {n_dialogs:,}대화 × 3턴 × 4 arm).",
          f"- 예상 소요 시간: **약 {est['hours']:.1f}시간** (요청당 {est['seconds_per_request']:.3f} s; 대화 하나의 네 arm 요청 합 "
          f"{est['request_seconds_per_dialogue_4_arms']:.2f} s + 요청 사이 작업 요청당 {est['between_requests_seconds_per_request']:.3f} s, "
          f"이미지당 {est['between_requests_seconds_per_image']:.1f} s; DEV 40장 실측 기준).",
          f"- 예상 장치 쓰기량: **약 {est['device_write_gb']:.1f} GB** (store 3종 이미지당 {est['store_bytes_per_image'] / 1e6:.1f} MB × {n_images}장 = "
          f"{est['store_write_gb']:.1f} GB + 기록·상태 파일 등 요청당 {est['other_written_bytes_per_request'] / 1e3:.1f} kB; 커널의 장치 전체 쓰기 "
          "카운터 기준이라 다른 프로세스의 쓰기도 포함).",
          f"- 지금까지: gate 4장 {spent['gate']['when']}, DEV 40장 {spent['dev']['when']}; 장치 쓰기 gate "
          f"{f((written['gate'] or 0) / 1e9, 1)} GB, DEV {f((written['dev'] or 0) / 1e9, 1)} GB. 실행 전 예상(측정 없이): 이 설정 전체 "
          f"{f(prerun.get('expected_hours'), 1)}시간, {f(prerun.get('expected_device_write_gb'), 0)} GB.", ""]
    (res / "pilot_report.md").write_text("\n".join(L) + "\n")
    E.STATUS.update(run, expected_main_hours=round(est["hours"], 2), expected_main_ssd_write_gb=round(est["device_write_gb"], 1),
                    pilot_report=str((res / "pilot_report.md").relative_to(ROOT)))
    E.STATUS.update(f"{Q.RUN_PREFIX}{tag}", **{f"main_estimate_{setting['key']}": {"hours": round(est["hours"], 2),
                                                                                   "device_write_gb": round(est["device_write_gb"], 1)}})
    print(json.dumps({"pilot_report": str(res / "pilot_report.md"), "estimate": est}, indent=1))


# -------------------------------------------------------------------- final
def setting_block(key, tag, tests):
    run = ROOT / "runs" / f"{Q.RUN_PREFIX}{key}_{tag}"
    label = Q.SETTINGS[key]["label"]
    out = {"key": key, "label": label, "run": str(run.relative_to(ROOT)), "state": "not_started", "min_pixels": Q.SETTINGS[key]["min_pixels"],
           "max_pixels": Q.SETTINGS[key]["max_pixels"]}
    if not (run / "config.json").exists():
        return out, None
    config, manifest = read_json(run / "config.json"), read_json(run / "manifest.json")
    out.update(contract_sha256=config["contract_sha256"], config_sha256=E.sha(run / "config.json"))
    lines, docs = gate_lines(run, tests)
    out["gates"] = {k: ({"status": v["status"], "failed": v.get("failed", [])} if v else None) for k, v in docs.items()}
    out["gate_lines"] = lines
    out["phases"] = {ph: phase_seconds(run, ph) for ph in Q.PHASES if (run / ph).exists()}
    out["restarts"] = restarts(ROOT / "results" / f"{Q.RUN_PREFIX}{tag}" / "driver.log", key)
    out["device_written_bytes"] = {ph: writes(run, ph) for ph in Q.PHASES}
    out["device_written_bytes_run"] = run_writes(run)
    out["prerun"] = read_json(ROOT / "results" / run.name / "prerun.json")
    pil = read_json(ROOT / "results" / run.name / "pilot.json")
    out["pilot_estimate"] = pil["estimate"] if pil else None
    failed = [k for k, v in docs.items() if v and v["status"] != "PASS"]
    if (run / "dev_complete.json").exists():
        rows, commits = R1.load_phase(run, "dev")
        out["dev"] = {"arms": arms(rows, [RECOMP, FULL, IMPRESS, HYPER, OURS]), "tokens": tokens(commits), "hyperinfer": hyper(rows),
                      "paired": pairs(rows, manifest["phase_images"]["dev"], [(HYPER, IMPRESS)] + PAIRS),
                      "reference": reference_counts(commits), "images": len(commits)}
    if failed:
        out["state"] = "gate_fail"
        return out, None
    if not (run / "main_complete.json").exists():
        done = len(list((run / "main" / "images").glob("*/COMMITTED.json"))) if (run / "main").exists() else 0
        out["state"] = "main_incomplete" if done else ("admitted" if docs["admission"] else "gate_in_progress")
        out["main_images_committed"] = done
        return out, None
    rows, commits = R1.load_phase(run, "main")
    images = manifest["phase_images"]["main"]
    if len(rows) != manifest["expected_requests"]["main"] or sorted(commits) != sorted(images):
        raise RuntimeError(f"{label}: the main rows differ from the manifest")
    out.update(state="complete", images=len(commits), dialogues=len(manifest["phase_dialogue_ids"]["main"]), requests=len(rows),
               arms=arms(rows, Q.MAIN_METHODS), paired=pairs(rows, images), hyperinfer=hyper(rows), ours=R3.ours_detail(rows, OURS),
               fullload=R3.full_detail(rows, FULL), tokens=tokens(commits), stores=stores(commits), reference=reference_counts(commits),
               t1_identical_images=sum(bool(c["t1_tokens_identical_main_methods"]) for c in commits.values()),
               peak_gpu_allocated_gib=max(c["peak_gpu_allocated_bytes"] for c in commits.values()) / 2 ** 30,
               peak_gpu_reserved_gib=max(c["peak_gpu_reserved_bytes"] for c in commits.values()) / 2 ** 30,
               image_seconds_total=sum(c["image_seconds"] for c in commits.values()))
    return out, rows


def llava_reference():
    """README 62's DEV 40 values of the worker_stream arms (no ReComp arm there) + the visual-token counts of those runs."""
    rep = read_json(LLAVA_REPORT)
    out = []
    for key, name, sub, arm_of in LLAVA:
        m = rep["models"][key]
        at = m["arms_table"]
        n = []
        for cp in sorted((ROOT / m["run"] / sub / "dev" / "images").glob("*/COMMITTED.json")):
            raw = sorted(cp.parent.glob("**/raw.jsonl.gz"))
            if raw:
                n.append(E.read_jsonl(raw[0])[0].get("N_content"))
        n = [x for x in n if x is not None]
        out.append({"model": name, "run": m["run"], "images": m["images"], "tokens": dist(n) if n else None,
                    "visual_kv_mb": at[arm_of[FULL]]["bytes"] / 1e6,
                    "arms": {a: {"em": at[k]["em"], "ttft_mean_ms": at[k]["mean"], "ttft_p50_ms": at[k]["p50"], "ttft_p95_ms": at[k]["p95"],
                                 "ssd_mb": at[k]["bytes"] / 1e6, "read_calls": at[k]["calls"], "hook_ms": at[k]["hook"]} for a, k in arm_of.items()}})
    return out


def ratio(a, b):
    return None if a is None or b is None else a / b


def summary_table(cols):
    """cols: [(header, {"tokens", "kv_mb", "em": {m: v}, "ttft": {m: v}, "unit"})]"""
    def row(name, fn):
        return f"| {name} | " + " | ".join(fn(c) for _, c in cols) + " |"
    out = ["| 항목 | " + " | ".join(h for h, _ in cols) + " |", "|---|" + "---|" * len(cols)]
    out.append(row("측정 단위", lambda c: c["unit"]))
    out.append(row("이미지당 visual token 수 (평균, 최소–최대)", lambda c: c["tokens"]))
    out.append(row("이미지당 Visual KV 크기 (MB)", lambda c: f(c["kv_mb"], 1)))
    for m in Q.MAIN_METHODS:
        out.append(row(f"{LABEL[m]} followup EM", lambda c, m=m: f(c["em"].get(m))))
    for m in Q.MAIN_METHODS:
        out.append(row(f"{LABEL[m]} TTFT 평균 (ms)", lambda c, m=m: f(c["ttft"].get(m), 1)))
    for a, b in RATIOS:
        out.append(row(f"TTFT 비율 {LABEL[a]} / {LABEL[b]}", lambda c, a=a, b=b: f(ratio(c["ttft"].get(a), c["ttft"].get(b)), 3)))
    return out


def column(stats, tok, unit):
    return {"unit": unit, "tokens": f"{tok['mean']:,.1f} ({tok['min']:,.0f}–{tok['max']:,.0f})", "kv_mb": tok["visual_kv_mb_mean"],
            "em": {s["arm"]: s["em_followup"] for s in stats}, "ttft": {s["arm"]: s["ttft_mean_ms"] for s in stats}}


def final(tag):
    res = ROOT / "results" / f"{Q.RUN_PREFIX}{tag}"
    res.mkdir(parents=True, exist_ok=True)
    tests = read_json(res / "gates" / "tests.json")
    blocks = [setting_block(key, tag, tests)[0] for key in Q.SETTINGS]
    llava = llava_reference()
    done = [b for b in blocks if b["state"] == "complete"]
    stage0 = read_json(Q.STAGE0)

    prev = {b["key"]: b for b in (read_json(PREV_REPORT) or {}).get("settings", []) if b.get("state") == "complete"}

    def with_prev(mine, pick, unit):
        """S-low (README 64), this run's S-1280, S-high (README 64): in the order of the visual-token count."""
        cols = []
        if "slow" in prev:
            cols.append(("Qwen3-VL-8B S-low (64절)", pick(prev["slow"], unit + ", 12-10")))
        cols += mine
        if "shigh" in prev:
            cols.append(("Qwen3-VL-8B S-high (64절)", pick(prev["shigh"], unit + ", 12-10")))
        return cols

    main_cols = [(f"**Qwen3-VL-8B {b['label']} (이번 실행)**", column(b["arms"], b["tokens"], f"본실험 {b['images']}장")) for b in done]
    if main_cols:
        main_cols = with_prev(main_cols, lambda b, u: column(b["arms"], b["tokens"], u), "본실험 398장")
    dev_cols = [(f"**Qwen3-VL-8B {b['label']} (이번 실행)**", column(b["dev"]["arms"], b["dev"]["tokens"], f"DEV {b['dev']['images']}장"))
                for b in blocks if b.get("dev")]
    if dev_cols:
        dev_cols = with_prev(dev_cols, lambda b, u: column(b["dev"]["arms"], b["dev"]["tokens"], u), "DEV 40장")
    for m in llava:
        t = m["tokens"]
        dev_cols.append((f"{m['model']} (62절)", {
            "unit": f"DEV {m['images']}장", "tokens": f"{t['mean']:,.1f} ({t['min']:,.0f}–{t['max']:,.0f})" if t else "—", "kv_mb": m["visual_kv_mb"],
            "em": {a: v["em"] for a, v in m["arms"].items()}, "ttft": {a: v["ttft_mean_ms"] for a, v in m["arms"].items()}}))

    L = [f"# Qwen3-VL-8B × MT-GQA 본실험: 1,280 토큰 해상도 설정(S-1280), 최종 구성 ({tag})", "",
         "계약 `docs/qwen3_mtgqa_res1280_contract.md`"
         + (f" (SHA-256 `{blocks[0]['contract_sha256']}`)" if blocks[0].get("contract_sha256") else "") + ". 모델 `Qwen/Qwen3-VL-8B-Instruct` "
         "revision `0c351dd0…`, NF4 / eager attention, transformers 4.57.6, RTX 4090. greedy, 생성 상한 16, seed 1234, 요청 전 page cache drop, "
         "T1은 모든 방법이 픽셀부터, T2–T3는 자기 방법의 생성 이력. 방법은 모두 최종 구성(`gpu_copy=\"worker_stream\"`): FullLoad는 layer 순서 "
         "비동기 읽기 + worker 복사, HyperInfer는 논문 GQA 규칙(KV head 0·1·2) + prefetch분 worker 복사, Ours는 균등 25%·원래 순서·layer 순서 "
         "비동기 읽기 + worker 복사. **측정 보고이며 판정은 두지 않는다.**", "",
         "## 1. 설정", "",
         "| 설정 | min_pixels / max_pixels | 이미지당 visual token (398장: 최소 / p25 / 중앙 / 평균 / p75 / 최대) | 이미지당 Visual KV (평균) | 상태 |",
         "|---|---|---|---|---|"]
    state_ko = {"complete": "본실험 완료", "gate_fail": "gate FAIL — 본실험 시작하지 않음", "main_incomplete": "본실험 진행 중(미완)",
                "admitted": "gate PASS, 본실험 시작 전", "gate_in_progress": "gate 진행 중", "not_started": "시작하지 않음"}
    for b in blocks:
        s0 = stage0["s_low" if b["key"] == "slow" else "chosen"]
        n = s0["N"]
        L.append(f"| {b['label']} | {b['min_pixels']:,} / {b['max_pixels']:,} | {n['min']:,.0f} / {n['p25']:,.0f} / {n['p50']:,.0f} / {n['mean']:,.1f} / "
                 f"{n['p75']:,.0f} / {n['max']:,.0f} | {s0['visual_kv_bytes']['mean'] / 1e6:.1f} MB | {state_ko[b['state']]} |")
    L += ["", "- S-1280의 픽셀 값은 탐색하지 않고 정해진 값이다: `min_pixels = max_pixels = 1,280 × 32 × 32 = 1,310,720`. Qwen3-VL 공식 README가 "
          "권하는 이미지당 visual token 범위(256–1,280)의 상한이고, Qwen2.5-VL을 1,280 토큰으로 고정해 비교한 선례와 같은 예산이다. 0단계"
          f"(`scripts/297`, `{Q.STAGE0.parent.relative_to(ROOT)}/stage0.json`)에서 398장의 토큰 수와 GPU 메모리를 확인했다. MT-GQA 이미지는 "
          "모두 그보다 작아 확대되고, 가로·세로가 32의 배수로 올림되어 토큰 수가 1,280보다 조금 많다.", ""]

    L += ["## 2. 세 설정 요약 (S-low · S-1280 · S-high)", "", "S-low와 S-high 열은 64절 실행(2026-12-10, `results/qwen3_mtgqa_res_20261210T033151Z`)의 값이고 S-1280 열만 이번 실행이다. **날짜가 다른 실행을 나란히 놓은 것이다.**", ""]
    if main_cols:
        L += ["본실험(398장 / 4,061대화, followup 8,122요청):", ""] + summary_table(main_cols) + [""]
    else:
        L += ["본실험을 마친 설정이 없다.", ""]
    if dev_cols:
        L += ["같은 DEV 40장(378대화, followup 756요청)에서, 참고로 LLaVA 두 모델의 62절 값(worker_stream arm; 62절에는 ReComp arm이 없다)과 함께:", ""]
        L += summary_table(dev_cols) + ["",
              "- LLaVA의 Visual KV 크기는 FullLoad가 followup 한 번에 읽은 바이트(FP16 store), Qwen3의 값은 토큰당 147,456 B(36 layer, BF16) × 평균 토큰 수다.",
              "- LLaVA-NeXT의 토큰 수는 62절 DEV 40장 실행 기록의 이미지별 content token 수다(anyres라 이미지마다 다르다).", ""]

    arm_rows, pair_rows = [], []
    for i, b in enumerate(blocks):
        L += [f"## {3 + i}. {b['label']} (min_pixels {b['min_pixels']:,} / max_pixels {b['max_pixels']:,})", ""]
        if b["state"] == "not_started":
            L += ["이 설정은 시작하지 않았다.", ""]
            continue
        L += [f"실행 `{b['run']}` — 상태: **{state_ko[b['state']]}**.", ""]
        if b["state"] == "complete":
            L += [token_line(b["tokens"]), "",
                  f"본실험 {b['images']}장 / {b['dialogues']:,}대화 × 3턴 × 4 arm = {b['requests']:,}요청 ({b['phases']['main']['when']}, "
                  f"프로세스 시작 {b['phases']['main']['process_starts']}회):", ""]
            L += R1.arms_table(b["arms"]) + ["", "짝지은 차이 (같은 (대화, 턴)의 두 요청, 이미지 단위 bootstrap 10,000회, seed 1234, 95% CI):", ""]
            L += R1.paired_table(b["paired"]) + ["", "HyperInfer (followup 요청 평균):", ""] + hyper_lines(b["hyperinfer"]) + [""]
            o, fl = b["ours"], b["fullload"]
            L += [f"- Ours: 읽기 {o['read_calls']:.0f}회 / {o['ssd_mb']:.2f} MB, hook {o['hook_ms']:.1f} ms, prefill {o['prefill_ms']:.1f} ms. "
                  f"FullLoad: 읽기 {fl['read_calls']:.0f}회 / {fl['ssd_mb']:.2f} MB, hook {fl['hook_ms']:.1f} ms, prefill {fl['prefill_ms']:.1f} ms.",
                  f"- T1 생성 토큰이 네 방법에서 같은 이미지: {b['t1_identical_images']} / {b['images']}장.",
                  f"- GPU 메모리 최대 할당 {b['peak_gpu_allocated_gib']:.2f} GiB, 최대 예약 {b['peak_gpu_reserved_gib']:.2f} GiB.", ""]
            if b["reference"]:
                r = b["reference"]
                L += ["기존 기록과의 생성 토큰 대조 (본실험 398장, T1–T3 모든 요청; 본실험은 불일치로 멈추지 않고 수만 센다):", "",
                      "| 방법 | 기준 기록 | 요청 수 | 불일치 | T1 / T2 / T3 | 불일치가 있는 이미지 |", "|---|---|---|---|---|---|"]
                for m, v in r["methods"].items():
                    t = v["mismatch_by_turn"]
                    L.append(f"| {LABEL[m]} | {v['reference']} | {v['requests']:,} | **{v['mismatch_count']}** | {t['1']} / {t['2']} / {t['3']} | "
                             f"{v['images_with_a_mismatch']} |")
                L += ["", f"- packed store가 59절 실행의 store와 같은 이미지(파일 SHA-256, 선택 토큰): {r['packed_store_same_images']} / {r['images']}장. "
                      f"visual token 수가 같은 이미지: {r['N_image_same_images']} / {r['images']}장.", ""]
            for s in b["arms"]:
                arm_rows.append({"setting": b["label"], "phase": "main", **{k: v for k, v in s.items()}})
            for p in b["paired"]:
                pair_rows.append({"setting": b["label"], "phase": "main", **p})
        if b.get("dev"):
            d = b["dev"]
            L += [f"DEV {d['images']}장 (gate용 실행; IMPRESS는 여기서만):", ""] + R1.arms_table(d["arms"]) + [""]
            for s in d["arms"]:
                arm_rows.append({"setting": b["label"], "phase": "dev", **{k: v for k, v in s.items()}})
            for p in d["paired"]:
                pair_rows.append({"setting": b["label"], "phase": "dev", **p})
        L += ["gate:", ""] + b["gate_lines"] + [""]
        w, ph = b["device_written_bytes"], b["phases"]
        pre, est = b.get("prerun") or {}, b.get("pilot_estimate") or {}
        L += ["실행 기록:", ""]
        for name, lab in (("gate", "gate 4장"), ("dev", "DEV 40장"), ("main", "본실험")):
            if name in ph:
                L.append(f"- {lab}: {ph[name]['when']}, 장치 쓰기 {f(w[name] / 1e9, 1) if w.get(name) is not None else '—'} GB"
                         + (f", 요청당 {ph[name]['seconds_per_request']:.3f} s" if ph[name]["seconds_per_request"] else "") + ".")
        failed = {k: v for k, v in (b.get("restarts") or {}).items() if v["failed"]}
        if failed:
            names = {"gate": "gate 4장", "dev": "DEV 40장", "main": "본실험"}
            L.append("- 프로세스가 도중에 끝나 이어서 실행한 횟수: "
                     + ", ".join(f"{names[k]} {v['failed']}회(CUDA out of memory {v['cuda_out_of_memory']}회)" for k, v in failed.items())
                     + ". 그때 진행 중이던 이미지의 요청은 commit 전이라 "
                       "버려지고, 새 프로세스가 warm-up 뒤 그 이미지를 처음부터 다시 쟀다(표의 값은 commit된 이미지의 것만이다). 코드와 실행 조건은 "
                       "바꾸지 않았다. 위 요청당 시간은 마지막 프로세스의 값이고, 장치 쓰기에는 다시 쓴 store와 warm-up store가 들어 있다.")
        L.append(f"- 이 설정 전체 장치 쓰기(첫 표본부터): {f((b['device_written_bytes_run'] or 0) / 1e9, 1)} GB. 실행 전 예상 "
                 f"{f(pre.get('expected_hours'), 1)}시간 / {f(pre.get('expected_device_write_gb'), 0)} GB"
                 + (f"; DEV 기준 본실험 예상 {est['hours']:.1f}시간 / {est['device_write_gb']:.0f} GB." if est else "."))
        L.append("")

    L += [f"## {3 + len(blocks)}. 기존 테스트", ""] + tests_lines(tests) + [""]
    (res / "report.md").write_text("\n".join(L) + "\n")

    def dump(path, rows):
        keys = []
        for r in rows:
            keys += [k for k in r if k not in keys]
        with open(path, "w", newline="") as fh:
            w_ = csv.DictWriter(fh, fieldnames=keys)
            w_.writeheader()
            w_.writerows(rows)
    for m in llava:
        for a, v in m["arms"].items():
            arm_rows.append({"setting": f"{m['model']} (README 62)", "phase": "dev", "method": LABEL[a], "arm": a, "images": m["images"],
                             "em_followup": v["em"], "ttft_mean_ms": v["ttft_mean_ms"], "ttft_p50_ms": v["ttft_p50_ms"],
                             "ttft_p95_ms": v["ttft_p95_ms"], "ssd_mb_per_followup": v["ssd_mb"], "read_calls_per_followup": v["read_calls"],
                             "hook_ms": v["hook_ms"]})
    dump(res / "arms.csv", arm_rows)
    dump(res / "paired.csv", pair_rows)
    E.atomic_json(res / "report.json", {"tag": tag, "settings": [{k: v for k, v in b.items() if k != "gate_lines"} for b in blocks],
                                        "llava_reference": llava, "readme64_report": str(PREV_REPORT.relative_to(ROOT)), "tests": tests["status"] if tests else None,
                                        "bootstrap": {"resamples": R3.BOOT, "seed": R3.SEED, "unit": "image"}, "written_at_utc": E.utc()},
                  replace=True)
    print(json.dumps({"report": str(res / "report.md"), "settings": {b["label"]: b["state"] for b in blocks}}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pilot")
    p.add_argument("--run", required=True)
    fin = sub.add_parser("final")
    fin.add_argument("--chain", required=True)
    a = ap.parse_args()
    if a.cmd == "pilot":
        pilot((ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve())
    else:
        final(a.chain)


if __name__ == "__main__":
    main()
