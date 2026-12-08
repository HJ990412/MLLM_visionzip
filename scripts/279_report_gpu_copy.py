#!/usr/bin/env python3
"""Report of the gpu_copy comparison (docs/gpu_copy_contract.md, section 7).

  --chain <TAG>                       results/gpu_copy_mtgqa_<TAG>/{report.md, report.json, arms.csv}
  [--phase dev|gate]                  the phase the tables are made from (default dev)
  [--runs next=<run> l15=<run> ...]   other run directories than runs/gpu_copy_mtgqa_<model>_<TAG> (rehearsals)

The label of a model ("유지" / "변함") is the rule fixed in the contract; the report gives no verdict.
Nothing here loads a model or touches the GPU.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

import gpu_copy_common as C  # noqa: E402

MAIN, WS = C.MAIN, C.WS
CONTRACT = ROOT / "docs/gpu_copy_contract.md"
ORDER = ("qwen3", "l15", "next")                      # the order the chain measures them in
NAME = C.METHOD_LABEL
RULE = {MAIN: "main_thread", WS: "worker_stream"}
README_OF = {"next": "52절", "l15": "53절", "qwen3": "60절"}


def utc(t=None):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t))


def ms(x, d=1):
    return "—" if x is None else f"{x:.{d}f}"


def pc(x, d=1):
    return "—" if x is None else f"{100 * x:+.{d}f}%"


def ci(v, scale=1.0, d=1, unit=""):
    return "—" if not v else f"[{scale * v[0]:+.{d}f}, {scale * v[1]:+.{d}f}]{unit}"


def mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def table(head, rows, align=None):
    align = align or ["---"] + ["---:"] * (len(head) - 1)
    return ["| " + " | ".join(head) + " |", "|" + "|".join(align) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows] + [""]


def contract_section(number):
    """The text of one numbered section of the contract (without its heading)."""
    text = CONTRACT.read_text()
    start = text.index(f"\n## {number}. ")
    start = text.index("\n", start + 1) + 1
    end = text.find("\n## ", start)
    return text[start:end if end >= 0 else None].strip()


# ---------------------------------------------------------------- per arm
def arm_row(recs, arm):
    f = C.followups(recs, arm)
    s = C.summary([r["ttft"] for r in f])
    return dict(s, arm=arm, em=100 * mean([r["em"] for r in f]), bytes=mean([r["bytes"] for r in f]), calls=mean([r["calls"] for r in f]),
                hook=mean([r["hook_ms"] for r in f]), blocked=mean([r["blocked_ms"] for r in f]),
                peak_alloc_max=max((r["peak_alloc"] or 0) for r in f), peak_alloc_mean=mean([r["peak_alloc"] for r in f]),
                peak_reserved_max=max((r["peak_reserved"] or 0) for r in f),
                worker_upload_ms=mean([(r["gpu"] or {}).get("worker_upload_call_ms") for r in f]),
                event_wait_ms=mean([(r["gpu"] or {}).get("event_wait_ms") for r in f]),
                uploads=mean([(r["gpu"] or {}).get("uploads") for r in f]),
                events_ready=(sum((r["gpu"] or {}).get("events_done_on_arrival", 0) for r in f),
                              sum((r["gpu"] or {}).get("event_waits", 0) for r in f)))


def hyper_row(recs, arm):
    f = C.followups(recs, arm)
    h = [r["hyper"] for r in f]
    g = [r["gpu"] or {} for r in f]
    wait = [x["probe_wait_ms"] + x["inflight_wait_ms"] for x in h]
    event = [y.get("event_wait_ms", 0.0) for y in g]
    used, hit = sum(x["used_tokens_after_layer0"] for x in h), sum(x["hit_tokens"] for x in h)
    return {"arm": arm, "ttft": mean([r["ttft"] for r in f]), "hook": mean([r["hook_ms"] for r in f]),
            "wait": mean(wait), "probe_wait": mean([x["probe_wait_ms"] for x in h]), "inflight_wait": mean([x["inflight_wait_ms"] for x in h]),
            "event_wait": mean(event), "wait_with_event": mean([a + b for a, b in zip(wait, event)]),
            "fill": hit / used if used else None, "prefetched_bytes": mean([x["prefetched_bytes"] for x in h]),
            "wasted_bytes": mean([x["wasted_bytes"] for x in h]), "sync_bytes": mean([x["sync_bytes"] for x in h]),
            "sync_read_ms": mean([x["sync_read_ms"] for x in h]), "gpu_load_ms": mean([x["gpu_load_ms"] for x in h]),
            "probe_sync_ms": mean([x["probe_sync_ms"] for x in h]), "select_ms": mean([x["select_ms"] for x in h]),
            "fallback_layers": mean([x["fallback_layers"] for x in h]), "layers": h[0]["layers"],
            "read_bytes": mean([r["bytes"] for r in f]), "read_calls": mean([r["calls"] for r in f]),
            "worker_upload_ms": mean([y.get("worker_upload_call_ms") for y in g])}


def label_of(recs, main_arms, ws_arms):
    """The contract's label rule on any pair of arm sets (family -> arm)."""
    roles = {f: {MAIN: main_arms[f], WS: ws_arms[f]} for f in C.FAMILIES}
    return C.label(recs, roles)


def ratio_rows(lab):
    rows = []
    for r in lab["ratios"]:
        rows.append([r["name"], f"{r['main_thread']:.3f}", f"{r['worker_stream']:.3f}", pc(r["change"]), ci(r["ci95"], 100, 1, "%"),
                     "이내" if r["within"] else "**벗어남**"])
    return rows


def order_text(lab, rule):
    return " < ".join(NAME[f] for f in lab["order"][rule])


# ------------------------------------------------------------------ a model
def model_block(model, run, phase, out):
    """-> (markdown lines, json)."""
    L, J = [], {"model": model, "run": str(run.relative_to(ROOT)) if run.is_relative_to(ROOT) else str(run), "phase": phase}
    L += [f"## {C.LABEL[model]} × MT-GQA", ""]
    if not (run / "config.json").exists():
        L += ["이 모델은 시작되지 않았다(앞 단계에서 멈춤).", ""]
        J["state"] = "not_started"
        return L, J
    gates = {p: json.loads((run / "gates" / f"{p}.json").read_text()) for p in ("gate", "dev") if (run / "gates" / f"{p}.json").exists()}
    J["gates"] = {p: {"status": g["status"], "failed": g["failed"]} for p, g in gates.items()}
    if not C.phase_complete(run, phase):
        L += [f"`{phase}` 단계가 끝나지 않았다. gate 결과: " + (", ".join(f"{p} {g['status']}" for p, g in gates.items()) or "없음") + ".", ""]
        L += gate_lines(gates)
        J["state"] = "incomplete"
        return L, J
    config = C.load_config(run)
    recs, commits = C.load_phase(run, phase)
    roles, specs = C.roles_of(run, config), C.specs_of(run, config)
    dialogs = sorted({k[1] for k in recs})
    at = [r["at"] for r in recs.values() if r["at"]]
    J.update(state="complete", images=len(commits), dialogues=len(dialogs), requests=len(recs), arms=len(specs),
             measured_utc=[utc(min(at)), utc(max(at))] if at else None)
    L += [f"실행 `{run.name}`, {phase} 단계: 이미지 {len(commits)}장, 대화 {len(dialogs)}개, arm {len(specs)}개, 요청 {len(recs):,}건"
          + (f" ({utc(min(at))} – {utc(max(at))})" if at else "") + f". 조건은 README {README_OF[model]}의 본실험과 같다. "
          "수치는 followup(T2–T3) 요청의 TTFT(ms)이다.", ""]

    rows = {arm: arm_row(recs, arm) for arm in specs}
    for arm, r in rows.items():
        out["csv"].append([model, arm, specs[arm]["family"], specs[arm]["gpu_copy"], specs[arm].get("role"), r["n"], r["mean"], r["p50"], r["p95"],
                           r["em"], r["bytes"], r["calls"], r["hook"], r["blocked"], r["peak_alloc_max"], r["peak_reserved_max"]])
    J["arms_table"] = rows

    # ---- method x copy rule
    L += ["### 방법 × 복사 방식", ""]
    body, diffs = [], {}
    for fam in C.FAMILIES:
        a, b = rows[roles[fam][MAIN]], rows[roles[fam][WS]]
        d = C.boot_diff(recs, roles[fam][MAIN], roles[fam][WS])
        diffs[fam] = d
        body.append([NAME[fam], ms(a["mean"]), ms(a["p50"]), ms(a["p95"]), ms(b["mean"]), ms(b["p50"]), ms(b["p95"]),
                     f"{d['diff']:+.1f}", ci(d["ci95"]), pc(d["relative"]), f"{a['em']:.2f} / {b['em']:.2f}"])
    L += table(["방법", "main 평균", "p50", "p95", "worker 평균", "p50", "p95", "차이 (ms)", "95% CI", "차이 (%)", "EM main / worker"], body)
    L += ["차이 = worker_stream − main_thread (followup 요청 평균). CI는 이미지 단위 bootstrap(10,000회, seed 1234).", ""]
    J["difference"] = diffs

    noise, body = {}, []
    pairs = [(fam, WS, roles[fam][WS], roles[fam]["repeat"]) for fam in C.FAMILIES] + [("hyperinfer", MAIN, roles["hyperinfer"][MAIN], roles["hyperinfer"]["main_repeat"])]
    for fam, rule, a, b in pairs:
        d = C.boot_diff(recs, a, b)
        noise[f"{fam}:{rule}"] = d
        body.append([f"{NAME[fam]}, {RULE[rule]}", ms(d["mean_a"]), ms(d["mean_b"]), f"{d['diff']:+.1f}", ci(d["ci95"]), pc(d["relative"])])
    i = roles["impress"]
    d = C.boot_diff(recs, i[MAIN], i[WS])
    noise["impress:same_code"] = d
    body.append(["IMPRESS (두 arm이 같은 코드)", ms(d["mean_a"]), ms(d["mean_b"]), f"{d['diff']:+.1f}", ci(d["ci95"]), pc(d["relative"])])
    L += ["같은 코드를 두 번 잰 arm 사이의 차이(잡음의 크기):", ""]
    L += table(["같은 코드 두 번", "첫 번째", "두 번째", "차이 (ms)", "95% CI", "차이 (%)"], body)
    J["same_code_repeat"] = noise

    # ---- ratios and the label
    lab = C.label(recs, roles)
    J["label"] = lab
    out["labels"][model] = lab
    L += ["### 방법 간 TTFT 비율", ""]
    L += table(["비율", "main_thread", "worker_stream", "변화율", "95% CI", "±5%"], ratio_rows(lab))
    L += [f"- 평균 순서(작은 것부터): main_thread {order_text(lab, MAIN)} / worker_stream {order_text(lab, WS)} → "
          + ("같음" if lab["order_same"] else "**다름**") + ".",
          f"- **표시(미리 정한 기준): {lab['label']}** — 세 비율의 변화율이 모두 ±5% 이내이고 순서가 같으면 \"유지\", 아니면 \"변함\". 판정이 아니다.", ""]

    # ---- where the time goes
    L += ["### FullLoad · Ours: 요청 thread가 본 시간", ""]
    body = []
    for fam in ("fullload", "ours"):
        for rule in (MAIN, WS):
            r = rows[roles[fam][rule]]
            ready, waits = r["events_ready"]
            body.append([f"{NAME[fam]}, {RULE[rule]}", ms(r["mean"]), ms(r["hook"]), ms(r["blocked"]), ms(r["worker_upload_ms"], 2),
                         ms(r["event_wait_ms"], 2), f"{ready:,} / {waits:,}" if waits else "—"])
    L += table(["arm", "TTFT", "hook 시간", "worker 대기(읽기)", "worker의 upload 호출", "event 대기", "도착 때 끝난 event"], body)
    L += ["hook 시간 = layer 앞 hook 안에서 보낸 시간의 합(대기 + cache 쓰기). worker 대기 = 요청 thread가 worker의 결과를 기다린 시간. "
          "upload 호출 = worker가 복사를 stream에 올리는 호출에 쓴 시간(요청당 합). event 대기 = 요청 thread가 복사 완료 event를 기다린 시간.", ""]

    L += ["### HyperInfer: prefetch 대기, hook 시간, prefetch로 채운 비율", ""]
    hy = {rule: hyper_row(recs, roles["hyperinfer"][rule]) for rule in (MAIN, WS)}
    hy["main_repeat"] = hyper_row(recs, roles["hyperinfer"]["main_repeat"])
    hy["ws_repeat"] = hyper_row(recs, roles["hyperinfer"]["repeat"])
    J["hyperinfer"] = hy
    cols = [("main_thread", hy[MAIN]), ("worker_stream", hy[WS]), ("main_thread 두 번째", hy["main_repeat"]), ("worker_stream 두 번째", hy["ws_repeat"])]
    items = [("followup TTFT (ms)", lambda h: ms(h["ttft"])),
             ("hook 시간 (ms)", lambda h: ms(h["hook"])),
             ("prefetch 대기 (ms) = probe key 대기 + 진행 중 읽기 마무리 대기", lambda h: ms(h["wait"], 2)),
             ("　probe key 대기", lambda h: ms(h["probe_wait"], 2)),
             ("　진행 중 읽기 마무리 대기", lambda h: ms(h["inflight_wait"], 2)),
             ("upload event 대기 (ms)", lambda h: ms(h["event_wait"], 2)),
             ("prefetch 대기 + event 대기 (ms)", lambda h: ms(h["wait_with_event"], 2)),
             ("prefetch로 채운 비율 (layer 1 이후 사용 토큰)", lambda h: "—" if h["fill"] is None else f"{100 * h['fill']:.1f}%"),
             ("prefetch한 바이트 (MB/요청)", lambda h: ms(h["prefetched_bytes"] / 1e6, 2)),
             ("그중 쓰지 않은 바이트 (MB/요청)", lambda h: ms(h["wasted_bytes"] / 1e6, 2)),
             ("주 thread가 읽은 빠진 K·V (MB/요청)", lambda h: ms(h["sync_bytes"] / 1e6, 2)),
             ("빠진 K·V 읽기 시간 (ms)", lambda h: ms(h["sync_read_ms"], 2)),
             ("cache에 올리는 시간 (ms)", lambda h: ms(h["gpu_load_ms"], 2)),
             ("fallback layer 수 / layer 수", lambda h: f"{h['fallback_layers']:.2f} / {h['layers']}"),
             ("읽기 바이트 (MB/요청), 읽기 호출 수", lambda h: f"{h['read_bytes'] / 1e6:.2f}, {h['read_calls']:.1f}")]
    L += table(["항목 (요청당 평균)"] + [c for c, _ in cols], [[name] + [fn(h) for _, h in cols] for name, fn in items])

    # ---- memory
    L += ["### GPU 메모리 최대 사용량", ""]
    body = []
    for fam in C.FAMILIES:
        a, b = rows[roles[fam][MAIN]], rows[roles[fam][WS]]
        g = 2 ** 30
        body.append([NAME[fam], f"{a['peak_alloc_max'] / g:.3f}", f"{b['peak_alloc_max'] / g:.3f}", f"{(b['peak_alloc_max'] - a['peak_alloc_max']) / 2 ** 20:+.1f}",
                     f"{a['peak_alloc_mean'] / g:.3f}", f"{b['peak_alloc_mean'] / g:.3f}", f"{a['peak_reserved_max'] / g:.3f}", f"{b['peak_reserved_max'] / g:.3f}"])
    L += table(["방법", "allocated 최대 main (GiB)", "worker (GiB)", "차이 (MiB)", "allocated 요청 평균 main", "worker", "reserved 최대 main (GiB)", "worker (GiB)"], body)
    L += ["요청마다 `reset_peak_memory_stats` 뒤 `max_memory_allocated` / `max_memory_reserved`를 기록했다(followup 요청). "
          "reserved는 allocator가 잡아 둔 양이라 앞선 요청의 영향이 남는다.", ""]

    # ---- reference arms
    ref = {}
    if "hook_nonblocking" in roles["ours"]:
        nb = roles["ours"]["hook_nonblocking"]
        L += ["### 참고 arm: 60절의 Ours (hook의 non_blocking 복사)", ""]
        body = []
        for label, arm in (("Ours, main_thread (blocking 복사)", roles["ours"][MAIN]), ("Ours, 60절 방식 (hook의 non_blocking 복사)", nb),
                           ("Ours, worker_stream", roles["ours"][WS])):
            r = rows[arm]
            d = C.boot_diff(recs, roles["ours"][MAIN], arm) if arm != roles["ours"][MAIN] else None
            body.append([label, ms(r["mean"]), ms(r["p50"]), ms(r["p95"]), "—" if d is None else f"{d['diff']:+.1f}", "—" if d is None else ci(d["ci95"]),
                         ms(r["hook"]), f"{r['em']:.2f}"])
        d = C.boot_diff(recs, nb, roles["ours"][WS])
        ref["ours_ws_minus_hook_nonblocking"] = d
        L += table(["arm", "평균", "p50", "p95", "main_thread와의 차이 (ms)", "95% CI", "hook 시간", "EM"], body)
        L += [f"worker_stream − 60절 방식 = {d['diff']:+.1f} ms, 95% CI {ci(d['ci95'])}. 60절 방식의 비율(참고): "
              + ", ".join(f"Ours/{NAME[den]} {rows[nb]['mean'] / rows[roles[den][MAIN]]['mean']:.3f}" for den in ("fullload", "hyperinfer")) + ".", ""]
    if "gpuconv" in roles["fullload"]:
        L += ["### 참고 arm: dtype 변환 위치 (LLaVA)", "",
              "LLaVA store는 float16, cache는 bfloat16이다. main_thread(기존 코드)는 blocking 복사라 변환을 host에서 하고, worker_stream은 저장된 바이트를 올린 뒤 "
              "GPU에서 변환한다. 그래서 위 차이에는 \"누가 복사하는가\"와 \"변환을 어디서 하는가\"가 함께 들어 있다. 참고 arm `…_gpuconv`는 복사는 주 thread 그대로 "
              "두고 변환만 GPU에서 한 것이고, `hyperinfer_async_ws_gpuconv`는 worker_stream에서 주 thread가 복사하는 빠진 K·V까지 GPU에서 변환한 것이다.", ""]
        body, parts = [], {}
        for fam in C.FAMILIES:
            main_arm, conv, ws = roles[fam][MAIN], roles[fam]["gpuconv"], roles[fam][WS]
            aligned = roles[fam].get("ws_gpuconv", ws)
            d_conv, d_copy = C.boot_diff(recs, main_arm, conv), C.boot_diff(recs, conv, aligned)
            parts[fam] = {"conversion": d_conv, "copy_agent": d_copy, "aligned_worker_arm": aligned}
            body.append([NAME[fam], ms(rows[main_arm]["mean"]), ms(rows[conv]["mean"]), ms(rows[ws]["mean"]),
                         ms(rows[aligned]["mean"]) if aligned != ws else "(= worker_stream)",
                         f"{d_conv['diff']:+.1f} {ci(d_conv['ci95'])}", f"{d_copy['diff']:+.1f} {ci(d_copy['ci95'])}"])
        L += table(["방법", "main_thread", "main_thread + GPU 변환", "worker_stream", "worker_stream + 전부 GPU 변환",
                    "변환 위치의 몫 (ms, 95% CI)", "복사 주체의 몫 (ms, 95% CI)"], body)
        L += ["변환 위치의 몫 = (main_thread + GPU 변환) − main_thread. 복사 주체의 몫 = (변환을 전부 GPU에서 하는 worker 복사 arm) − (main_thread + GPU 변환).", ""]
        main_arms = {f: roles[f]["gpuconv"] for f in C.FAMILIES}
        ws_arms = {f: roles[f].get("ws_gpuconv", roles[f][WS]) for f in C.FAMILIES}
        lab2 = label_of(recs, main_arms, ws_arms)
        ref.update(parts=parts, aligned_label=lab2)
        L += ["변환 위치를 전부 GPU로 맞춘 비교(주 thread 복사 = `…_gpuconv` 대 worker 복사)의 비율:", ""]
        L += table(["비율", "주 thread 복사", "worker 복사", "변화율", "95% CI", "±5%"], ratio_rows(lab2))
        L += [f"- 순서: 주 thread 복사 {order_text(lab2, MAIN)} / worker 복사 {order_text(lab2, WS)} → " + ("같음" if lab2["order_same"] else "**다름**")
              + f". 같은 기준을 여기에 적용하면 \"{lab2['label']}\"이다(참고. 표시는 위의 main_thread 대 worker_stream에 붙인다).", ""]
    J["reference"] = ref

    # ---- reads
    L += ["### 읽은 바이트와 호출 수 (followup 요청 평균)", ""]
    body = []
    for fam in C.FAMILIES:
        a, b = rows[roles[fam][MAIN]], rows[roles[fam][WS]]
        body.append([NAME[fam], f"{a['bytes'] / 1e6:.2f}", f"{b['bytes'] / 1e6:.2f}", f"{a['calls']:.1f}", f"{b['calls']:.1f}"])
    L += table(["방법", "바이트 main (MB)", "worker (MB)", "호출 수 main", "worker"], body)
    L += ["FullLoad와 Ours는 요청마다 바이트·호출 수가 같다(gate a). HyperInfer는 선택에 필요한 K·V 바이트와 probe 읽기가 요청마다 같고(gate a), "
          "미리 읽다가 멈추는 양은 각 layer 계산이 끝난 시점에 달려 있어 합계가 달라진다. 멈춤을 worker 끝까지 미룬 arm에서는 합계도 같다(gate a).", ""]

    L += ["### gate", ""] + gate_lines(gates)
    return L, J


def gate_lines(gates):
    L = []
    for p in ("gate", "dev"):
        if p not in gates:
            continue
        g = gates[p]
        L += [f"**{p} 단계 ({g['images']}장, 요청 {g['requests']:,}건): {g['status']}**", ""]
        body = []
        for name, x in g["gates"].items():
            note = f"요청 {x.get('requests', '')}, 불일치 {x.get('mismatch_count', 0)}"
            if name.startswith("c_"):
                rel, lim = x["relative_difference"], x["limit"]
                note += "; TTFT 차이 " + ", ".join(f"{k} {100 * rel[k]:+.2f}% (한도 ±{100 * lim[k]:.1f}%)" for k in ("mean", "p50", "p95"))
            if name == "a_hyperinfer_held_stop_main_thread_vs_worker_stream":
                note += f"; 끝까지 읽지 않은 job {x['jobs_not_read_to_the_end']}"
            if name.startswith("b_"):
                note += f"; 검사 실패 {x['check_failures']}"
            body.append([f"`{name}`", x["status"], note])
        L += table(["gate", "결과", "내용"], body, ["---", "---", "---"])
        t1 = g["recorded"]["turn1_tokens_identical_all_arms"]
        L += [f"기록(기준 없음): T1 생성 토큰이 모든 arm에서 같은 대화 {t1['dialogues'] - t1['mismatch_count']} / {t1['dialogues']}. "
              + "참고 arm의 생성 토큰·읽기가 main_thread arm과 다른 요청: "
              + (", ".join(f"{k.replace('reference_', '').replace('_vs_main_thread', '')} {v['mismatch_count']}" for k, v in g["recorded"].items()
                           if k.startswith("reference_")) or "참고 arm 없음") + ".", ""]
    return L


# ------------------------------------------------------------------- report
def build(tag, phase, runs):
    res = ROOT / "results" / f"gpu_copy_mtgqa_{tag}"
    res.mkdir(parents=True, exist_ok=True)
    out = {"csv": [], "labels": {}}
    blocks, models = [], {}
    for m in ORDER:
        run = runs.get(m) or ROOT / "runs" / f"{C.RUN_PREFIX[m]}{tag}"
        lines, j = model_block(m, Path(run), phase, out)
        blocks.append(lines)
        models[m] = j

    status = json.loads((res / "status.json").read_text()) if (res / "status.json").exists() else {}
    tests = {k: json.loads((res / "gates" / f"{k}.json").read_text()) for k in ("tests", "logic", "dtype_conversion") if (res / "gates" / f"{k}.json").exists()}
    done = [m for m in ORDER if models[m].get("state") == "complete"]
    failed = [(m, p) for m in ORDER for p, g in (models[m].get("gates") or {}).items() if g["status"] != "PASS"]
    failed += [(k, "") for k in ("tests", "logic") if k in tests and tests[k]["status"] != "PASS"]

    L = ["# prefetch한 KV의 GPU 복사를 worker가 하는 방식과 방법 간 비교 (MT-GQA DEV 40장)", "",
         f"작성 {utc()}. 계약 `docs/gpu_copy_contract.md`. 본실험은 다시 돌리지 않았다. "
         + (f"세 모델 모두 {phase} 단계까지 끝났다." if len(done) == len(ORDER) else
            f"**끝난 모델: {', '.join(C.LABEL[m] for m in done) or '없음'}** (나머지는 아래 각 절에 상태를 적었다).")
         + (" **FAIL인 gate: " + ", ".join(f"{C.LABEL.get(m, m)} {p}".strip() for m, p in failed) + ". 그 뒤 단계는 시작하지 않았다.**" if failed else ""), "",
         "## 0. 공개 코드 줄 번호 대조 결과 (`91df7a2`)", "", contract_section(2), ""]

    L += ["## 1. 한눈에", "",
          "`gpu_copy=\"main_thread\"`(기존 동작: worker는 디스크 읽기만, GPU 복사는 요청 thread) 대 `\"worker_stream\"`(worker가 읽기에 이어 "
          "pinned buffer → GPU 복사를 별도 CUDA stream에서 `non_blocking=True`로 하고 event를 기록, 요청 thread는 쓰기 직전에 그 event를 기다림). "
          "같은 세션에서 대화마다 arm 순서를 돌려 가며 쟀다. 수치는 followup TTFT 평균(ms).", ""]
    body = []
    for m in ORDER:
        lab = out["labels"].get(m)
        if not lab:
            body.append([C.LABEL[m]] + ["—"] * 10)
            continue
        mm, mw = lab["means"][MAIN], lab["means"][WS]
        body.append([C.LABEL[m]] + [f"{mm[f]:.1f} → {mw[f]:.1f}" for f in C.FAMILIES]
                    + [f"{r['main_thread']:.3f} → {r['worker_stream']:.3f} ({pc(r['change'])})" for r in lab["ratios"]]
                    + ["같음" if lab["order_same"] else "다름", lab["label"]])
    L += table(["모델", "FullLoad", "HyperInfer", "Ours", "Ours/FullLoad", "Ours/HyperInfer", "HyperInfer/FullLoad", "순서", "표시"], body)
    L += ["화살표는 main_thread → worker_stream. 표시는 미리 정한 기준(세 비율의 변화율이 모두 ±5% 이내이고 순서가 같으면 \"유지\", 아니면 \"변함\")을 "
          "그대로 붙인 것이고 판정이 아니다.", ""]
    for lines in blocks:
        L += lines

    L += ["## 테스트와 사전 측정", ""]
    if "tests" in tests:
        for s in tests["tests"]["suites"]:
            L.append(f"- 기존 테스트 포함 전체(`python -m unittest discover -s tests`), transformers {s['transformers']}: {s['ran']}개 실행, 실패 {len(s['failed'])}개 "
                     f"(이 작업 전부터 있던 실패 목록 밖의 새 실패 {len(s['new_failures'])}개"
                     + (f"; 타이밍에 달린 기존 테스트의 호출 수 비교 실패 {len(s['timing_dependent_existing_test_failed'])}개는 계약 5절 gate e에 따라 세지 않고 기록: "
                        + ", ".join(f"`{x}`" for x in s["timing_dependent_existing_test_failed"]) if s.get("timing_dependent_existing_test_failed") else "")
                     + f") → {s['status']}")
    if "logic" in tests:
        for r in tests["logic"]["runs"]:
            L.append(f"- `tests/test_gpu_copy.py`, `{Path(r['python']).parent.parent.name}`: {r['ran']}개 실행, skip {r['skipped']}개 → {'PASS' if r['ok'] else 'FAIL'}")
    L.append("")
    if "dtype_conversion" in tests:
        d = tests["dtype_conversion"]
        L += [f"float16 → bfloat16 변환 위치별 시간(layer 하나의 K 또는 V block, pinned host memory → GPU, {d['repeats']}회 중 앞 10% 제외, CPU thread {d['torch_threads']}개):", ""]
        keys = [k for k in d["rows"][0] if k not in ("block", "shape", "bytes")]
        L += table(["block"] + [k.split("  [")[0] for k in keys],
                   [[f"{r['block']} ({r['bytes'] / 1e6:.1f} MB)"] + [f"{r[k]['p50_ms']:.2f} ms" for k in keys] for r in d["rows"]])
        L += ["중앙값이다. Qwen3 store는 bfloat16 비트 그대로라 변환이 없다.", ""]

    L += ["## 실행 조건과 파일", "",
          "- 조건, arm, gate 기준, 내가 정한 것: `docs/gpu_copy_contract.md` (실행 전에 고정, 각 run의 `CONTRACT.md`가 사본).",
          "- 코드(모두 새 파일): `mmimpress/gpu_copy.py`, `mmimpress/qwen3/serve_v3.py`, `tests/test_gpu_copy.py`, `scripts/276_eval_gpu_copy_llava.py`, "
          "`scripts/277_eval_gpu_copy_qwen3.py`, `scripts/278_validate_gpu_copy.py`, `scripts/279_report_gpu_copy.py`, `scripts/gpu_copy_common.py`, `scripts/run_gpu_copy.sh`. "
          "고친 기존 파일은 지시받은 `docs/hyperinfer_port_contract.md`의 m행 하나다.",
          "- 실행: " + ", ".join(f"`{models[m]['run']}`" for m in ORDER) + f"; 체인 `results/gpu_copy_mtgqa_{tag}/` (status.json, gates/, arms.csv, report.json).",
          f"- 드라이버 상태: `{status.get('stage', '기록 없음')}`" + (f", 종료 {status['finished_utc']}" if status.get("finished_utc") else "") + ".", ""]

    (res / "report.md").write_text("\n".join(L) + "\n")
    with (res / "arms.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "arm", "family", "gpu_copy", "role", "followup_requests", "ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "em_percent",
                    "read_bytes_mean", "read_calls_mean", "hook_ms_mean", "read_blocked_ms_mean", "peak_gpu_allocated_bytes_max", "peak_gpu_reserved_bytes_max"])
        w.writerows(out["csv"])
    doc = {"tag": tag, "phase": phase, "models": models, "tests": {k: v.get("status") for k, v in tests.items()}, "failed_gates": failed,
           "label_rule": {"limit": C.LABEL_LIMIT, "ratios": [f"{a}/{b}" for a, b in C.RATIOS]}, "bootstrap": {"resamples": C.RESAMPLES, "seed": C.SEED},
           "written_at_utc": utc()}
    (res / "report.json").write_text(json.dumps(doc, indent=1, ensure_ascii=False, default=str) + "\n")
    print(json.dumps({"report": str(res / "report.md"), "complete_models": done, "failed_gates": failed,
                      "labels": {m: out["labels"][m]["label"] for m in out["labels"]}}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chain", required=True)
    ap.add_argument("--phase", default="dev", choices=("dev", "gate"))
    ap.add_argument("--runs", nargs="*", default=[])
    a = ap.parse_args()
    runs = {}
    for item in a.runs:
        m, path = item.split("=", 1)
        runs[m] = (ROOT / path if not Path(path).is_absolute() else Path(path)).resolve()
    build(a.chain, a.phase, runs)


if __name__ == "__main__":
    main()
