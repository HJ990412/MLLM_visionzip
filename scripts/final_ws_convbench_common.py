#!/usr/bin/env python3
"""Shared definitions of the ConvBench run in the final configuration (docs/final_ws_convbench_contract.md):
FullLoad, HyperInfer and Ours measured again with ``gpu_copy="worker_stream"`` and every float16 -> bfloat16
conversion on the GPU.

No torch import here: the driver, the checks, the judge planning and the report use this module without a GPU.

The ConvBench runner and bookkeeping of the main experiment (scripts/217, scripts/convbench_main_common.py) are used
as they are.  They read their arm and phase tables from ``convbench_main_common``; this module loads a PRIVATE copy of
that module, puts this run's tables into the copy and hands the copy to the scripts it loads (``load_with_common``),
the way scripts/convbench_uniform_common.py and scripts/convbench_hyperinfer_common.py do.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_common as FC  # noqa: E402


def _load(name, filename):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("_final_ws_convbench_main_common", "convbench_main_common.py")      # private copy

# ---- the earlier runs this one is compared with (never written)
MAIN_RUN = ROOT / "results/convbench_main_20261122T103401Z"                   # ReComp, FullLoad (2026-11-22 .. 24); the IMPRESS judgments HyperInfer uses
HYPER_RUN = ROOT / "results/convbench_hyperinfer_20261125T131424Z"            # HyperInfer (2026-11-25)
UNIFORM_RUN = ROOT / "results/convbench_uniform_20261130T040305Z"             # Ours, uniform 25 % (2026-11-30)
EARLIER = {"ReComp": (MAIN_RUN, "recomp"), "FullLoad": (MAIN_RUN, "fullload"), "HyperInfer": (HYPER_RUN, "hyperinfer"), "Ours": (UNIFORM_RUN, "ours")}
# the recorded judgments of each method (HyperInfer's answers equal the IMPRESS answers of the main experiment in all 1,731
# requests of both models -- gate "identity" of the HyperInfer run -- so its recorded judgments are the IMPRESS judgments)
EARLIER_JUDGE = {"ReComp": (MAIN_RUN, "recomp"), "FullLoad": (MAIN_RUN, "fullload"), "HyperInfer": (MAIN_RUN, "impress"), "Ours": (UNIFORM_RUN, "ours")}
README_SECTION = {"next": 54, "llava15": 54}
DRIVER = "scripts/run_final_ws_convbench.sh"
MODEL_KEY = {"next": "next", "llava15": "l15"}                                # model keys of scripts/287 and ours_uniform_common
MODEL_LABEL = {"next": "LLaVA-NeXT-7B", "llava15": "LLaVA-1.5-7B"}

# ---- arms.  Role = the name of a request series in a conversation document; the backend arm of a role is the arm of
# scripts/287 at the same position of its arm table (the same sixteen arms as the MT-GQA runs).
RECOMP = C.RECOMP                                                             # "recomp": scripts/217 serves this role from pixels in every turn
FULL_WS, HYPER_FINAL, OURS_WS = "fullload_ws", "hyperinfer_ws_gpuconv", "ours_ws"
ROLE_ORDER = [FULL_WS, HYPER_FINAL, OURS_WS, RECOMP, "fullload", "hyperinfer", "ours", "fullload_gpuconv", "hyperinfer_gpuconv", "ours_gpuconv",
              FULL_WS + "_repeat", HYPER_FINAL + "_repeat", OURS_WS + "_repeat", FULL_WS + "_nan", HYPER_FINAL + "_nan", OURS_WS + "_nan"]
FINAL = {"FullLoad": FULL_WS, "HyperInfer": HYPER_FINAL, "Ours": OURS_WS}
METHOD_OF = {FULL_WS: "FullLoad", HYPER_FINAL: "HyperInfer", OURS_WS: "Ours", RECOMP: "ReComp", "fullload": "FullLoad", "hyperinfer": "HyperInfer",
             "ours": "Ours", "fullload_gpuconv": "FullLoad", "hyperinfer_gpuconv": "HyperInfer", "ours_gpuconv": "Ours"}
for _m, _r in FINAL.items():
    METHOD_OF[_r + "_repeat"] = METHOD_OF[_r + "_nan"] = _m
ROLES = {"fullload": {"final": FULL_WS, "repeat": FULL_WS + "_repeat", "nan": FULL_WS + "_nan", "main_thread": "fullload", "gpuconv": "fullload_gpuconv"},
         "hyperinfer": {"final": HYPER_FINAL, "repeat": HYPER_FINAL + "_repeat", "nan": HYPER_FINAL + "_nan", "main_thread": "hyperinfer",
                        "gpuconv": "hyperinfer_gpuconv"},
         "ours": {"final": OURS_WS, "repeat": OURS_WS + "_repeat", "nan": OURS_WS + "_nan", "main_thread": "ours", "gpuconv": "ours_gpuconv"},
         "recompute": {"reference": RECOMP}}
MAIN_ROLES = [FULL_WS, HYPER_FINAL, OURS_WS]
GATE_ROLES = list(ROLE_ORDER)
PILOT_ROLES = list(ROLE_ORDER)
DISPLAY = {FULL_WS: "FullLoad", HYPER_FINAL: "HyperInfer", OURS_WS: "Ours", RECOMP: "ReComp (참고, 같은 세션)",
           "fullload": "FullLoad, 기존 방식 (main_thread, host 변환)", "hyperinfer": "HyperInfer, 기존 방식 (main_thread, host 변환)",
           "ours": "Ours, 기존 방식 (main_thread, host 변환)", "fullload_gpuconv": "FullLoad, 주 thread 복사 + GPU 변환",
           "hyperinfer_gpuconv": "HyperInfer, 주 thread 복사 + GPU 변환", "ours_gpuconv": "Ours, 주 thread 복사 + GPU 변환",
           FULL_WS + "_repeat": "FullLoad, 두 번째 실행", HYPER_FINAL + "_repeat": "HyperInfer, 두 번째 실행", OURS_WS + "_repeat": "Ours, 두 번째 실행",
           FULL_WS + "_nan": "FullLoad, 복사 전 NaN", HYPER_FINAL + "_nan": "HyperInfer, 복사 전 NaN", OURS_WS + "_nan": "Ours, 복사 전 NaN"}
PHASES = ("gate", "pilot", "main")
PHASE_ROLES = {"gate": GATE_ROLES, "pilot": PILOT_ROLES, "main": MAIN_ROLES}

# ---- this run's tables in the private copy (conversation lists, rotation rule, statistics and file layout stay as they are)
C.SCHEMA = "final-ws-convbench-v1"
C.RUN_PREFIX = "final_ws_convbench_"
C.CONTRACT = ROOT / "docs/final_ws_convbench_contract.md"
C.MAIN_ROLES, C.GATE_ROLES, C.DISPLAY, C.PHASES, C.PHASE_ROLES = MAIN_ROLES, GATE_ROLES, DISPLAY, PHASES, PHASE_ROLES

MODELS, MODEL_NAME = C.MODELS, C.MODEL_NAME
N_CONV = C.N_CONV
SHOW = FC.SHOW
STAGES = ("_first_turn", "_second_turn", "_third_turn")
STAGE_LABEL = {"_first_turn": "S1", "_second_turn": "S2", "_third_turn": "S3"}


def load_with_common(name, filename):
    """Load scripts/<filename> as a private module whose ``import convbench_main_common`` binds to this run's copy."""
    if name in sys.modules:
        return sys.modules[name]
    saved = sys.modules.get("convbench_main_common")
    sys.modules["convbench_main_common"] = C
    try:
        return _load(name, filename)
    finally:
        if saved is None:
            sys.modules.pop("convbench_main_common", None)
        else:
            sys.modules["convbench_main_common"] = saved


def verify_freeze(res):
    """``verify_freeze`` of the main experiment's common module plus the arm tables this run froze."""
    config = C.verify_freeze(res)
    if config["phase_roles"] != PHASE_ROLES:
        raise RuntimeError("FROZEN_ARMS_MISMATCH")
    return config


# ------------------------------------------------------------------ records
def record(row, cid):
    """One request row of a committed conversation in the format of ``final_ws_common.record`` (cluster = conversation).
    ``score`` is filled by the report from the judgments (None here)."""
    if row.get("status") != "ok":
        return None
    res = row["result"]
    io = (res.get("io") or {}).get("per_kind", {})
    kinds = {k: [int(v["bytes"]), int(v["preads"])] for k, v in io.items()}
    h = FC.hyper_of(res.get("hyperinfer"))
    kv = kinds.get("k", [0, 0])[0] + kinds.get("v", [0, 0])[0]
    return {"cluster": cid, "image": cid, "dialog": cid, "turn": int(row["turn_id"]), "method": row["role"],
            "tokens": list(row["generated_token_ids"]), "score": None, "ttft": float(row["ttft_ms"]), "prediction": row["prediction"],
            "bytes": int(row["ssd_read_bytes"]), "calls": int(row["read_calls"]), "kinds": kinds, "stored": row["request_path"] == "stored_kv",
            "probe_io": kinds.get("probe", [0, 0]), "needed_kv_bytes": kv - (h["wasted_bytes"] if h else 0),
            "digest": (res.get("selection_digest") or {}).get("all_layers"), "hyper": h,
            "fallback_rate": res.get("fallback_rate"), "mean_jaccard": res.get("mean_jaccard"),
            "hook_ms": res.get("hook_ms"), "prefill_ms": res.get("prefill_ms"), "blocked_ms": row.get("read_blocked_ms"),
            "gpu_copy": res.get("gpu_copy"), "gpu": res.get("gpu_copy_stats"), "arm": res.get("gpu_copy_arm"),
            "prepare_ms": res.get("gpu_copy_prepare_ms"), "peak_alloc": res.get("peak_gpu_allocated_bytes"),
            "guard": FC.guard_of(res.get("unread_row_guard")), "position": row.get("order_position"), "at": row.get("completed_at_unix"),
            "N": None, "generated_tokens": int(row["generated_tokens"]), "input_tokens": int(row["input_tokens"]),
            "e2e_ms": float(row["request_e2e_ms"])}


def doc_path(run, model, phase, conversation_id):
    return Path(run) / model / phase / "conversations" / f"{C.safe_name(conversation_id)}.json.gz"


def committed(run, model, phase, conversations, roles=None):
    """({role: {(conversation, turn): record}}, {conversation: document without rows}, failed rows) of the committed
    conversations of a phase of a ConvBench run (this run or an earlier one)."""
    cells, docs, failed = {}, {}, []
    for cid in conversations:
        path = doc_path(run, model, phase, cid)
        if not path.exists():
            continue
        doc = C.read_gz_json(path)
        for row in doc["rows"]:
            if roles is not None and row["role"] not in roles:
                continue
            r = record(row, cid)
            if r is None:
                failed.append({"conversation_id": cid, "role": row["role"], "turn": row["turn_id"], "failure": row.get("failure"),
                               "executed": row.get("executed")})
                continue
            cells.setdefault(row["role"], {})[(cid, int(row["turn_id"]))] = r
        docs[cid] = {k: v for k, v in doc.items() if k != "rows"}
    return cells, docs, failed


def earlier_cells(model, conversations):
    """method -> {(conversation, turn): record} of the earlier main runs."""
    out = {}
    for method, (run, role) in EARLIER.items():
        cells, docs, failed = committed(run, model, "main", conversations, {role})
        assert len(docs) == len(conversations), (method, len(docs))
        out[method] = cells.get(role, {})
    return out


def earlier_dates(model):
    """method -> the UTC days on which the earlier record's main phase ran."""
    out = {}
    for method, (run, role) in EARLIER.items():
        done = C.read_json(run / model / "main" / "DONE.json") or {}
        first = sorted((run / model / "main" / "conversations").glob("*.json.gz"))[:1]
        out[method] = {"run": str(run.relative_to(ROOT)), "role": role, "finished_utc": done.get("finished_utc")}
    return out


# ------------------------------------------------------------------ judgments
def judgment_key(messages, cap):
    """The cache key scripts/219 ``Runtime.cached`` gives a first-pass judgment (kind, cap, messages)."""
    return hashlib.sha256(json.dumps(["judgment", cap, messages], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def earlier_judgments(model, method, source_row_index):
    """{judge turn: record} of the recorded judgments of one conversation and method."""
    run, role = EARLIER_JUDGE[method]
    path = run / "judge" / model / "judgments" / role / f"{int(source_row_index):04d}.json"
    return {r["judge_turn"]: r for r in json.loads(path.read_text(encoding="utf-8"))["records"]}


def wins(records):
    """{(conversation, judge turn): 1.0 / 0.0} -- an unresolved or missing judgment earns zero wins (the frozen rule)."""
    return {(r["conversation_id"], r["judge_turn"]): float(bool(r.get("model_wins"))) for r in records}
