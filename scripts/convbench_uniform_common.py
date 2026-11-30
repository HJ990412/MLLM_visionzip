#!/usr/bin/env python3
"""Shared definitions of the ConvBench run that measures Ours with the uniform 25 % layer budget
(docs/convbench_uniform_contract.md).

No torch import here: the driver, the gate checks and the report use this module without a GPU.

The ConvBench runner, judge and bookkeeping of the main experiment (scripts/217, scripts/219,
scripts/convbench_main_common.py; results/convbench_main_20261122T103401Z) are used as they are.
They read their arm and phase tables from ``convbench_main_common``; this module loads a PRIVATE copy
of that module, puts this run's tables into the copy and hands the copy to the scripts it loads
(``load_with_common``), the way scripts/convbench_hyperinfer_common.py does.  The module
``convbench_main_common`` that other code imports is not touched.

Ours = image-only VisionZip importance, k_l = ceil(0.25 N) rows in every decoder layer, original row
order, packed store, asynchronous read.  ``uniform_harness`` loads a FRESH copy of the model's harness
module (scripts/209 for LLaVA-NeXT, scripts/206 for LLaVA-1.5) and applies
``ours_uniform_common.apply`` to that copy only; the copy the main experiment's runner caches under
its own private name is never modified.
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

import ours_uniform_common as UC  # noqa: E402


def _load(name, filename, fresh=False):
    if name in sys.modules and not fresh:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("_convbench_uniform_main_common", "convbench_main_common.py")      # private copy

# ---- the earlier runs this one reads (never written)
MAIN_RUN = ROOT / "results/convbench_main_20261122T103401Z"                   # ReComp, FullLoad, IMPRESS, Ours(PYR) (2026-11-22 .. 24)
HYPER_RUN = ROOT / "results/convbench_hyperinfer_20261125T131424Z"            # HyperInfer (2026-11-25)
MAIN_CONTRACT = ROOT / "docs/convbench_main_contract.md"
DRIVER = "scripts/run_convbench_uniform.sh"
MODEL_KEY = {"next": "next", "llava15": "l15"}                                # model keys of ours_uniform_common
HARNESS_FILE = {"next": "209_eval_llava_next_mtvqa_main.py", "llava15": "206_eval_llava15_mt_gqa_main.py"}
RUNNER_HARNESS_NAME = {"next": "_convbench_main_next_backend", "llava15": "_convbench_main_llava15_backend"}      # the names scripts/217 caches under
UNIFORM_HARNESS_NAME = {"next": "_convbench_uniform_next_backend", "llava15": "_convbench_uniform_llava15_backend"}

# ---- arms.  The role names of the main experiment are kept (scripts/217 maps them to the harness arms).
RECOMP, FULL, IMP, OURS, OURS_SYNC, OURS_REPEAT = C.RECOMP, C.FULL, C.IMP, C.OURS, C.OURS_SYNC, C.OURS_REPEAT
HYPER = "hyperinfer"                                                          # role name in the HyperInfer run's record
PYR = "ours_pyr"                                                              # report key of the earlier Ours (appendix reference row)
MAIN_ROLES = [OURS]
GATE_ROLES = [FULL, OURS_SYNC, OURS, OURS_REPEAT]
PILOT_ROLES = [FULL, OURS_SYNC, OURS, OURS_REPEAT]
RUN_ROLES = [FULL, OURS_SYNC, OURS, OURS_REPEAT]
FIVE = ["ReComp", "FullLoad", "IMPRESS", "HyperInfer", "Ours"]                 # the methods of the report, in table order
DISPLAY = {RECOMP: "ReComp", FULL: "FullLoad", IMP: "IMPRESS", HYPER: "HyperInfer", OURS: "Ours",
           OURS_SYNC: "Ours, 동기 읽기", OURS_REPEAT: "Ours, 두 번째 실행"}
PHASES = ("gate", "pilot", "overflow", "main")
PHASE_ROLES = {"gate": GATE_ROLES, "pilot": PILOT_ROLES, "overflow": MAIN_ROLES, "main": MAIN_ROLES}
QINDEP_PHASES = ("gate", "pilot")
QINDEP_QUESTIONS = 3
JUDGE_CHECK_CONVERSATIONS = 8      # per model, gate 7: the first pilot conversations

# ---- this run's tables in the private copy (conversation lists, rotation rule, statistics and file layout stay as they are)
C.SCHEMA = "convbench-uniform-v1"
C.RUN_PREFIX = "convbench_uniform_"
C.CONTRACT = ROOT / "docs/convbench_uniform_contract.md"
C.MAIN_ROLES, C.GATE_ROLES, C.DISPLAY, C.PHASES, C.PHASE_ROLES = MAIN_ROLES, GATE_ROLES, DISPLAY, PHASES, PHASE_ROLES

MODELS, MODEL_NAME = C.MODELS, C.MODEL_NAME
N_CONV = C.N_CONV
SHOW = 20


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


# ---- the uniform harness
_UNIFORM = {}


def uniform_harness(model):
    """(module, names): a fresh copy of the model's harness with the uniform Ours vector and arms (this process only)."""
    if model not in _UNIFORM:
        mod = _load(UNIFORM_HARNESS_NAME[model], HARNESS_FILE[model], fresh=True)
        names = UC.apply(MODEL_KEY[model], mod)
        _UNIFORM[model] = (mod, names)
    return _UNIFORM[model]


class installed:
    """While active, scripts/217's ``load_script`` finds the uniform harness under the name it caches the harness by."""

    def __init__(self, model):
        self.name, self.mod = RUNNER_HARNESS_NAME[model], uniform_harness(model)[0]

    def __enter__(self):
        self.saved = sys.modules.get(self.name)
        sys.modules[self.name] = self.mod
        return self.mod

    def __exit__(self, *exc):
        if self.saved is None:
            sys.modules.pop(self.name, None)
        else:
            sys.modules[self.name] = self.saved


# ---- the recorded rows of the earlier runs
def recorded_doc(model, conversation_id, run=None, phase="main"):
    """The committed conversation of an earlier run (default: the main experiment, four methods), or None."""
    path = (run or MAIN_RUN) / model / phase / "conversations" / f"{C.safe_name(conversation_id)}.json.gz"
    return C.read_gz_json(path) if path.exists() else None


def recorded_rows(model, conversation_id):
    """{(report name, turn): row} of the five earlier records of one conversation:
    ReComp, FullLoad, IMPRESS, Ours(PYR) from the main experiment and HyperInfer from the HyperInfer run."""
    out = {}
    doc = recorded_doc(model, conversation_id)
    if doc is not None:
        for (role, turn), row in C.rows_by_key(doc).items():
            name = {RECOMP: "ReComp", FULL: "FullLoad", IMP: "IMPRESS", OURS: PYR}.get(role)
            if name:
                out[(name, turn)] = row
    doc = recorded_doc(model, conversation_id, HYPER_RUN)
    if doc is not None:
        for (role, turn), row in C.rows_by_key(doc).items():
            if role == HYPER:
                out[("HyperInfer", turn)] = row
    return out


RECORDED = ("ReComp", "FullLoad", "IMPRESS", PYR, "HyperInfer")


def tokens(row):
    return row["generated_token_ids"] if row is not None and row.get("status") == "ok" else None


def ok(row):
    return row is not None and row.get("status") == "ok"


def layout_sha256(meta):
    """Digest of what a packed store holds and where (index tables, row counts, byte table; no K/V value)."""
    blob = json.dumps(UC.store_layout(meta), sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(blob).hexdigest()


def verify_freeze(res):
    """``verify_freeze`` of the main experiment's common module plus what this run froze in addition."""
    config = C.verify_freeze(res)
    if config["phase_roles"] != PHASE_ROLES:
        raise RuntimeError("FROZEN_ARMS_MISMATCH")
    for model in MODELS:
        v = config["models"][model]["vector"]
        key = MODEL_KEY[model]
        if v["file_sha256"] != UC.VECTOR_FILE_SHA[key] or UC.sha(UC.VECTOR_SOURCE[key]) != v["file_sha256"] or v["id"] != UC.VECTOR[key]:
            raise RuntimeError(f"FROZEN_VECTOR_MISMATCH: {model}")
    if "_dev_" not in Path(res).name and C.sha(MAIN_CONTRACT) != config["main_contract_sha256"]:
        raise RuntimeError("FROZEN_DOCUMENT_MISMATCH: convbench_main_contract.md")
    return config
