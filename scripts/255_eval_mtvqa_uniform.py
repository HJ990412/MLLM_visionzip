#!/usr/bin/env python3
"""MT-VQA-v2-reconstructed-25k with the uniform Ours (contract docs/mtvqa_uniform_contract.md).

  LLaVA-1.5   HyperInfer, Ours -- 25,000 images; ReComp / FullLoad / IMPRESS are the rows of
              runs/llava15_mtvqa_impress_code_20261118T053221Z (paired by the report)
  LLaVA-NeXT  ReComp, FullLoad, HyperInfer, Ours -- all 25,000 images, original-LLaVA token ids
              (IMPRESS runs only in the gate and dev phases, where HyperInfer is checked against it)

scripts/249 is loaded as a private module and used as it is; ``mtvqa_uniform_common.configure`` puts this
run's tables into that copy (the uniform Ours arms, the phase tables, the vector documents, the run
identity and the backend with the uniform store checks).  Freeze and the request phases are scripts/249's.

Stages
  --stage freeze
  --stage gate|dev|main --model M [--resume]
  --stage qindep --phase gate|dev --model M      three Ours stores per image from the image's three questions
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import mtvqa_uniform_common as MC  # noqa: E402


def load_script(name, filename):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


X = load_script("_mtvqa_uniform_eval249", "249_eval_mtvqa_main_v2.py")
Backend = MC.configure(X)
MODELS, PHASES, MODEL_DIR = X.MODELS, X.PHASES, X.MODEL_DIR


def stage_qindep(top, model, phase):
    """Gate 3 evidence: scripts/252's question-independence stage with this run's backend and configuration."""
    Q = load_script("_mtvqa_uniform_qindep252", "252_eval_ours_uniform_mtgqa.py")
    config, manifest = X.verify_freeze(top)
    out = MC.qindep_path(top, model, phase)
    if out.exists():
        print(f'{{"qindep": "SKIP (recorded)", "model": "{model}", "phase": "{phase}"}}'); return
    B = Backend(model, top, expected=manifest["expected_requests"])
    B.M.assert_gpu_exclusive()
    loaded = B.load(X.model_config(config, model))
    try:
        Q.stage_qindep(top, phase, B=B, loaded=loaded, config=config, manifest=X.model_manifest(manifest, model), out_path=out)
    finally:
        for server in loaded[1].values():
            server.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True, help="runs/mtvqa_uniform_<UTC>")
    p.add_argument("--stage", choices=("freeze", "qindep") + PHASES, required=True)
    p.add_argument("--model", choices=MODELS)
    p.add_argument("--phase", choices=MC.QINDEP_PHASES)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()
    top = args.run.resolve()
    assert top.parent == ROOT / "runs" and top.name.startswith(MC.RUN_PREFIX)
    if args.stage == "freeze":
        return X.freeze(top)
    if args.stage == "qindep":
        return stage_qindep(top, args.model, args.phase)
    return X.run_stage(top, args.model, args.stage, args.resume)


if __name__ == "__main__":
    main()
