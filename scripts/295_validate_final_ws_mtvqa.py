#!/usr/bin/env python3
"""Gates and recorded comparisons of an MT-VQA run in the final configuration (scripts/294; contract
docs/final_ws_mtvqa_contract.md, section 4).

  tests --run runs/final_ws_mtvqa_<model>_<UTC>                  existing suites, both environments (gate 5)
  gate  --run ... --phase gate|dev                               gates 0-4 of the 4-image phase / the 40-image pilot
  admit --run ...                                                the main phase is started only if this is PASS
  main  --run ...                                                after the main phase: counts against the earlier records
                                                                 (recorded, never a stop)

The checks are the functions of scripts/288 (the MT-GQA runs of this work), given this run's files: the arm table and
the earlier records come from <run>/final_ws.json, the request counts from the model's entry of the manifest.
Exit status 0 = PASS (or RECORDED), 3 = FAIL.  A recorded result is not judged again.  Nothing here loads a model.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_common as FC  # noqa: E402

RUN_PREFIX = {"l15": "final_ws_mtvqa_l15_", "next": "final_ws_mtvqa_next_"}


def load_288():
    name = "_final_ws_mtvqa_validate288"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/288_validate_final_ws_mtgqa.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


V = load_288()
V.RUN_PREFIX = RUN_PREFIX


def model_cfg(run, config=None):
    """The model's entry of scripts/249's config.json with this run's additions (final_ws.json)."""
    model = V.model_of(run)
    config = config or json.loads((Path(run) / "config.json").read_text())
    extra = json.loads((Path(run) / "final_ws.json").read_text())
    assert extra["model_key"] == model
    return dict(config["models"][model], **{k: extra[k] for k in ("gpu_copy_arms", "roles", "final", "earlier_records", "conditions_of")})


def state(run, phase):
    """scripts/288 ``state`` for a run directory of scripts/294 (one model of a two-model config)."""
    model = V.model_of(run)
    config = V.frozen(run)
    cfg = model_cfg(run, config)
    manifest = json.loads((run / "manifest.json").read_text())
    manifest["expected_requests"] = manifest["expected_requests"][model]
    sub = run / cfg["directory"]
    done = FC.read_json(sub / f"{phase}_execution_complete.json")
    if not done or done.get("status") != "PASS":
        raise SystemExit(f"{phase} is not complete")
    recs, commits = FC.committed(sub, phase)
    if len(recs) != manifest["expected_requests"][phase] or sorted(commits) != sorted(manifest["phase_images"][phase]):
        raise SystemExit("row set differs from the manifest")
    return model, config, cfg, manifest, sub, recs, commits


V.state = state      # scripts/288's judge / stage_main call it by this name


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("tests", "gate", "admit", "main"))
    ap.add_argument("--run", required=True)
    ap.add_argument("--phase", choices=("gate", "dev"))
    a = ap.parse_args()
    run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
    model = V.model_of(run)
    name = {"tests": "tests", "gate": a.phase, "admit": "admission", "main": "main_comparison"}[a.cmd]
    path = run / "gates" / f"{name}.json"
    if path.exists():
        doc = json.loads(path.read_text())
        print(json.dumps({"status": doc["status"], "recorded": True}))
    elif a.cmd == "tests":
        doc = V.stage_tests(run, V.frozen(run))
    elif a.cmd == "gate":
        doc = V.judge(run, a.phase)
    elif a.cmd == "admit":
        doc = V.stage_admit(run)
    else:
        doc = V.stage_main(run)
    if a.cmd == "admit":      # scripts/249's run_stage reads the admission of a model under this name
        target = run / "gates" / f"{model}_admission.json"
        if not target.exists():
            shutil.copyfile(path, target)
    sys.exit(0 if doc["status"] in ("PASS", "RECORDED") else 3)


if __name__ == "__main__":
    main()
