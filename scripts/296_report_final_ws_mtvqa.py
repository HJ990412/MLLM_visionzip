#!/usr/bin/env python3
"""Report of an MT-VQA run in the final configuration (scripts/294):

  pilot --run runs/final_ws_mtvqa_<model>_<UTC>     results/<run>/pilot_report.md, pilot.json   (gate 4 images + pilot 40)
  final --run ...                                   results/<run>/report.md, arms.csv, paired.csv, report.json

The tables are the ones of the MT-GQA report (scripts/289, loaded here and given this dataset's description).  Quality
is the official ten-answer VQA score of this run's answers (the ``score`` of every row); the earlier values are
written next to it.  As in the earlier MT-VQA sections the same score of the lower-cased answer is added as an
auxiliary column (report only).  A measurement report: no verdict.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import final_ws_common as FC  # noqa: E402
from mmimpress.mtvqa25k.scorer import independent_score  # noqa: E402


def load_289():
    name = "_final_ws_mtvqa_report289"
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts/289_report_final_ws_mtgqa.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = load_289()
f, ci = FC.f, FC.ci
R.SPEC = {"dataset": "MT-VQA", "run_prefix": {"l15": "final_ws_mtvqa_l15_", "next": "final_ws_mtvqa_next_"},
          "quality": "followup VQA score (공식 ten-answer, %)", "quality_short": "VQA score", "quality_unit": "pp", "scale": 100.0, "digits": 2,
          "cluster": "이미지", "pilot_name": "파일럿 40장", "gate_name": "4장",
          "driver": "scripts/run_final_ws_mtvqa.sh", "contract": "docs/final_ws_mtvqa_contract.md",
          "code": "`scripts/294_eval_final_ws_mtvqa.py`, `scripts/295_validate_final_ws_mtvqa.py`, `scripts/296_report_final_ws_mtvqa.py`, "
                  "`scripts/final_ws_common.py`, `scripts/run_final_ws_mtvqa.sh` (표와 검사는 `scripts/288`, `scripts/289`의 함수)"}
SIDE = ("gpu_copy_arms", "roles", "final", "earlier_records", "conditions_of")


def record(r, cluster=None):
    """scripts/final_ws_common ``record`` plus the auxiliary score (the same scorer on the lower-cased answer)."""
    out = FC.record(r, cluster)
    out["lower"] = float(independent_score(r["prediction"].lower(), r["annotation"])["vqa_score"])
    return out


_committed, _memo = FC.committed, {}


def committed(base, phase, images=None, methods=None, convert=record):
    """scripts/final_ws_common ``committed`` with the auxiliary score; one read of a row set per report (25,000 images)."""
    key = (str(base), phase, None if images is None else frozenset(images), None if methods is None else frozenset(methods))
    if key not in _memo:
        recs, commits = _committed(base, phase, images, methods, convert)
        stamp = {}
        for r in recs.values():      # rows of the 2026-11-18 record carry no completion time: the time its image was committed
            if not r.get("at"):
                if r["image"] not in stamp:
                    stamp[r["image"]] = (Path(base) / phase / "images" / r["image"] / "COMMITTED.json").stat().st_mtime
                r["at"] = stamp[r["image"]]
        _memo[key] = (recs, commits)
    return _memo[key]


FC.committed = committed

_write_json = FC.write_json


def _finite(x):
    """A bootstrap ratio whose resampled denominator is zero (possible only with a handful of images) is written as null."""
    if isinstance(x, float) and not np.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_finite(v) for v in x]
    return x


def write_json(path, doc, *args, **kwargs):
    return _write_json(path, _finite(doc), *args, **kwargs)


FC.write_json = write_json
_base = R.base


def base(run):
    """scripts/289 ``base`` for a run directory of scripts/294: the model's entries of the two-model files."""
    B = _base(run)
    m = B["model"]
    extra = json.loads((B["run"] / "final_ws.json").read_text())
    B["cfg"] = dict(B["cfg"], **{k: extra[k] for k in SIDE})
    B["manifest"] = dict(B["manifest"], expected_requests=B["manifest"]["expected_requests"][m])
    pre = B["prerun"]
    if pre:
        hours = sum(pre["expected_duration"]["phase_hours"][m].values()) + 0.25
        B["prerun"] = dict(pre, expected_requests=pre["expected_requests"][m], expected_requests_total=sum(pre["expected_requests"][m].values()),
                           expected_duration=dict(pre["expected_duration"], total_hours=hours),
                           expected_ssd_write=dict(pre["expected_ssd_write"], bytes=pre["expected_ssd_write"]["bytes"][m],
                                                   total_tb=pre["expected_ssd_write"]["per_model_tb"][m]))
    return B


R.base = base


def lower_block(B, F):
    """The auxiliary metric of the main phase: per method (this run, earlier record) and the paired differences."""
    if F is None:
        return None, []
    cfg = B["cfg"]
    recs, _ = FC.committed(B["sub"], "main")
    old = R.earlier_cells(B, B["manifest"]["phase_images"]["main"])
    new = {m: FC.of_method(recs, a) for m, a in cfg["final"].items()}
    cells = dict(new, ReComp=old["ReComp"])
    mean = lambda c: float(100 * np.mean([x["lower"] for x in FC.followups(c)]))      # noqa: E731
    out = {"methods": {m: {"this_run": mean(new[m]) if m in new else None, "earlier": mean(old[m])} for m in FC.METHODS},
           "paired": {f"{a}-{b}": FC.paired(cells[a], cells[b], "lower", 100.0) for a, b in FC.QUALITY_PAIRS}}
    L = ["보조 지표(보고용): 답을 소문자로 바꿔 같은 공식 채점기로 잰 followup 점수. 공식 점수는 정답이 모두 같은 문항에서 대문자로 시작하는 답(\"No\")을 0점으로 준다(기존 MT-VQA 절과 같은 표기).", "",
         "| 방법 | 소문자화 점수 (이번 실행) | 소문자화 점수 (기존 기록) |", "|---|---:|---:|"]
    for m in FC.METHODS:
        v = out["methods"][m]
        L.append(f"| {m}{' (기존 기록)' if v['this_run'] is None else ''} | {f(v['this_run'], 2) if v['this_run'] is not None else '—'} | {f(v['earlier'], 2)} |")
    L += ["", "| 비교 (이미지 단위 bootstrap 95% CI) | 소문자화 점수 차이 (pp) |", "|---|---:|"]
    for (a, b) in FC.QUALITY_PAIRS:
        p = out["paired"][f"{a}-{b}"]
        L.append(f"| {a} − {b}{' (ReComp는 기존 기록)' if b == 'ReComp' else ''} | {ci(p['diff'], p['diff_ci95'], 2)} |")
    return out, L + [""]


def run_pilot(run):
    R.run_pilot(run)


def run_final(run):
    B = base(run)
    P, F = R.pilot(B), R.final(B)
    low, low_lines = lower_block(B, F)
    L = R.header(B) + ["## 결과", ""] + R.final_lines(B, F) + low_lines + R.pilot_lines(B, P) + ["## gate", ""] + R.gate_table(B) + [""]
    adm = B["gates"]["admission"]
    if adm:
        L += [f"admission: **{adm['status']}**" + (f" (FAIL: {', '.join(adm['failed'])})" if adm["status"] != "PASS" else ""), ""]
    L += R.cost_lines(B, P, F)
    L += [f"코드: {R.SPEC['code']} (`mmimpress/gpu_copy.py`는 62절의 파일 그대로). 드라이버 `{R.SPEC['driver']} runs/{B['name']}`.", ""]
    (B["res"] / "report.md").write_text("\n".join(L) + "\n")
    FC.write_json(B["res"] / "report.json", {"run": B["name"], "model": B["model"], "label": B["label"], "dataset": R.SPEC["dataset"], "spec": R.SPEC,
                                             "final": F, "lowercased_score": low, "pilot": P,
                                             "gates": {k: (v or {}).get("status") for k, v in B["gates"].items()},
                                             "prerun": {k: v for k, v in B["prerun"].items() if k not in ("smart", "l15_reused_rows")},
                                             "writes_bytes": R.writes(B), "written_at_utc": FC.utc()})
    if F is not None:
        R.write_csv(B, F)
    print(json.dumps({"report": str(B["res"] / "report.md"), "main_done": F is not None}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("pilot", "final"))
    ap.add_argument("--run", required=True)
    a = ap.parse_args()
    run = (ROOT / a.run if not Path(a.run).is_absolute() else Path(a.run)).resolve()
    (run_pilot if a.cmd == "pilot" else run_final)(run)


if __name__ == "__main__":
    main()
