#!/usr/bin/env python3
"""ConvBench run with the uniform Ours: the driver (started by scripts/run_convbench_uniform.sh, locked).

Runs every step as a subprocess, never waits for input and keeps <res>/status.json current.  A step that
already has its result is skipped, a request phase or a judge run that was interrupted continues, so the
same command continues after an interruption or a reboot.

  freeze -> pre-run checks (prerun.json, SMART) -> gate 6 (tests, both environments) -> gate 7 (judge check)
  for LLaVA-NeXT, then LLaVA-1.5:
      gate phase (4 conversations, 4 arms)  -> question-independence stage -> gates 1-5
      pilot (40 conversations, 4 arms)      -> question-independence stage -> gates 1-5; pilot table; inputs above 4096 (recorded)
      admission (gates 1-7)                 -> main (577 conversations, Ours) if admitted
      judge (every Ours answer of the model) -> report.md (intermediate)
  posthoc -> report.md

A gate that fails: the main phase of that model is not started, the failure and its cause are written to
status.json and report.md, nothing further is measured (the other model is not started either) and the driver
exits with 2.  Exit 0 only when every step of both models finished; 1 = an execution error (continue with the
same command).
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import convbench_uniform_common as UCC  # noqa: E402
import llava_next_main_status as STATUS  # noqa: E402

C = UCC.C
PY = C.PY
EVAL, VAL, JUDGE, REPORT = ("scripts/260_eval_convbench_uniform.py", "scripts/261_validate_convbench_uniform.py",
                            "scripts/262_convbench_uniform_judge.py", "scripts/263_report_convbench_uniform.py")
MAX_PHASE_STARTS = int(os.environ.get("CONVBENCH_UNIFORM_MAX_PHASE_STARTS", "5"))
GPU_WAIT_POLLS = 720      # x 30 s
JUDGE_SECONDS = 12911.0   # one fresh answer set (577 x 3 judgments) in the alignment run
STATE = {"child": None, "stop": False}


def log(msg):
    print(f"=== {C.utc()} {msg}", flush=True)


def on_signal(signum, frame):
    STATE["stop"] = True
    child = STATE["child"]
    if child is not None and child.poll() is None:
        try:
            child.terminate()
        except OSError:
            pass


def gpu_busy():
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], capture_output=True, text=True, timeout=60).stdout
        return bool(out.strip())
    except Exception:      # noqa: BLE001
        return False


class Driver:
    def __init__(self, res):
        self.res = Path(res).resolve()
        self.rel = C.res_rel(self.res)
        self.env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "PYTHONDONTWRITEBYTECODE": "1",
                    "PYTHONPATH": ".:scripts:tests", "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                    "IMPRESS_OFFICIAL_REPO": "/home/dblab/hj/_external_ref/HyperInfer"}
        self.errors = []

    # ---------------------------------------------------------------- utils
    def status(self, **fields):
        return STATUS.update(self.rel, **fields)

    def stopped(self):
        if STATE["stop"]:
            log("signal received: stopping")
            self.status(stage="stopped_by_signal", driver_pid=None,
                        last_error={"stage": "signal", "error": "driver received TERM/INT; continue with the same command", "at_utc": C.utc()})
            sys.exit(130)

    def run(self, step, cmd, gpu=False):
        """Run one subprocess step; returns its exit code.  Timing goes to driver_steps.jsonl."""
        self.stopped()
        if gpu:
            polls = 0
            while gpu_busy():
                if polls == 0:
                    log(f"{step}: the GPU is used by another process; waiting")
                    self.status(stage=f"waiting_for_gpu_before_{step}")
                if polls >= GPU_WAIT_POLLS:
                    return 97
                time.sleep(30); polls += 1
                self.stopped()
        log(f"START {step}: {' '.join(str(c) for c in cmd)}")
        started = time.time()
        STATE["child"] = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, env=self.env)
        while True:
            try:
                rc = STATE["child"].wait(timeout=5)
                break
            except subprocess.TimeoutExpired:
                if STATE["stop"]:
                    try:
                        STATE["child"].wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        STATE["child"].kill()
                    self.stopped()
        STATE["child"] = None
        seconds = time.time() - started
        C.append_jsonl(self.res / "driver_steps.jsonl", {"step": step, "started_utc": C.utc(started), "finished_utc": C.utc(), "seconds": seconds, "rc": rc,
                                                         "boot_id": C.boot_id()})
        STATUS.ssd_sample(self.rel, f"after_{step}")
        log(f"END {step} rc={rc} ({seconds:.0f} s)")
        self.stopped()
        return rc

    def gate_status(self, *parts):
        doc = C.read_json(self.res.joinpath("gates", *parts))
        return "MISSING" if doc is None else doc.get("status", "MISSING")

    def error(self, stage, message, **extra):
        e = {"stage": stage, "error": message, "at_utc": C.utc(), **extra}
        self.errors.append(e)
        log(f"ERROR {stage}: {message}")
        self.status(last_error=e)

    # ------------------------------------------------------------ estimates
    def estimate(self, step):
        """Seconds a step that has not finished is expected to take."""
        pre = C.read_json(self.res / "prerun.json") or {}
        sec = pre.get("expected_duration", {}).get("seconds", {})
        kind, _, model = step.partition(":")
        if kind in ("gate", "pilot", "main"):
            if C.phase_complete(self.res, model, kind) or self.gate_status(model, "admission.json") == "FAIL":
                return 0.0
            total = float(sec.get(model, {}).get(kind, 900))
            if kind == "main":
                done = len(list(C.phase_dir(self.res, model, "main").glob("conversations/*.json.gz")))
                return total * max(0, C.N_CONV - done) / C.N_CONV
            return total
        if kind == "judge":
            if (self.res / "judge" / model / "DONE").exists() or self.gate_status(model, "admission.json") == "FAIL":
                return 0.0
            return JUDGE_SECONDS
        return {"tests": 1200.0, "judge_check": 600.0, "posthoc": 120.0, "report": 120.0}.get(kind, 60.0)

    def plan(self):
        out = ["tests", "judge_check"]
        for m in C.MODELS:
            out += [f"gate:{m}", f"pilot:{m}", f"main:{m}", f"judge:{m}"]
        return out + ["posthoc", "report"]

    def begin(self, step, title):
        plan = self.plan()
        after = float(sum(self.estimate(s) for s in plan[plan.index(step) + 1:])) if step in plan else 0.0
        now = time.time()
        self.status(stage=step.replace(":", "_"), stage_title=title, estimated_seconds_after_this_stage=after,
                    eta_utc=C.utc(now + self.estimate(step) + after), eta_note="estimate; refined while a request phase or the judge is running")

    # --------------------------------------------------------------- phases
    def phase(self, model, phase):
        """Run or continue a request phase until it is complete.  True = complete."""
        if C.phase_complete(self.res, model, phase):
            log(f"SKIP {model} {phase} phase (complete)")
            return True
        self.begin(f"{phase}:{model}", f"{C.MODEL_NAME[model]} {phase} 단계")
        for n in range(1, MAX_PHASE_STARTS + 1):
            rc = self.run(f"{phase}:{model}", [PY, EVAL, "--res", self.res, "--stage", phase, "--model", model], gpu=True)
            if C.phase_complete(self.res, model, phase):
                return True
            log(f"{model} {phase} phase not complete after start {n} of at most {MAX_PHASE_STARTS} (rc={rc})")
            time.sleep(30)
        return False

    def qindep(self, model, phase):
        """The question-independence stage of a phase (GPU); its record is written once.  True = recorded."""
        path = self.res / "gates" / model / f"qindep_{phase}_evidence.json"
        for n in range(1, 3):
            if path.exists():
                return True
            self.status(stage=f"qindep_{phase}_{model}", stage_title=f"{C.MODEL_NAME[model]} {phase}: 질문 무관 확인")
            self.run(f"qindep_{phase}:{model}", [PY, EVAL, "--res", self.res, "--stage", "qindep", "--phase", phase, "--model", model], gpu=True)
        return path.exists()

    def scale(self, model, phase, label):
        """A request phase, its question-independence stage and its gate judgment.  Returns the gate status or "error"."""
        name = C.MODEL_NAME[model]
        gate = f"gate_{phase}.json"
        if self.gate_status(model, gate) == "MISSING":
            if not self.phase(model, phase):
                self.error(f"{phase}:{model}", f"{name}: the {label} phase did not complete (execution error, not a gate verdict); see driver.log")
                return "error"
            if not self.qindep(model, phase):
                self.error(f"qindep_{phase}:{model}", f"{name}: the question-independence stage of the {label} phase did not produce its record; see driver.log")
                return "error"
            self.run(f"gates_on_{phase}:{model}", [PY, VAL, "--res", self.res, "--stage", "gate", "--model", model, "--scale", phase])
        status = self.gate_status(model, gate)
        if status == "MISSING":
            self.error(f"gates_on_{phase}:{model}", "the gate check did not produce a result")
            return "error"
        return status

    def model_chain(self, model):
        """Gates, pilot, main and the judge of one model.  Returns "complete", "not_admitted" or "error"."""
        name = C.MODEL_NAME[model]
        res = self.res
        if self.gate_status(model, "admission.json") == "MISSING":
            common = self.gate_status("tests.json") == "PASS" and (
                ((C.read_json(res / "gates" / "judge_check.json") or {}).get("models") or {}).get(model, {}).get("status") == "PASS")
            if common:
                s = self.scale(model, "gate", "4-conversation gate")
                if s == "error":
                    return "error"
                if s == "PASS":
                    s = self.scale(model, "pilot", "pilot")
                    if s == "error":
                        return "error"
                    # inputs above 4096 tokens (recorded, not a condition)
                    if not (C.model_dir(res, model) / "overflow_selection.json").exists():
                        self.run(f"overflow_select:{model}", [PY, VAL, "--res", res, "--stage", "overflow-select", "--model", model])
                    sel = C.read_json(C.model_dir(res, model) / "overflow_selection.json")
                    if sel is not None and self.gate_status(model, "overflow.json") == "MISSING":
                        if sel["needed"] and s == "PASS" and not self.phase(model, "overflow"):
                            self.error(f"overflow:{model}", f"{name}: the two conversations with long inputs did not complete; recorded, the admission does not depend on it")
                        if not sel["needed"] or C.phase_complete(res, model, "overflow"):
                            self.run(f"overflow_check:{model}", [PY, VAL, "--res", res, "--stage", "overflow-check", "--model", model])
            self.run(f"admission:{model}", [PY, VAL, "--res", res, "--stage", "admit", "--model", model])
        admit = C.read_json(res / "gates" / model / "admission.json")
        if admit is None:
            self.error(f"admission:{model}", "no admission record")
            return "error"
        if admit["status"] != "PASS":
            reason = "; ".join(f"{k}={v}" for k, v in admit["parts"].items() if v != "PASS")
            self.status(**{f"{model}_gates": "FAIL", f"{model}_main": "not started",
                           f"{model}_gate_failure": {"parts": admit["parts"], "failed_gates": [{"where": g.get("where"), "gate": g.get("gate"),
                                                                                              "examples": g.get("examples", [])[:3]} for g in admit["failed_gates"]]}})
            self.error(f"admission:{model}", f"{name}: gates not passed ({reason}); the main phase is not started and nothing further is measured. "
                                             f"Details: {self.rel}/gates/{model}/ and report.md", gate_failure=True)
            return "not_admitted"
        self.status(**{f"{model}_gates": "PASS", f"{model}_main": "admitted"})
        if not self.phase(model, "main"):
            self.error(f"main:{model}", f"{name}: the main phase stopped before completion; continue with: {UCC.DRIVER} {self.rel}")
            self.status(**{f"{model}_main": "incomplete"})
            return "error"
        self.status(**{f"{model}_main": "complete"})
        if not (res / "judge" / model / "DONE").exists():
            self.begin(f"judge:{model}", f"{name} 판정 (Ours 답 전체)")
            for n in range(1, MAX_PHASE_STARTS + 1):
                self.run(f"judge:{model}", [PY, JUDGE, "--res", res, "--model", model], gpu=True)
                if (res / "judge" / model / "DONE").exists():
                    break
                time.sleep(30)
        if not (res / "judge" / model / "DONE").exists():
            self.error(f"judge:{model}", f"the judge run of {name} did not complete; continue with the same command")
            return "error"
        self.status(**{f"{model}_judge": "complete"})
        return "complete"

    # ------------------------------------------------------------------ main
    def main(self):
        res = self.res
        kind = "resume" if (res / "driver_invocations.jsonl").exists() else "fresh"
        C.append_jsonl(res / "driver_invocations.jsonl", {"at_utc": C.utc(), "at_unix": time.time(), "boot_id": C.boot_id(), "driver_pid": os.getpid(),
                                                          "kind": kind, "stage_at_start": STATUS.read(self.rel).get("stage")})
        STATUS.ssd_sample(self.rel, f"driver_start_{kind}")
        self.status(stage="starting", driver_pid=os.getpid(), driver_started_utc=C.utc(), driver_kind=kind,
                    driver_invocations=len(C.read_jsonl(res / "driver_invocations.jsonl")), last_error=None,
                    commands={"progress": f"cat {self.rel}/status.json", "stop": f"kill -TERM $(cat {self.rel}/driver.pid)",
                              "continue": f"{UCC.DRIVER} {self.rel}"})
        if STATUS.read(self.rel).get("first_started_utc") is None:
            self.status(first_started_utc=C.utc())

        # ---- freeze and pre-run checks
        if not (res / "config.json").exists():
            self.status(stage="freeze")
            if self.run("freeze", [PY, EVAL, "--res", res, "--stage", "freeze"]) != 0:
                self.error("freeze", "freeze failed; nothing was measured (see driver.log)")
                return self.finish(1)
        receipt = C.read_json(res / "prerun_receipt.json") or {}
        if receipt.get("status") != "PASS":
            self.status(stage="prerun")
            rc = self.run("prerun", [PY, EVAL, "--res", res, "--stage", "prerun"])
            if not (res / "smart_before.json").exists():
                C.atomic_json(res / "smart_before.json", STATUS.smart_snapshot())
            if rc != 0:
                self.error("prerun", f"the pre-run checks did not pass; nothing was measured (details: {self.rel}/prerun.json)")
                return self.finish(1)
        if not (res / "smart_before.json").exists():
            C.atomic_json(res / "smart_before.json", STATUS.smart_snapshot())

        # ---- gates common to both models: tests (6), judge check (7)
        if self.gate_status("tests.json") == "MISSING":
            self.begin("tests", "gate 6: 기존 테스트 (두 환경)")
            self.run("tests", [PY, VAL, "--res", res, "--stage", "tests"], gpu=True)
        if self.gate_status("tests.json") == "MISSING":
            self.error("tests.json", "gate 6 (tests) did not produce a result (execution error); the same command retries it")
            return self.finish(1)
        if self.gate_status("tests.json") == "PASS" and self.gate_status("judge_check.json") == "MISSING":
            self.begin("judge_check", "gate 7: 판정기 재현 확인")
            self.run("judge_check", [PY, JUDGE, "--res", res, "--check"], gpu=True)
            if self.gate_status("judge_check.json") == "MISSING":
                self.error("judge_check.json", "gate 7 (judge check) did not produce a result (execution error); the same command retries it")
                return self.finish(1)

        # ---- the two models, one after the other; a gate failure or an error stops the run there
        outcome = {}
        for model in C.MODELS:
            outcome[model] = self.model_chain(model)
            self.status(**{f"{model}_outcome": outcome[model]})
            if outcome[model] != "complete":
                break
            if model != C.MODELS[-1]:
                self.run(f"report_after:{model}", [PY, REPORT, "--res", res])

        complete = all(outcome.get(m) == "complete" for m in C.MODELS)
        gate_failed = any(o == "not_admitted" for o in outcome.values())
        hard_error = any(o == "error" for o in outcome.values())
        if not hard_error and not (res / "gates" / "posthoc.json").exists():
            self.begin("posthoc", "사후 확인: 기존 파일이 그대로인지")
            self.run("posthoc", [PY, VAL, "--res", res, "--stage", "posthoc"])
        return self.finish(0 if complete else (2 if gate_failed and not hard_error else 1), finished=not hard_error)

    def finish(self, rc, finished=False):
        res = self.res
        STATUS.ssd_sample(self.rel, "driver_finish")
        if finished or rc == 0:
            C.atomic_json(res / "smart_after.json", STATUS.smart_snapshot())
        outcome = {0: "done", 2: "done_with_gate_failure"}.get(rc, "stopped_on_error")
        if (res / "config.json").exists():
            self.status(stage="report", outcome=outcome)
            r = self.run("report", [PY, REPORT, "--res", res])
            if r == 0:
                self.status(report=f"{self.rel}/report.md")
            else:
                self.error("report", f"report script rc={r}")
                rc = rc or 1
        if rc == 0:
            self.status(stage="done", stage_title="모든 단계 종료", finished_utc=C.utc(), driver_pid=None, eta_utc=None, last_error=None)
        elif rc == 2:
            self.status(stage="done_with_gate_failure", stage_title="종료: gate 실패로 본실험을 시작하지 않음 (report.md 참조)", finished_utc=C.utc(), driver_pid=None,
                        eta_utc=None, last_error=self.errors[-1] if self.errors else None)
        else:
            self.status(stage="stopped_on_error", stage_title="오류로 멈춤: 같은 명령으로 이어서 실행할 수 있음", driver_pid=None, eta_utc=None,
                        last_error=self.errors[-1] if self.errors else None, errors=self.errors[-10:])
        log(f"DRIVER END rc={rc}")
        return rc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--res", type=Path, required=True)
    args = p.parse_args()
    signal.signal(signal.SIGTERM, on_signal)
    signal.signal(signal.SIGINT, on_signal)
    sys.exit(Driver(args.res).main())


if __name__ == "__main__":
    main()
