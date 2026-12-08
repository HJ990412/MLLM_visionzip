#!/bin/bash
# Qwen3-VL-8B x MT-GQA, third measurement: HyperInfer (KV-head rule) and Ours (layer-ordered read, blocking GPU copy as in LLaVA) -- the whole chain, detached.
# Contract: docs/qwen3_mtgqa_v3_contract.md.
#
#   scripts/run_qwen3_mtgqa_v3.sh runs/qwen3_mtgqa_v3_<UTC>
#
# The same command starts the run and, after an interruption or a reboot, continues it.  It
# re-executes itself in a new session (setsid + nohup), so it does not depend on the terminal or on
# the session that typed it; it prints where the PID file is and returns at once.
#
#   freeze -> tests -> logic -> gate phase (4 images, 14 arms) -> gates
#          -> dev phase (DEV 40, 14 arms) -> gates -> admission -> pilot report (+ estimate of the main run)
#          -> main phase (398 images, 2 arms) -> report
#
# A stage that already has its result is skipped; an interrupted request phase continues at the first
# image that is not committed.  If a gate fails, the main phase is not started and the failure is
# written to status.json.  QWEN3_STOP_BEFORE_MAIN=1 stops after the pilot report; the same command
# without it continues with the main phase.
#
# Files (results/<run name>/): status.json, driver.log, driver.pid, driver.lock, pilot_report.md, report.md
#   progress : cat results/<run name>/status.json
#   stop     : kill -TERM -- -$(cat results/<run name>/driver.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
RUN=${1:?usage: scripts/run_qwen3_mtgqa_v3.sh runs/qwen3_mtgqa_v3_<UTC>}
RUN=${RUN%/}
NAME=$(basename "$RUN")
case "$RUN" in runs/qwen3_mtgqa_v3_*) ;; *) echo "run must be runs/qwen3_mtgqa_v3_<UTC> (relative to the repository)"; exit 2;; esac
RES=results/$NAME
mkdir -p "$RES"

if [ "${QWEN3_DETACHED:-0}" != "1" ]; then
  QWEN3_DETACHED=1 setsid nohup "$SELF" "$RUN" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/273_eval_qwen3_mt_gqa_v3.py; VAL=scripts/274_validate_qwen3_mt_gqa_v3.py; REP=scripts/275_report_qwen3_mt_gqa_v3.py
ST=scripts/llava_next_main_status.py
MAX_PHASE_STARTS=${QWEN3_MAX_PHASE_STARTS:-3}
GPU_WAIT_POLLS=${QWEN3_GPU_WAIT_POLLS:-480}

exec 9> "$RES/driver.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another driver holds $RES/driver.lock (pid $(cat "$RES/driver.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/driver.pid"

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() { $PY $ST "$NAME" "$@"; }
ssd() { [ -e "$RUN/config.json" ] && $PY $ST "$RUN" --ssd-sample "$1" > /dev/null; }
fail() {
  log "STOP $1: $2"
  status stage="stopped" stopped_at_stage="$1" "last_error={\"stage\": \"$1\", \"error\": \"$2\", \"at_utc\": \"$(date -u +%FT%TZ)\"}" > /dev/null
  ssd "driver_stop"
  log "DRIVER END rc=1"
  exit 1
}
on_signal() {
  log "signal received: stopping"
  status stage="stopped_by_signal" "last_error={\"stage\": \"signal\", \"error\": \"driver received TERM/INT; continue with the same command\", \"at_utc\": \"$(date -u +%FT%TZ)\"}" > /dev/null
  exit 130
}
trap on_signal TERM INT

log "DRIVER START pid $$ sid $(ps -o sid= -p $$ | tr -d ' ') tty $(ps -o tty= -p $$ | tr -d ' ') boot $(cat /proc/sys/kernel/random/boot_id)"
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_qwen3_mtgqa_v3.sh $RUN\"}" > /dev/null

wait_gpu_free() {
  local i=0 n
  while [ $i -lt "$GPU_WAIT_POLLS" ]; do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    [ "$n" = 0 ] && return 0
    [ $i = 0 ] && { log "GPU is used by another process; waiting"; status stage="waiting_for_gpu" > /dev/null; }
    sleep 30; i=$((i + 1))
  done
  return 1
}

if [ ! -e "$RUN/config.json" ]; then
  status stage="freeze" > /dev/null
  log "START freeze"; $PY $EVAL freeze --run "$RUN"; RC=$?; log "END freeze rc=$RC"
  [ $RC = 0 ] && [ -e "$RUN/config.json" ] || fail freeze "freeze rc=$RC (see driver.log)"
fi
ssd "driver_start"

gate_status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$RUN/gates/$1.json" 2>/dev/null || echo MISSING; }

check() {   # check <gate file name> <stage>: a recorded result is never judged again
  local name=$1 stage=$2
  if [ "$(gate_status "$name")" = MISSING ]; then
    wait_gpu_free || fail "$name" "the GPU stayed in use by another process"
    status stage="$name" > /dev/null
    log "START $name"; $PY $VAL --run "$RUN" --stage "$stage"; log "END $name rc=$? status=$(gate_status "$name")"
  else
    log "SKIP $name (recorded: $(gate_status "$name"))"
  fi
  [ "$(gate_status "$name")" = MISSING ] && fail "$name" "the check did not produce a result (see driver.log)"
  [ "$(gate_status "$name")" = PASS ] || { status "gate_${name}=FAIL" > /dev/null; return 1; }
  status "gate_${name}=PASS" > /dev/null
}

phase() {   # phase <name>: run or continue a request phase until it is complete
  local ph=$1 n=0 rc=0
  if [ -e "$RUN/${ph}_complete.json" ]; then log "SKIP ${ph} phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    local resume=""; [ -d "$RUN/$ph" ] && resume="--resume"
    wait_gpu_free || return 3
    status stage="${ph}_phase" > /dev/null
    log "START ${ph} phase $resume (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $EVAL phase --run "$RUN" --phase "$ph" $resume; rc=$?
    log "END ${ph} phase rc=$rc"
    ssd "after_${ph}_phase"
    [ -e "$RUN/${ph}_complete.json" ] && return 0
    sleep 30
  done
  return 1
}

gate_fail() {
  log "gate $1 failed: the main phase is not started (runs/$NAME/gates/$1.json)"
  status stage="stopped_gate_fail" main="not started" "last_error={\"stage\": \"$1\", \"error\": \"gate FAIL; the main phase is not started (details: runs/$NAME/gates/$1.json)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}" > /dev/null
  ssd "driver_stop_gate_fail"
  log "DRIVER END rc=1"
  exit 1
}

if [ "$(gate_status admission)" != PASS ]; then
  check tests tests || gate_fail tests
  check logic logic || gate_fail logic
  phase gate || fail gate_phase "the gate phase did not complete (rc=$?; see driver.log); continue with: scripts/run_qwen3_mtgqa_v3.sh $RUN"
  check gate gate || gate_fail gate
  phase dev || fail dev_phase "the dev phase did not complete (rc=$?; see driver.log); continue with: scripts/run_qwen3_mtgqa_v3.sh $RUN"
  check dev dev || gate_fail dev
  status stage="admission" > /dev/null
  log "START admission"; $PY $VAL --run "$RUN" --stage admit; log "END admission rc=$? status=$(gate_status admission)"
  [ "$(gate_status admission)" = PASS ] || gate_fail admission
fi
status admission=PASS > /dev/null

if [ ! -e "$RES/pilot_report.md" ]; then
  log "START pilot report"; $PY $REP --run "$RUN" --pilot; RC=$?; log "END pilot report rc=$RC"
  [ $RC = 0 ] || fail pilot_report "pilot report rc=$RC (see driver.log)"
fi

if [ "${QWEN3_STOP_BEFORE_MAIN:-0}" = "1" ] && [ ! -e "$RUN/main_complete.json" ]; then
  status stage="pilot_done_main_not_started" driver_pid=null > /dev/null
  log "DRIVER END rc=0 (QWEN3_STOP_BEFORE_MAIN=1: the main phase is started by the same command without it)"
  exit 0
fi

phase main; RC=$?
[ $RC = 0 ] || fail main_phase "the main phase stopped before completion (rc=$RC; see driver.log); continue with: scripts/run_qwen3_mtgqa_v3.sh $RUN"
ssd "driver_finish"
log "START report"; $PY $REP --run "$RUN" --final; RC=$?; log "END report rc=$RC"
[ $RC = 0 ] || fail report "report rc=$RC (see driver.log)"
status stage="done" finished_utc="$(date -u +%FT%TZ)" report="$RES/report.md" driver_pid=null > /dev/null
log "DRIVER END rc=0"
exit 0
