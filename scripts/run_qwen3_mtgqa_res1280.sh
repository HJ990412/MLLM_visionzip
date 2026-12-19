#!/bin/bash
# Qwen3-VL-8B x MT-GQA, final configuration (gpu_copy="worker_stream"), the 1,280-token setting S-1280 -- the whole chain, detached.
# Contract: docs/qwen3_mtgqa_res1280_contract.md.  This file is scripts/run_qwen3_mtgqa_res.sh with the script names, the setting
# list (s1280 only) and the default number of phase starts (12 instead of 3) changed.
#
#   scripts/run_qwen3_mtgqa_res1280.sh <TAG>            TAG = the UTC stamp of the chain, e.g. 20261210T050000Z
#
# The same command starts the chain and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup); it prints where the PID file is and returns at once.
#
#   existing tests (both environments)
#   -> for the setting (S-1280):
#        freeze -> gate phase (4 images, 14 arms) -> gates -> dev phase (DEV 40, 14 arms) -> gates -> admission
#        -> pilot report (+ estimate of the main phase: hours, device writes) -> main phase (398 images, 4 arms)
#   -> report
#
# A setting whose gate fails gets no main phase; the failure is recorded and reported, and the chain goes on with the
# next setting.  A stage that already has its result is skipped; an interrupted request phase continues at the first
# image that is not committed (--resume).  QWEN3_RES_STOP_BEFORE_MAIN=1 stops a setting after its pilot report.
#
# Runs   : runs/qwen3_mtgqa_res_s1280_<TAG>
# Files  : results/qwen3_mtgqa_res_<TAG>/{status.json, driver.log, driver.pid, driver.lock, gates/tests.json, report.md, arms.csv, paired.csv}
#          results/<run name>/{status.json, prerun.json, pilot_report.md}
#   progress : cat results/qwen3_mtgqa_res_<TAG>/status.json     (a setting's own progress: results/<run name>/status.json)
#   stop     : kill -TERM -- -$(cat results/qwen3_mtgqa_res_<TAG>/driver.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
TAG=${1:?usage: scripts/run_qwen3_mtgqa_res1280.sh <TAG>}
NAME=qwen3_mtgqa_res_$TAG
RES=results/$NAME
SETTINGS=${QWEN3_RES_SETTINGS:-s1280}
mkdir -p "$RES/gates"

# ---------------------------------------------------------------- detach
if [ "${QWEN3_RES_DETACHED:-0}" != "1" ]; then
  QWEN3_RES_DETACHED=1 setsid nohup "$SELF" "$TAG" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/298_eval_qwen3_mt_gqa_res1280.py; VAL=scripts/299_validate_qwen3_mt_gqa_res1280.py; REP=scripts/300_report_qwen3_mt_gqa_res1280.py
ST=scripts/llava_next_main_status.py
MAX_PHASE_STARTS=${QWEN3_RES_MAX_PHASE_STARTS:-12}
GPU_WAIT_POLLS=${QWEN3_RES_GPU_WAIT_POLLS:-960}

exec 9> "$RES/driver.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another driver holds $RES/driver.lock (pid $(cat "$RES/driver.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/driver.pid"

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() { $PY $ST "$NAME" "$@" > /dev/null; }
ssd() { [ -e "$1/config.json" ] && $PY $ST "$1" --ssd-sample "$2" > /dev/null; }
report() {
  log "START report"; $PY $REP final --chain "$TAG"; local rc=$?; log "END report rc=$rc"
  [ $rc = 0 ] && status report="$RES/report.md"
  return $rc
}
fail() {   # fail <stage> <message>: record and stop
  log "STOP $1: $2"
  status stage="stopped" stopped_at_stage="$1" driver_pid=null "last_error={\"stage\": \"$1\", \"error\": \"$2\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  log "DRIVER END rc=1"
  exit 1
}
on_signal() {
  log "signal received: stopping"
  status stage="stopped_by_signal" "last_error={\"stage\": \"signal\", \"error\": \"driver received TERM/INT; continue with the same command\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  exit 130
}
trap on_signal TERM INT

log "DRIVER START pid $$ sid $(ps -o sid= -p $$ | tr -d ' ') tty $(ps -o tty= -p $$ | tr -d ' ') boot $(cat /proc/sys/kernel/random/boot_id) settings: $SETTINGS"
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null settings="$SETTINGS" \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_qwen3_mtgqa_res1280.sh $TAG\"}"

wait_gpu_free() {   # a GPU stage starts only when no other process computes on the GPU
  local i=0 n
  while [ $i -lt "$GPU_WAIT_POLLS" ]; do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    [ "$n" = 0 ] && return 0
    [ $i = 0 ] && { log "GPU is used by another process; waiting"; status stage="waiting_for_gpu"; }
    sleep 30; i=$((i + 1))
  done
  return 1
}

gate_status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$1" 2>/dev/null || echo MISSING; }

check() {   # check <label> <result file> <validator args...>: a recorded result is never judged again
  local label=$1 file=$2; shift 2
  if [ "$(gate_status "$file")" = MISSING ]; then
    wait_gpu_free || fail "$label" "the GPU stayed in use by another process"
    status stage="$label"
    log "START $label"; $PY $VAL "$@"; log "END $label rc=$? status=$(gate_status "$file")"
  else
    log "SKIP $label (recorded: $(gate_status "$file"))"
  fi
  [ "$(gate_status "$file")" = MISSING ] && fail "$label" "the check did not produce a result (see driver.log)"
  [ "$(gate_status "$file")" = PASS ] || { status "gate_${label}=FAIL"; return 1; }
  status "gate_${label}=PASS"
}

phase() {   # phase <setting> <run> <phase>: run or continue a request phase until it is complete
  local s=$1 run=$2 ph=$3 n=0 rc=0
  if [ -e "$run/${ph}_complete.json" ]; then log "SKIP $s ${ph} phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    local resume=""; [ -d "$run/$ph" ] && resume="--resume"
    wait_gpu_free || return 3
    status stage="$s:${ph}_phase" current_run="$run"
    log "START $s ${ph} phase $resume (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $EVAL phase --run "$run" --phase "$ph" $resume; rc=$?
    log "END $s ${ph} phase rc=$rc"
    ssd "$run" "after_${ph}_phase"
    [ -e "$run/${ph}_complete.json" ] && return 0
    sleep 30
  done
  return 1
}

# -------------------------------------------------------------------- tests
if ! check tests "$RES/gates/tests.json" tests --out "$RES/gates"; then
  log "existing tests FAILED ($RES/gates/tests.json): no setting is started"
  status stage="stopped_gate_fail" stopped_at_stage="tests" driver_pid=null \
         "last_error={\"stage\": \"tests\", \"error\": \"gate FAIL; no setting was started (details: $RES/gates/tests.json)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  report
  log "DRIVER END rc=1"
  exit 1
fi

# ----------------------------------------------------------------- settings
for s in $SETTINGS; do
  RUN=runs/qwen3_mtgqa_res_${s}_$TAG
  if [ ! -e "$RUN/config.json" ]; then
    wait_gpu_free || fail "$s:freeze" "the GPU stayed in use by another process"
    status stage="$s:freeze" current_run="$RUN"
    log "START $s freeze"; $PY $EVAL freeze --run "$RUN"; RC=$?; log "END $s freeze rc=$RC"
    [ $RC = 0 ] && [ -e "$RUN/config.json" ] || {
      [ -d "$RUN" ] && mv "$RUN" "${RUN}.incomplete_freeze_$(date -u +%Y%m%dT%H%M%SZ)"
      fail "$s:freeze" "freeze rc=$RC (see driver.log)"; }
  fi
  ssd "$RUN" "driver_start"
  admitted=1
  if [ "$(gate_status "$RUN/gates/admission.json")" != PASS ]; then
    for ph in gate dev; do
      phase "$s" "$RUN" "$ph" || fail "$s:${ph}_phase" "the $ph phase of $s did not complete (rc=$?; see driver.log); continue with: scripts/run_qwen3_mtgqa_res1280.sh $TAG"
      if ! check "${s}_${ph}" "$RUN/gates/$ph.json" gate --run "$RUN" --phase "$ph"; then admitted=0; break; fi
    done
    if [ $admitted = 1 ]; then
      check "${s}_admission" "$RUN/gates/admission.json" admit --run "$RUN" --tests "$RES/gates/tests.json" || admitted=0
    fi
  fi
  if [ $admitted != 1 ]; then
    log "$s: a gate FAILED -- the main phase of this setting is not started (details: $RUN/gates/)"
    status "setting_${s}=gate_fail_main_not_started" \
           "last_error={\"stage\": \"$s\", \"error\": \"gate FAIL; the main phase of this setting was not started (details: $RUN/gates/)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
    ssd "$RUN" "gate_fail"
    continue
  fi
  if [ ! -e "results/$(basename "$RUN")/pilot_report.md" ]; then
    log "START $s pilot report"; $PY $REP pilot --run "$RUN"; RC=$?; log "END $s pilot report rc=$RC"
    [ $RC = 0 ] || fail "$s:pilot_report" "pilot report rc=$RC (see driver.log)"
  fi
  status "setting_${s}=admitted" "pilot_report_${s}=results/$(basename "$RUN")/pilot_report.md"
  if [ "${QWEN3_RES_STOP_BEFORE_MAIN:-0}" = "1" ] && [ ! -e "$RUN/main_complete.json" ]; then
    log "$s: QWEN3_RES_STOP_BEFORE_MAIN=1 -- the main phase is started by the same command without it"
    status "setting_${s}=pilot_done_main_not_started"
    continue
  fi
  phase "$s" "$RUN" main || fail "$s:main_phase" "the main phase of $s stopped before completion (rc=$?; see driver.log); continue with: scripts/run_qwen3_mtgqa_res1280.sh $TAG"
  ssd "$RUN" "main_finish"
  status "setting_${s}=complete"
done

report || fail report "the report script failed (see driver.log)"
status stage="done" finished_utc="$(date -u +%FT%TZ)" driver_pid=null
log "DRIVER END rc=0"
exit 0
