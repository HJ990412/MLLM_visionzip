#!/bin/bash
# MT-GQA x one model: Ours with the uniform 25 % layer budget -- the whole chain, detached.
# Contracts: docs/ours_uniform_mtgqa_next_contract.md, docs/ours_uniform_mtgqa_l15_contract.md.
#
#   scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_next_<UTC>      (LLaVA-NeXT-7B)
#   scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_l15_<UTC>       (LLaVA-1.5-7B)
#
# The same command starts the run and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup), so it does not depend on the terminal,
# the SSH connection or the session that typed it; it prints where the PID file is and returns at once.
#
#   freeze -> gate 6 (tests)
#   -> gate phase (4 images, 4 arms) -> question-independence stage -> gates 1-5
#   -> dev phase (DEV 40, 4 arms)    -> question-independence stage -> gates 1-5 (+ the pilot table, reported)
#   -> admission -> main (398 images, Ours) -> posthoc -> report
#
# Every stage decides by itself; nothing waits for a person.  A stage that already has its result is
# skipped; a request phase that was interrupted continues (--resume).  If a gate fails, the main phase
# is not started; the failure is written to status.json and report.md and the driver exits with 1.
#
# Files (results/<run name>/): status.json, driver.log, driver.pid, driver.lock, prerun.json, report.md
#   progress : cat results/<run name>/status.json
#   stop     : kill -TERM -- -$(cat results/<run name>/driver.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
RUN=${1:?usage: scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_<next|l15>_<UTC>}
RUN=${RUN%/}
NAME=$(basename "$RUN")
case "$RUN" in
  runs/ours_uniform_mtgqa_next_*) m=next; DIR=llava_next; LABEL=LLaVA-NeXT-7B ;;
  runs/ours_uniform_mtgqa_l15_*)  m=l15;  DIR=llava15;    LABEL=LLaVA-1.5-7B ;;
  *) echo "run must be runs/ours_uniform_mtgqa_<next|l15>_<UTC> (relative to the repository)"; exit 2;;
esac
RES=results/$NAME
mkdir -p "$RES"

# ---------------------------------------------------------------- detach
if [ "${OURS_UNIFORM_DETACHED:-0}" != "1" ]; then
  OURS_UNIFORM_DETACHED=1 setsid nohup "$SELF" "$RUN" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/252_eval_ours_uniform_mtgqa.py; VAL=scripts/253_validate_ours_uniform_mtgqa.py; REP=scripts/254_report_ours_uniform_mtgqa.py
ST=scripts/llava_next_main_status.py
MAX_PHASE_STARTS=${OURS_UNIFORM_MAX_PHASE_STARTS:-3}      # automatic restarts of an interrupted request phase inside one driver run
GPU_WAIT_POLLS=${OURS_UNIFORM_GPU_WAIT_POLLS:-480}        # x 30 s: how long a GPU stage waits for another process to leave the GPU

# ------------------------------------------------------------------ lock
exec 9> "$RES/driver.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another driver holds $RES/driver.lock (pid $(cat "$RES/driver.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/driver.pid"

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() { $PY $ST "$NAME" "$@"; }
ssd() { [ -e "$RUN/config.json" ] && $PY $ST "$RUN" --ssd-sample "$1"; }
report() {
  if [ -e "$RUN/config.json" ]; then
    log "START report"; $PY $REP --run "$RUN"; local rc=$?; log "END report rc=$rc"
    [ $rc = 0 ] && status report="$RES/report.md" || status "last_error={\"stage\": \"report\", \"error\": \"report script rc=$rc (see driver.log)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  fi
}
fail() {   # fail <stage> <message>: record and stop; the report is still written
  log "STOP $1: $2"
  status stage="stopped" stopped_at_stage="$1" "last_error={\"stage\": \"$1\", \"error\": \"$2\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  ssd "driver_stop"; report
  log "DRIVER END rc=1"
  exit 1
}
on_signal() {
  log "signal received: stopping"
  status stage="stopped_by_signal" "last_error={\"stage\": \"signal\", \"error\": \"driver received TERM/INT; continue with the same command\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  exit 130
}
trap on_signal TERM INT

log "DRIVER START pid $$ ppid $PPID sid $(ps -o sid= -p $$ | tr -d ' ') pgid $(ps -o pgid= -p $$ | tr -d ' ') tty $(ps -o tty= -p $$ | tr -d ' ') boot $(cat /proc/sys/kernel/random/boot_id)"
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null model="$LABEL" \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_ours_uniform_mtgqa.sh $RUN\"}"

wait_gpu_free() {   # a GPU stage starts only when no other process computes on the GPU (the harness aborts an image otherwise)
  local i=0 n
  while [ $i -lt "$GPU_WAIT_POLLS" ]; do
    n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | grep -c .)
    [ "$n" = 0 ] && return 0
    [ $i = 0 ] && { log "GPU is used by another process; waiting"; status stage="waiting_for_gpu"; }
    sleep 30; i=$((i + 1))
  done
  return 1
}

# ------------------------------------------------------------------ freeze
if [ ! -e "$RUN/config.json" ]; then
  wait_gpu_free || fail freeze "the GPU stayed in use by another process"
  status stage="freeze"
  log "START freeze"; $PY $EVAL --run "$RUN" --stage freeze; RC=$?; log "END freeze rc=$RC"
  [ $RC = 0 ] && [ -e "$RUN/protection_before.json" ] || {
    [ -d "$RUN" ] && mv "$RUN" "${RUN}.incomplete_freeze_$(date -u +%Y%m%dT%H%M%SZ)"
    fail freeze "freeze rc=$RC (see driver.log)"; }
  $PY $ST "$RUN" --smart before
  KIND=fresh
else
  KIND=resume
fi
$PY $ST "$RUN" --invocation $$ $KIND
rm -f "$RUN/$DIR/STOP_REQUESTED" "$RUN/$DIR"/NO_RETRY_*.json
ssd "driver_start_$KIND"
status stage="starting" driver_kind="$KIND" driver_invocations="$(wc -l < "$RUN/driver_invocations.jsonl")"

gate_status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$RUN/gates/$1.json" 2>/dev/null || echo MISSING; }

check() {   # check <gate file name> <stage args...>: run a gate stage once; a recorded result is never re-judged
  local name=$1; shift
  if [ "$(gate_status "$name")" = MISSING ]; then
    wait_gpu_free || fail "$name" "the GPU stayed in use by another process"
    status stage="$name"
    log "START $name"; $PY $VAL --run "$RUN" "$@"; log "END $name rc=$? status=$(gate_status "$name")"
    ssd "after_$name"
  else
    log "SKIP $name (recorded: $(gate_status "$name"))"
  fi
  # no result at all = the check itself broke (not a judged failure): stop, so that the same command retries it
  [ "$(gate_status "$name")" = MISSING ] && fail "$name" "the check did not produce a result (see driver.log)"
  [ "$(gate_status "$name")" = PASS ] || { status "gate_${name}=FAIL"; return 1; }
  status "gate_${name}=PASS"
}

phase() {   # phase <name>: run or continue a request phase until it is complete
  local ph=$1 n=0 rc=0 sub="$RUN/$DIR"
  if [ -e "$sub/${ph}_execution_complete.json" ]; then log "SKIP ${ph} phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    local resume=""; [ -d "$sub/$ph" ] && resume="--resume"
    wait_gpu_free || return 3
    status stage="$m:${ph}_phase"
    log "START ${ph} phase $resume (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $EVAL --run "$RUN" --stage "$ph" $resume; rc=$?
    log "END ${ph} phase rc=$rc"
    ssd "after_${ph}_phase"
    [ -e "$sub/${ph}_execution_complete.json" ] && return 0
    [ -e "$sub/STOP_REQUESTED" ] && { log "STOP_REQUESTED found"; return 2; }
    # an error that would repeat (token ids, image audit, storage, frozen files): no automatic restart
    [ -e "$sub/NO_RETRY_${ph}.json" ] && { log "the ${ph} phase stopped on an error that a restart would repeat ($sub/NO_RETRY_${ph}.json)"; return 4; }
    sleep 60
  done
  return 1
}

qindep() {   # qindep <phase>: the question-independence stage of a phase (GPU); its record is written once
  local ph=$1
  if [ -e "$RUN/gates/qindep_${ph}_evidence.json" ]; then log "SKIP qindep $ph (recorded)"; return 0; fi
  wait_gpu_free || return 3
  status stage="$m:qindep_${ph}"
  log "START qindep $ph"; $PY $EVAL --run "$RUN" --stage qindep --phase "$ph"; local rc=$?; log "END qindep $ph rc=$rc"
  ssd "after_qindep_${ph}"
  [ -e "$RUN/gates/qindep_${ph}_evidence.json" ]
}

# ----------------------------------------------------------------- gates
if ! check tests --stage tests; then
  fail tests "the existing tests have a new failure; nothing is measured (details: runs/$NAME/gates/tests.json)"
fi
if [ "$(gate_status admission)" = MISSING ]; then
  OK=1
  for ph in gate dev; do
    phase "$ph" || fail "${ph}_phase" "the $ph phase did not complete (see driver.log and runs/$NAME/$DIR/interruption_${ph}_*.json); continue with: scripts/run_ours_uniform_mtgqa.sh $RUN"
    qindep "$ph" || fail "qindep_${ph}" "the question-independence stage of the $ph phase did not produce its record (see driver.log); continue with: scripts/run_ours_uniform_mtgqa.sh $RUN"
    check "$ph" --stage "$ph" || { OK=0; break; }
  done
  status stage="$m:admission"
  log "START admission"; $PY $VAL --run "$RUN" --stage admit; log "END admission rc=$? status=$(gate_status admission)"
fi
if [ "$(gate_status admission)" != PASS ]; then
  status "admission=FAIL" "main=not started"
  fail admission "a gate did not pass; the main phase is not started (details: runs/$NAME/gates/ and report.md)"
fi
status "admission=PASS" "main=admitted"
phase main; RC=$?
if [ $RC != 0 ]; then
  fail main_phase "the main phase stopped before completion (rc=$RC; see runs/$NAME/$DIR/interruption_main_*.json); continue with: scripts/run_ours_uniform_mtgqa.sh $RUN"
fi
status "main=complete"

# ------------------------------------------------------- posthoc and report
ssd "driver_finish"
log "START posthoc"; $PY $VAL --run "$RUN" --stage posthoc; log "END posthoc rc=$?"
$PY $ST "$RUN" --smart after
report
status stage="done" finished_utc="$(date -u +%FT%TZ)" eta_utc="$(date -u +%FT%TZ)" eta_note="finished" driver_pid=null
log "DRIVER END rc=0"
exit 0
