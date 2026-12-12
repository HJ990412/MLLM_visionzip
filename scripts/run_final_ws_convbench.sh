#!/bin/bash
# ConvBench x {LLaVA-NeXT-7b, LLaVA-1.5-7b}, re-measured in the final configuration (gpu_copy="worker_stream",
# every dtype conversion on the GPU): FullLoad, HyperInfer, Ours -- both models, detached.
# Contract: docs/final_ws_convbench_contract.md.
#
#   scripts/run_final_ws_convbench.sh results/final_ws_convbench_<UTC>
#
# The same command starts the run and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup); it prints where the PID file is and returns at once.
#
#   freeze -> pre-run estimate (expected hours and device writes -> prerun.json, status.json, driver.log)
#   -> existing tests (gate 5)
#   for LLaVA-NeXT, then LLaVA-1.5:
#     gate phase (4 conversations, 16 arms) -> gates 0-4
#     -> pilot (40 conversations, 16 arms; with the reference arms) -> gates 0-4 -> admission
#     -> main phase (577 conversations; FullLoad, HyperInfer, Ours alternated per conversation)
#     -> comparison with the earlier records (recorded; never a stop)
#     -> judgments (recorded judgment where the judge input is identical, the frozen judge otherwise) -> report
#
# A stage that already has its result is skipped; an interrupted request phase or judge run continues.
# A model whose gate FAILED: its main phase is not started, the report says why, the other model is still run.
# Exit status: 0 = done; 4 = done, with a model whose gate FAILED; 5 = the existing tests have a new failure;
#              1 = stopped on an error (continue with the same command).
#
# Files (results/<run name>/): status.json, driver.log, driver.pid, driver.lock, prerun.json, report.md
#   progress : cat results/<run name>/status.json
#   stop     : kill -TERM -- -$(cat results/<run name>/driver.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
RES=${1:?usage: scripts/run_final_ws_convbench.sh results/final_ws_convbench_<UTC>}
RES=${RES%/}
NAME=$(basename "$RES")
case "$RES" in
  results/final_ws_convbench_*) ;;
  *) echo "run must be results/final_ws_convbench_<UTC> (relative to the repository)"; exit 2;;
esac
mkdir -p "$RES"

# ---------------------------------------------------------------- detach
if [ "${FINAL_WS_DETACHED:-0}" != "1" ]; then
  FINAL_WS_DETACHED=1 setsid nohup "$SELF" "$RES" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi
[ "${FINAL_WS_CHAINED:-0}" = "1" ] && exec >> "$RES/driver.log" 2>&1      # called by scripts/run_final_ws_chain.sh

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/290_eval_final_ws_convbench.py; VAL=scripts/291_validate_final_ws_convbench.py
JUDGE=scripts/292_final_ws_convbench_judge.py; REP=scripts/293_report_final_ws_convbench.py
ST=scripts/llava_next_main_status.py
MODELS=${FINAL_WS_CONVBENCH_MODELS:-next llava15}
MAX_PHASE_STARTS=${FINAL_WS_MAX_PHASE_STARTS:-5}        # automatic restarts of an interrupted request phase inside one driver run
GPU_WAIT_POLLS=${FINAL_WS_GPU_WAIT_POLLS:-2880}         # x 30 s (24 h): a GPU stage waits until no other process computes on the GPU

exec 9> "$RES/driver.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another driver holds $RES/driver.lock (pid $(cat "$RES/driver.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/driver.pid"

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() { $PY $ST "$NAME" "$@" > /dev/null; }
ssd() { [ -e "$RES/config.json" ] && $PY $ST "$RES" --ssd-sample "$1" > /dev/null; }
report() {
  [ -e "$RES/config.json" ] || return 0
  log "START report"; $PY $REP --res "$RES"; local rc=$?; log "END report rc=$rc"
  [ $rc = 0 ] || status "last_error={\"stage\": \"report\", \"error\": \"report script rc=$rc (see driver.log)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  return $rc
}
fail() {   # fail <stage> <message> [exit status]: record and stop
  log "STOP $1: $2"
  status stage="stopped" stopped_at_stage="$1" driver_pid=null "last_error={\"stage\": \"$1\", \"error\": \"$2\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  ssd "driver_stop"
  log "DRIVER END rc=${3:-1}"
  exit "${3:-1}"
}
on_signal() {
  log "signal received: stopping"
  status stage="stopped_by_signal" "last_error={\"stage\": \"signal\", \"error\": \"driver received TERM/INT; continue with the same command\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  exit 130
}
trap on_signal TERM INT

log "DRIVER START pid $$ sid $(ps -o sid= -p $$ | tr -d ' ') pgid $(ps -o pgid= -p $$ | tr -d ' ') tty $(ps -o tty= -p $$ | tr -d ' ') boot $(cat /proc/sys/kernel/random/boot_id)"
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_final_ws_convbench.sh $RES\"}"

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

# ------------------------------------------------------- freeze, estimate
if [ ! -e "$RES/config.json" ]; then
  wait_gpu_free || fail freeze "the GPU stayed in use by another process"
  status stage="freeze"
  log "START freeze"; $PY $EVAL --res "$RES" --stage freeze; RC=$?; log "END freeze rc=$RC"
  [ $RC = 0 ] && [ -e "$RES/config.json" ] || fail freeze "freeze rc=$RC (see driver.log)"
fi
if [ ! -e "$RES/prerun_receipt.json" ]; then
  log "START prerun"; $PY $EVAL --res "$RES" --stage prerun; RC=$?; log "END prerun rc=$RC"
  [ $RC = 0 ] || fail prerun "the pre-run check did not pass (see $RES/prerun.json)"
  $PY $ST "$RES" --smart before > /dev/null
fi
estimate() {   # estimate <model>: the pre-run estimate of one combination, written to the log before it starts
  $PY -c "
import json,sys
m=json.load(open(sys.argv[1]))['models'][sys.argv[2]]
r,w,d=m['expected_requests'],m['expected_ssd_write'],m['expected_duration']
print('%s: requests %s (gate %s, pilot %s, main %s); expected %.1f h without the judge (judge: 0 to %.1f h, only for answers that differ from the earlier record); expected device writes %.3f TB (gate %.1f GB, pilot %.1f GB, main %.1f GB)' % (
  m['label'], format(sum(r.values()), ','), r['gate'], r['pilot'], r['main'], d['total_hours_without_judge'], d['judge_hours_upper_bound'],
  w['total_tb'], w['bytes']['gate']/1e9, w['bytes']['pilot']/1e9, w['bytes']['main']/1e9))" "$RES/prerun.json" "$1"
}
if [ -e "$RES/driver_invocations.jsonl" ]; then KIND=resume; else KIND=fresh; fi
echo "{\"at_utc\": \"$(date -u +%FT%TZ)\", \"driver_pid\": $$, \"kind\": \"$KIND\", \"boot_id\": \"$(cat /proc/sys/kernel/random/boot_id)\"}" >> "$RES/driver_invocations.jsonl"
ssd "driver_start_$KIND"
status stage="starting" driver_kind="$KIND" driver_invocations="$(wc -l < "$RES/driver_invocations.jsonl")"

gate_status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$RES/gates/$1.json" 2>/dev/null || echo MISSING; }

check() {   # check <gate file (below gates/)> <validator args...>: a recorded result is never judged again
  local name=$1; shift
  if [ "$(gate_status "$name")" = MISSING ]; then
    status stage="check:$name"
    log "START $name"; $PY $VAL "$@" --res "$RES"; log "END $name rc=$? status=$(gate_status "$name")"
    ssd "after_$(echo "$name" | tr / _)"
  else
    log "SKIP $name (recorded: $(gate_status "$name"))"
  fi
  [ "$(gate_status "$name")" = MISSING ] && fail "$name" "the check did not produce a result (see driver.log)"
  [ "$(gate_status "$name")" = PASS ]
}

phase() {   # phase <model> <name>: run or continue a request phase until it is complete
  local m=$1 ph=$2 n=0 rc=0
  if [ -e "$RES/$m/$ph/DONE.json" ]; then log "SKIP $m $ph phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    wait_gpu_free || return 3
    status stage="${m}_${ph}"
    log "START $m $ph phase (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $EVAL --res "$RES" --stage "$ph" --model "$m"; rc=$?
    log "END $m $ph phase rc=$rc"
    ssd "after_${m}_${ph}_phase"
    [ -e "$RES/$m/$ph/DONE.json" ] && return 0
    sleep 60
  done
  return 1
}

judge() {   # judge <model>
  local m=$1 n=0 rc=0
  if [ -e "$RES/judge/$m/DONE" ]; then log "SKIP $m judge (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    wait_gpu_free || return 3
    status stage="judge_${m}"
    log "START $m judge (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $JUDGE --res "$RES" --model "$m"; rc=$?
    log "END $m judge rc=$rc"
    ssd "after_${m}_judge"
    [ -e "$RES/judge/$m/DONE" ] && return 0
    sleep 60
  done
  return 1
}

# ----------------------------------------------------------------- tests
if ! check tests tests; then
  report
  fail tests "the existing tests have a new failure; nothing is measured (details: $RES/gates/tests.json)" 5
fi
status "gate_tests=PASS"

# ---------------------------------------------------------------- models
GATE_FAILED=0
for m in $MODELS; do
  log "PRE-RUN ESTIMATE $(estimate "$m")"
  if [ "$(gate_status "$m/admission")" = MISSING ]; then
    for ph in gate pilot; do
      phase "$m" "$ph" || fail "${m}_${ph}_phase" "the $ph phase of $m did not complete (rc=$?; see driver.log); continue with: scripts/run_final_ws_convbench.sh $RES"
      check "$m/gate_$ph" gate --model "$m" --scale "$ph" || break
    done
    status stage="${m}_admission"
    log "START $m admission"; $PY $VAL admit --model "$m" --res "$RES"; log "END $m admission rc=$? status=$(gate_status "$m/admission")"
  fi
  if [ "$(gate_status "$m/admission")" != PASS ]; then
    GATE_FAILED=1
    status "${m}_admission=FAIL" "${m}_main=not started"
    log "$m: a gate did not pass; the main phase of this combination is not started (details: $RES/gates/$m/ and $RES/report.md)"
    report
    continue
  fi
  status "${m}_admission=PASS" "${m}_main=admitted"
  report
  phase "$m" main || fail "${m}_main_phase" "the main phase of $m stopped before completion (rc=$?; see driver.log); continue with: scripts/run_final_ws_convbench.sh $RES"
  status "${m}_main=complete"
  [ -e "$RES/gates/$m/main_comparison.json" ] || { log "START $m main comparison"; $PY $VAL main --model "$m" --res "$RES"; log "END $m main comparison rc=$?"; }
  judge "$m" || fail "${m}_judge" "the judge run of $m did not complete (rc=$?; see driver.log); continue with: scripts/run_final_ws_convbench.sh $RES"
  status "${m}_judge=complete"
  report || fail report "the report script failed (see driver.log); continue with: scripts/run_final_ws_convbench.sh $RES"
done

ssd "driver_finish"
$PY $ST "$RES" --smart after > /dev/null
report || fail report "the report script failed (see driver.log); continue with: scripts/run_final_ws_convbench.sh $RES"
if [ $GATE_FAILED = 1 ]; then
  status stage="done_with_gate_failure" finished_utc="$(date -u +%FT%TZ)" driver_pid=null report="$RES/report.md"
  log "DRIVER END rc=4"
  exit 4
fi
status stage="done" finished_utc="$(date -u +%FT%TZ)" eta_utc="$(date -u +%FT%TZ)" eta_note="finished" driver_pid=null report="$RES/report.md"
log "DRIVER END rc=0"
exit 0
