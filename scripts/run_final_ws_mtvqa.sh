#!/bin/bash
# MT-VQA-v2-reconstructed-25k x one LLaVA model, re-measured in the final configuration (gpu_copy="worker_stream",
# every dtype conversion on the GPU): FullLoad, HyperInfer, Ours -- the whole combination, detached.
# Contract: docs/final_ws_mtvqa_contract.md.
#
#   scripts/run_final_ws_mtvqa.sh runs/final_ws_mtvqa_l15_<UTC>       (LLaVA-1.5-7B)
#   scripts/run_final_ws_mtvqa.sh runs/final_ws_mtvqa_next_<UTC>      (LLaVA-NeXT-7B)
#
# The same command starts the run and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup); it prints where the PID file is and returns at once.
#
#   freeze (expected hours and device writes -> prerun.json, status.json, driver.log) -> existing tests (gate 5)
#   -> gate phase (4 images, 16 arms) -> gates 0-4
#   -> dev phase (the 40 pilot images, 16 arms; the pilot with the reference arms) -> gates 0-4 -> pilot report
#   -> admission -> main phase (25,000 images; FullLoad, HyperInfer, Ours alternated per dialogue)
#   -> comparison with the earlier records (recorded; never a stop) -> report
#
# A stage that already has its result is skipped; an interrupted request phase continues (--resume): committed images
# are skipped, an interrupted image starts again at its first turn.
# Exit status: 0 = done; 4 = a gate FAILED: the main phase of this combination is not started, the report says why;
#              5 = the existing tests have a new failure; 1 = stopped on an error (continue with the same command).
#
# Files (results/<run name>/): status.json, driver.log, driver.pid, driver.lock, prerun.json, pilot_report.md, report.md
#   progress : cat results/<run name>/status.json          (completed requests, ETA, cumulative device writes)
#   stop     : kill -TERM -- -$(cat results/<run name>/driver.pid)      (or, at an image boundary: touch runs/<run name>/<llava15|llava_next>/STOP_REQUESTED)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
RUN=${1:?usage: scripts/run_final_ws_mtvqa.sh runs/final_ws_mtvqa_<l15|next>_<UTC>}
RUN=${RUN%/}
NAME=$(basename "$RUN")
case "$RUN" in
  runs/final_ws_mtvqa_l15_*)  m=l15;  DIR=llava15;    LABEL=LLaVA-1.5-7B ;;
  runs/final_ws_mtvqa_next_*) m=next; DIR=llava_next; LABEL=LLaVA-NeXT-7B ;;
  *) echo "run must be runs/final_ws_mtvqa_<l15|next>_<UTC> (relative to the repository)"; exit 2;;
esac
RES=results/$NAME
mkdir -p "$RES"

# ---------------------------------------------------------------- detach
if [ "${FINAL_WS_DETACHED:-0}" != "1" ]; then
  FINAL_WS_DETACHED=1 setsid nohup "$SELF" "$RUN" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi
[ "${FINAL_WS_CHAINED:-0}" = "1" ] && exec >> "$RES/driver.log" 2>&1      # called by scripts/run_final_ws_chain.sh

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/294_eval_final_ws_mtvqa.py; VAL=scripts/295_validate_final_ws_mtvqa.py; REP=scripts/296_report_final_ws_mtvqa.py
ST=scripts/llava_next_main_status.py
MAX_PHASE_STARTS=${FINAL_WS_MAX_PHASE_STARTS:-12}       # automatic restarts of an interrupted request phase inside one driver run
GPU_WAIT_POLLS=${FINAL_WS_GPU_WAIT_POLLS:-2880}         # x 30 s (24 h): a GPU stage waits until no other process computes on the GPU

exec 9> "$RES/driver.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another driver holds $RES/driver.lock (pid $(cat "$RES/driver.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/driver.pid"

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() { $PY $ST "$NAME" "$@" > /dev/null; }
ssd() { [ -e "$RUN/config.json" ] && $PY $ST "$RUN" --ssd-sample "$1" > /dev/null; }
report() {   # report <pilot|final>
  [ -e "$RUN/config.json" ] || return 0
  log "START report $1"; $PY $REP "$1" --run "$RUN"; local rc=$?; log "END report $1 rc=$rc"
  [ $rc = 0 ] || status "last_error={\"stage\": \"report_$1\", \"error\": \"report script rc=$rc (see driver.log)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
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
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null model="$LABEL" \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_final_ws_mtvqa.sh $RUN\"}"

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

# ------------------------------------------------------------------ freeze
if [ ! -e "$RUN/config.json" ]; then
  wait_gpu_free || fail freeze "the GPU stayed in use by another process"
  status stage="freeze"
  log "START freeze"; $PY $EVAL --run "$RUN" --stage freeze; RC=$?; log "END freeze rc=$RC"
  [ $RC = 0 ] && [ -e "$RUN/protection_before.json" ] || {
    [ -d "$RUN" ] && mv "$RUN" "${RUN}.incomplete_freeze_$(date -u +%Y%m%dT%H%M%SZ)"
    fail freeze "freeze rc=$RC (see driver.log)"; }
  $PY $ST "$RUN" --smart before > /dev/null
  KIND=fresh
  log "PRE-RUN ESTIMATE $($PY -c "
import json,sys
p=json.load(open(sys.argv[1])); m=sys.argv[2]
r=p['expected_requests'][m]; b=p['expected_ssd_write']['bytes'][m]
print('requests %s (gate %s, dev %s, main %s); expected %.1f h; expected device writes %.2f TB (gate %.1f GB, dev %.1f GB, main %.2f TB); free %.0f GiB' % (
  format(sum(r.values()), ','), r['gate'], r['dev'], r['main'], sum(p['expected_duration']['phase_hours'][m].values()) + 0.25,
  p['expected_ssd_write']['per_model_tb'][m], b['gate']/1e9, b['dev']/1e9, b['main']/1e12, p['free_space']['free_gib']))" "$RES/prerun.json" "$m")"
else
  KIND=resume
fi
$PY $ST "$RUN" --invocation $$ $KIND > /dev/null
rm -f "${RUN:?}/${DIR:?}/STOP_REQUESTED" "${RUN:?}/${DIR:?}"/NO_RETRY_*.json
ssd "driver_start_$KIND"
status stage="starting" driver_kind="$KIND" driver_invocations="$(wc -l < "$RUN/driver_invocations.jsonl")"

gate_status() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['status'])" "$RUN/gates/$1.json" 2>/dev/null || echo MISSING; }

check() {   # check <gate file name> <validator args...>: a recorded result is never judged again
  local name=$1; shift
  if [ "$(gate_status "$name")" = MISSING ]; then
    wait_gpu_free || fail "$name" "the GPU stayed in use by another process"
    status stage="$name"
    log "START $name"; $PY $VAL "$@" --run "$RUN"; log "END $name rc=$? status=$(gate_status "$name")"
    ssd "after_$name"
  else
    log "SKIP $name (recorded: $(gate_status "$name"))"
  fi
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
    [ -e "$sub/NO_RETRY_${ph}.json" ] && { log "the ${ph} phase stopped on an error that a restart would repeat ($sub/NO_RETRY_${ph}.json)"; return 4; }
    sleep 60
  done
  return 1
}

# ----------------------------------------------------------------- gates
if ! check tests tests; then
  report pilot
  fail tests "the existing tests have a new failure; nothing is measured (details: runs/$NAME/gates/tests.json)" 5
fi
if [ "$(gate_status admission)" = MISSING ]; then
  for ph in gate dev; do
    phase "$ph" || fail "${ph}_phase" "the $ph phase did not complete (rc=$?; see driver.log and runs/$NAME/$DIR/interruption_${ph}_*.json); continue with: scripts/run_final_ws_mtvqa.sh $RUN"
    check "$ph" gate --phase "$ph" || break
  done
  status stage="$m:admission"
  log "START admission"; $PY $VAL admit --run "$RUN"; log "END admission rc=$? status=$(gate_status admission)"
fi
report pilot
if [ "$(gate_status admission)" != PASS ]; then
  status "admission=FAIL" "main=not started"
  report final
  fail admission "a gate did not pass; the main phase of this combination is not started (details: runs/$NAME/gates/ and $RES/report.md)" 4
fi
status "admission=PASS" "main=admitted"
phase main; RC=$?
if [ $RC != 0 ]; then
  fail main_phase "the main phase stopped before completion (rc=$RC; see runs/$NAME/$DIR/interruption_main_*.json); continue with: scripts/run_final_ws_mtvqa.sh $RUN"
fi
status "main=complete"

# --------------------------------------------- recorded comparison, report
ssd "driver_finish"
log "START main comparison"; $PY $VAL main --run "$RUN"; log "END main comparison rc=$?"
$PY $ST "$RUN" --smart after > /dev/null
report final || fail report "the report script failed (see driver.log); continue with: scripts/run_final_ws_mtvqa.sh $RUN"
status stage="done" finished_utc="$(date -u +%FT%TZ)" eta_utc="$(date -u +%FT%TZ)" eta_note="finished" driver_pid=null report="$RES/report.md"
log "DRIVER END rc=0"
exit 0
