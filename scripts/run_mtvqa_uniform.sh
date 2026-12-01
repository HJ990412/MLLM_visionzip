#!/bin/bash
# MT-VQA(25k) with the uniform Ours -- LLaVA-1.5 (HyperInfer, Ours) then LLaVA-NeXT (ReComp, FullLoad, HyperInfer, Ours): the whole chain, detached.
# Contract: docs/mtvqa_uniform_contract.md.
#
#   scripts/run_mtvqa_uniform.sh runs/mtvqa_uniform_<UTC>
#
# The same command starts the run and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup) unless MTVQA_UNIFORM_DETACHED=1 (the chain runner sets it).
#
#   freeze -> tests -> tokens
#   -> LLaVA-1.5 : gate phase (4 images, 9 arms) -> question-independence stage -> gates -> dev phase (40 images, 9 arms)
#                  -> question-independence stage -> gates (+ pilot table) -> admission -> main (25,000 images, HyperInfer + Ours) -> report
#   -> LLaVA-NeXT: the same with 10 arms (also needs the tokens gate) -> main (25,000 images, ReComp + FullLoad + HyperInfer + Ours)
#   -> posthoc -> report
#
# Every stage decides by itself; nothing waits for a person.  A stage that already has its result is skipped; a request
# phase that was interrupted continues (--resume: committed images are kept, the interrupted image restarts at turn 1).
# If a gate fails, no further measurement is started: the failure is written to status.json and report.md and the driver
# exits with 1.  SMART values and the kernel write counter are recorded only (no automatic stop on them).
#
# Files (results/<run name>/): status.json, driver.log (or the chain's log), driver.pid, driver.lock, prerun.json, report.md
#   progress : cat results/<run name>/status.json
#   stop at an image boundary : touch runs/<run name>/<llava15|llava_next>/STOP_REQUESTED
#   stop now : kill -TERM -- -$(ps -o pgid= -p $(cat results/<run name>/driver.pid) | tr -d ' ')
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
RUN=${1:?usage: scripts/run_mtvqa_uniform.sh runs/mtvqa_uniform_<UTC>}
RUN=${RUN%/}
NAME=$(basename "$RUN")
case "$RUN" in runs/mtvqa_uniform_*) ;; *) echo "run must be runs/mtvqa_uniform_<UTC> (relative to the repository)"; exit 2;; esac
RES=results/$NAME
mkdir -p "$RES"

# ---------------------------------------------------------------- detach
if [ "${MTVQA_UNIFORM_DETACHED:-0}" != "1" ]; then
  MTVQA_UNIFORM_DETACHED=1 setsid nohup "$SELF" "$RUN" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/255_eval_mtvqa_uniform.py; VAL=scripts/256_validate_mtvqa_uniform.py; REP=scripts/257_report_mtvqa_uniform.py
ST=scripts/llava_next_main_status.py
MODELS="l15 next"
declare -A DIR=([next]=llava_next [l15]=llava15)
declare -A LABEL=([next]=LLaVA-NeXT-7B [l15]=LLaVA-1.5-7B)
MAX_PHASE_STARTS=${MTVQA_UNIFORM_MAX_PHASE_STARTS:-6}       # automatic restarts of an interrupted request phase inside one driver run
GPU_WAIT_POLLS=${MTVQA_UNIFORM_GPU_WAIT_POLLS:-720}         # x 30 s: how long a GPU stage waits for another process to leave the GPU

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
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"touch $RUN/<llava15|llava_next>/STOP_REQUESTED (image boundary)\", \"continue\": \"scripts/run_mtvqa_uniform.sh $RUN\"}"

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
for m in $MODELS; do rm -f "$RUN/${DIR[$m]}/STOP_REQUESTED" "$RUN/${DIR[$m]}"/NO_RETRY_*.json; done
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

phase() {   # phase <model> <name>: run or continue a request phase until it is complete
  local m=$1 ph=$2 n=0 rc=0 sub="$RUN/${DIR[$1]}"
  if [ -e "$sub/${ph}_execution_complete.json" ]; then log "SKIP $m ${ph} phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    local resume=""; [ -d "$sub/$ph" ] && resume="--resume"
    wait_gpu_free || return 3
    status stage="$m:${ph}_phase" model="${LABEL[$m]}"
    log "START $m ${ph} phase $resume (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $EVAL --run "$RUN" --model "$m" --stage "$ph" $resume; rc=$?
    log "END $m ${ph} phase rc=$rc"
    ssd "after_${m}_${ph}_phase"
    [ -e "$sub/${ph}_execution_complete.json" ] && return 0
    [ -e "$sub/STOP_REQUESTED" ] && { log "STOP_REQUESTED found"; return 2; }
    # an error that would repeat (token ids, image audit, storage, frozen files): no automatic restart
    [ -e "$sub/NO_RETRY_${ph}.json" ] && { log "the $m ${ph} phase stopped on an error that a restart would repeat ($sub/NO_RETRY_${ph}.json)"; return 4; }
    sleep 60
  done
  return 1
}

qindep() {   # qindep <model> <phase>: the question-independence stage of a phase (GPU); its record is written once
  local m=$1 ph=$2
  if [ -e "$RUN/gates/${m}_qindep_${ph}_evidence.json" ]; then log "SKIP $m qindep $ph (recorded)"; return 0; fi
  wait_gpu_free || return 3
  status stage="$m:qindep_${ph}"
  log "START $m qindep $ph"; $PY $EVAL --run "$RUN" --stage qindep --model "$m" --phase "$ph"; local rc=$?; log "END $m qindep $ph rc=$rc"
  ssd "after_${m}_qindep_${ph}"
  [ -e "$RUN/gates/${m}_qindep_${ph}_evidence.json" ]
}

# --------------------------------------------------- gates common to both models
if ! check tests --stage tests; then
  fail common_gates "the existing tests failed; no model is measured (details: runs/$NAME/gates/tests.json)"
fi
check tokens --stage tokens || fail tokens "the tokens gate did not pass; nothing is measured (details: runs/$NAME/gates/tokens.json)"

# ------------------------------------------------------------ per model
for m in $MODELS; do
  if [ "$(gate_status "${m}_admission")" = MISSING ]; then
    for ph in gate dev; do
      phase "$m" "$ph" || fail "${m}_${ph}_phase" "the $m $ph phase did not complete (see the log and runs/$NAME/${DIR[$m]}/interruption_${ph}_*.json); continue with: scripts/run_mtvqa_uniform.sh $RUN"
      qindep "$m" "$ph" || fail "${m}_qindep_${ph}" "the question-independence stage of the $m $ph phase did not produce its record; continue with: scripts/run_mtvqa_uniform.sh $RUN"
      check "${m}_${ph}" --stage "$ph" --model "$m" || break
    done
    status stage="$m:admission"
    log "START $m admission"; $PY $VAL --run "$RUN" --stage admit --model "$m"; log "END $m admission rc=$? status=$(gate_status "${m}_admission")"
  fi
  if [ "$(gate_status "${m}_admission")" != PASS ]; then
    status "admission_$m=FAIL" "main_$m=not started"
    fail "${m}_admission" "a gate of $m did not pass; no further measurement is started (details: runs/$NAME/gates/ and report.md)"
  fi
  status "admission_$m=PASS" "main_$m=admitted"
  phase "$m" main; RC=$?
  if [ $RC != 0 ]; then
    fail "${m}_main_phase" "the $m main phase stopped before completion (rc=$RC; see runs/$NAME/${DIR[$m]}/interruption_main_*.json); continue with: scripts/run_mtvqa_uniform.sh $RUN"
  fi
  status "main_$m=complete"
  report
done

# ------------------------------------------------------- posthoc and report
ssd "driver_finish"
log "START posthoc"; $PY $VAL --run "$RUN" --stage posthoc; log "END posthoc rc=$?"
$PY $ST "$RUN" --smart after
report
status stage="done" finished_utc="$(date -u +%FT%TZ)" eta_utc="$(date -u +%FT%TZ)" eta_note="finished" driver_pid=null
log "DRIVER END rc=0"
exit 0
