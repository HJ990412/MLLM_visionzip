#!/bin/bash
# gpu_copy="main_thread" against "worker_stream": gate (4 images) and DEV (40 images) of three models, detached.
# Contract: docs/gpu_copy_contract.md.  There is no main phase.
#
#   scripts/run_gpu_copy.sh <TAG>            TAG = the UTC stamp of the chain, e.g. 20261208T080000Z
#
# The same command starts the chain and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup); it prints where the PID file is and returns at once.
#
#   existing tests (both environments) -> tests/test_gpu_copy.py (both environments) -> dtype conversion timing (recorded)
#   -> for each model (Qwen3-VL-8B, LLaVA-1.5-7B, LLaVA-NeXT-7B):
#        freeze -> gate phase (4 images) -> gates -> dev phase (DEV 40) -> gates
#   -> report
#
# A gate that fails stops the chain: later phases and the remaining models are not started.
# A stage that already has its result is skipped; an interrupted request phase continues (--resume).
#
# Runs   : runs/gpu_copy_mtgqa_{qwen3,l15,next}_<TAG>
# Files  : results/gpu_copy_mtgqa_<TAG>/{status.json, driver.log, driver.pid, driver.lock, gates/, report.md}
#   progress : cat results/gpu_copy_mtgqa_<TAG>/status.json     (a model's own progress: results/<run name>/status.json)
#   stop     : kill -TERM -- -$(cat results/gpu_copy_mtgqa_<TAG>/driver.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
TAG=${1:?usage: scripts/run_gpu_copy.sh <TAG>}
NAME=gpu_copy_mtgqa_$TAG
RES=results/$NAME
MODELS=${GPU_COPY_MODELS:-qwen3 l15 next}
mkdir -p "$RES/gates"

# ---------------------------------------------------------------- detach
if [ "${GPU_COPY_DETACHED:-0}" != "1" ]; then
  GPU_COPY_DETACHED=1 setsid nohup "$SELF" "$TAG" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts:tests OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export IMPRESS_OFFICIAL_REPO=/home/dblab/hj/_external_ref/HyperInfer
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
LLAVA=scripts/276_eval_gpu_copy_llava.py; QWEN=scripts/277_eval_gpu_copy_qwen3.py
VAL=scripts/278_validate_gpu_copy.py; REP=scripts/279_report_gpu_copy.py
ST=scripts/llava_next_main_status.py
MAX_PHASE_STARTS=${GPU_COPY_MAX_PHASE_STARTS:-3}
GPU_WAIT_POLLS=${GPU_COPY_GPU_WAIT_POLLS:-480}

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
  log "START report"; $PY $REP --chain "$TAG"; local rc=$?; log "END report rc=$rc"
  [ $rc = 0 ] && status report="$RES/report.md"
  return $rc
}
fail() {   # fail <stage> <message>: record and stop
  log "STOP $1: $2"
  status stage="stopped" stopped_at_stage="$1" driver_pid=null "last_error={\"stage\": \"$1\", \"error\": \"$2\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  log "DRIVER END rc=1"
  exit 1
}
gate_fail() {   # gate_fail <stage> <file>: a judged failure -- nothing after it is started
  log "gate $1 FAILED ($2): later phases and the remaining models are not started"
  status stage="stopped_gate_fail" stopped_at_stage="$1" driver_pid=null \
         "last_error={\"stage\": \"$1\", \"error\": \"gate FAIL; nothing after it was started (details: $2)\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  report
  log "DRIVER END rc=1"
  exit 1
}
on_signal() {
  log "signal received: stopping"
  status stage="stopped_by_signal" "last_error={\"stage\": \"signal\", \"error\": \"driver received TERM/INT; continue with the same command\", \"at_utc\": \"$(date -u +%FT%TZ)\"}"
  exit 130
}
trap on_signal TERM INT

log "DRIVER START pid $$ sid $(ps -o sid= -p $$ | tr -d ' ') tty $(ps -o tty= -p $$ | tr -d ' ') boot $(cat /proc/sys/kernel/random/boot_id) models: $MODELS"
status driver_pid=$$ driver_started_utc="$(date -u +%FT%TZ)" last_error=null models="$MODELS" \
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_gpu_copy.sh $TAG\"}"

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

phase() {   # phase <model> <run> <phase>: run or continue a request phase until it is complete
  local m=$1 run=$2 ph=$3 n=0 rc=0 done_file data_dir sub
  if [ "$m" = qwen3 ]; then
    done_file="$run/${ph}_complete.json"; data_dir="$run/$ph"
  else
    [ "$m" = next ] && sub="$run/llava_next" || sub="$run/llava15"
    done_file="$sub/${ph}_execution_complete.json"; data_dir="$sub/$ph"
    rm -f "$sub/STOP_REQUESTED" "$sub"/NO_RETRY_*.json
  fi
  if [ -e "$done_file" ]; then log "SKIP $m ${ph} phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    local resume=""; [ -d "$data_dir" ] && resume="--resume"
    wait_gpu_free || return 3
    status stage="$m:${ph}_phase" current_run="$run"
    log "START $m ${ph} phase $resume (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    if [ "$m" = qwen3 ]; then $PY $QWEN phase --run "$run" --phase "$ph" $resume; rc=$?
    else $PY $LLAVA --run "$run" --stage "$ph" $resume; rc=$?; fi
    log "END $m ${ph} phase rc=$rc"
    ssd "$run" "after_${ph}_phase"
    [ -e "$done_file" ] && return 0
    if [ "$m" != qwen3 ] && [ -e "$sub/NO_RETRY_${ph}.json" ]; then
      log "the ${ph} phase stopped on an error that a restart would repeat ($sub/NO_RETRY_${ph}.json)"; return 4
    fi
    sleep 30
  done
  return 1
}

# ----------------------------------------------------------- gate e (tests)
check tests "$RES/gates/tests.json" tests --out "$RES/gates" || gate_fail tests "$RES/gates/tests.json"
check logic "$RES/gates/logic.json" logic --out "$RES/gates" || gate_fail logic "$RES/gates/logic.json"
if [ ! -e "$RES/gates/dtype_conversion.json" ]; then      # recorded, not a gate
  wait_gpu_free || fail dtype "the GPU stayed in use by another process"
  log "START dtype conversion timing"; $PY $VAL dtype --out "$RES/gates"; log "END dtype conversion timing rc=$?"
fi

# ------------------------------------------------------------------ models
for m in $MODELS; do
  RUN=runs/gpu_copy_mtgqa_${m}_$TAG
  if [ ! -e "$RUN/config.json" ]; then
    wait_gpu_free || fail "$m:freeze" "the GPU stayed in use by another process"
    status stage="$m:freeze" current_run="$RUN"
    log "START $m freeze"
    if [ "$m" = qwen3 ]; then $PY $QWEN freeze --run "$RUN"; RC=$?
    else $PY $LLAVA --run "$RUN" --stage freeze; RC=$?; fi
    log "END $m freeze rc=$RC"
    [ $RC = 0 ] && [ -e "$RUN/config.json" ] || {
      [ -d "$RUN" ] && mv "$RUN" "${RUN}.incomplete_freeze_$(date -u +%Y%m%dT%H%M%SZ)"
      fail "$m:freeze" "freeze rc=$RC (see driver.log)"; }
  fi
  ssd "$RUN" "driver_start"
  for ph in gate dev; do
    phase "$m" "$RUN" "$ph" || fail "$m:${ph}_phase" "the $ph phase of $m did not complete (rc=$?; see driver.log); continue with: scripts/run_gpu_copy.sh $TAG"
    check "${m}_${ph}" "$RUN/gates/$ph.json" gate --run "$RUN" --phase "$ph" || gate_fail "${m}_${ph}" "$RUN/gates/$ph.json"
  done
  status "model_${m}=complete"
done

report || fail report "the report script failed (see driver.log)"
status stage="done" finished_utc="$(date -u +%FT%TZ)" driver_pid=null
log "DRIVER END rc=0"
exit 0
