#!/bin/bash
# Static against dynamic identification of visual tokens (accuracy / recall only), detached.
# Contract: docs/static_vs_dynamic_contract.md.
#
#   scripts/run_static_vs_dynamic.sh <TAG>       TAG = the UTC stamp of the run, e.g. 20261209T120000Z
#
# The same command starts the chain and, after an interruption or a reboot, continues it.
# It re-executes itself in a new session (setsid + nohup); it prints where the PID file is and returns at once.
#
#   freeze -> tests (gate h, both environments)
#   -> LLaVA-1.5: gate phase (4 images) -> gates -> DEV phase (40 images) -> gates
#   -> LLaVA-NeXT: the same
#   -> estimate of the main-phase time per model (written before the main phase)
#   -> main phase (398 images): LLaVA-1.5 -> LLaVA-NeXT, recorded checks
#   -> report
#
# A gate that fails stops the chain: the main phase and the remaining model are not started.
# A stage that already has its result is skipped; an interrupted request phase continues (--resume) from the
# first image that was not committed.  A GPU stage starts only when no other process computes on the GPU.
#
# Run    : runs/static_vs_dynamic_<TAG>
# Files  : results/static_vs_dynamic_<TAG>/{status.json, driver.log, driver.pid, driver.lock, estimate.json, report.md}
#   progress : cat results/static_vs_dynamic_<TAG>/status.json
#   stop     : kill -TERM -- -$(cat results/static_vs_dynamic_<TAG>/driver.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
TAG=${1:?usage: scripts/run_static_vs_dynamic.sh <TAG>}
NAME=static_vs_dynamic_$TAG
RUN=runs/$NAME
RES=results/$NAME
MODELS=${STATIC_DYNAMIC_MODELS:-l15 next}
mkdir -p "$RES"

# ---------------------------------------------------------------- detach
if [ "${STATIC_DYNAMIC_DETACHED:-0}" != "1" ]; then
  STATIC_DYNAMIC_DETACHED=1 setsid nohup "$SELF" "$TAG" >> "$RES/driver.log" 2>&1 < /dev/null &
  echo "driver started in a new session (pid file $RES/driver.pid, log $RES/driver.log, status $RES/status.json)"
  exit 0
fi

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=.:scripts OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python
EVAL=scripts/280_eval_static_vs_dynamic.py
VAL=scripts/281_validate_static_vs_dynamic.py
REP=scripts/282_report_static_vs_dynamic.py
ST=scripts/llava_next_main_status.py
MAX_PHASE_STARTS=${STATIC_DYNAMIC_MAX_PHASE_STARTS:-3}
GPU_WAIT_POLLS=${STATIC_DYNAMIC_GPU_WAIT_POLLS:-5760}      # 30 s each: up to 48 h for another measurement to finish

exec 9> "$RES/driver.lock"
if ! flock -n 9; then
  echo "$(date -u +%FT%TZ) another driver holds $RES/driver.lock (pid $(cat "$RES/driver.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/driver.pid"

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() { $PY $ST "$NAME" "$@" > /dev/null; }
report() {
  log "START report"; $PY $REP --run "$RUN"; local rc=$?; log "END report rc=$rc"   # status.json still names the stage that led here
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
  log "gate $1 FAILED ($2): the main phase and the remaining model are not started"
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
       "commands={\"progress\": \"cat $RES/status.json\", \"stop\": \"kill -TERM -- -\$(cat $RES/driver.pid)\", \"continue\": \"scripts/run_static_vs_dynamic.sh $TAG\"}"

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

phase() {   # phase <model> <phase>: run or continue a request phase until it is complete
  local m=$1 ph=$2 n=0 rc=0 sub
  [ "$m" = next ] && sub="$RUN/llava_next" || sub="$RUN/llava15"
  if [ -e "$sub/${ph}_complete.json" ]; then log "SKIP $m ${ph} phase (complete)"; return 0; fi
  while [ $n -lt "$MAX_PHASE_STARTS" ]; do
    n=$((n + 1))
    local resume=""; [ -d "$sub/$ph" ] && resume="--resume"
    wait_gpu_free || return 3
    status stage="$m:${ph}_phase"
    log "START $m ${ph} phase $resume (start $n of at most $MAX_PHASE_STARTS in this driver run)"
    $PY $EVAL phase --run "$RUN" --model "$m" --phase "$ph" $resume; rc=$?
    log "END $m ${ph} phase rc=$rc"
    [ -e "$sub/${ph}_complete.json" ] && return 0
    sleep 30
  done
  return 1
}

# ------------------------------------------------------------------ freeze
if [ ! -e "$RUN/config.json" ]; then
  status stage="freeze"
  log "START freeze"; $PY $EVAL freeze --run "$RUN"; RC=$?; log "END freeze rc=$RC"
  [ $RC = 0 ] && [ -e "$RUN/config.json" ] || fail freeze "freeze rc=$RC (see driver.log)"
fi

# ------------------------------------------------------------ gate h (tests)
check tests "$RUN/gates/tests.json" tests --run "$RUN" || gate_fail tests "$RUN/gates/tests.json"

# ------------------------------------------------- gate and DEV phases, gates
for m in $MODELS; do
  for ph in gate dev; do
    phase "$m" "$ph" || fail "$m:${ph}_phase" "the $ph phase of $m did not complete (rc=$?; see driver.log); continue with: scripts/run_static_vs_dynamic.sh $TAG"
    check "${m}_${ph}" "$RUN/gates/${m}_${ph}.json" gate --run "$RUN" --model "$m" --phase "$ph" || gate_fail "${m}_${ph}" "$RUN/gates/${m}_${ph}.json"
  done
done

# ------------------------------------------- expected time of the main phase
if [ ! -e "$RUN/estimate.json" ]; then
  log "START estimate"; $PY $EVAL estimate --run "$RUN"; RC=$?; log "END estimate rc=$RC"
  [ $RC = 0 ] || fail estimate "the estimate failed (see driver.log)"
fi
status "estimate=$(cat "$RUN/estimate.json" | $PY -c "import json,sys; d=json.load(sys.stdin); print(json.dumps({m: round(v['expected_main_hours'], 2) for m, v in d['models'].items()}))")"

# -------------------------------------------------------------- main phase
for m in $MODELS; do
  phase "$m" main || fail "$m:main_phase" "the main phase of $m did not complete (rc=$?; see driver.log); continue with: scripts/run_static_vs_dynamic.sh $TAG"
  if [ ! -e "$RUN/gates/${m}_main_record.json" ]; then
    log "START $m recorded checks"; $PY $VAL record --run "$RUN" --model "$m"; log "END $m recorded checks rc=$?"
  fi
  status "model_${m}=main_complete"
done

report || fail report "the report script failed (see driver.log)"
status stage="done" finished_utc="$(date -u +%FT%TZ)" driver_pid=null
log "DRIVER END rc=0"
exit 0
