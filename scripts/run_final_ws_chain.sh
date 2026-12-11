#!/bin/bash
# The five combinations of the re-measurement in the final configuration (gpu_copy="worker_stream", every
# dtype conversion on the GPU), one after another, detached:
#
#   1 mtgqa_l15    LLaVA-1.5  x MT-GQA      scripts/run_final_ws_mtgqa.sh     runs/final_ws_mtgqa_l15_<TAG>
#   2 mtgqa_next   LLaVA-NeXT x MT-GQA      scripts/run_final_ws_mtgqa.sh     runs/final_ws_mtgqa_next_<TAG>
#   3 convbench    ConvBench  x both models scripts/run_final_ws_convbench.sh results/final_ws_convbench_<TAG>
#   4 mtvqa_l15    LLaVA-1.5  x MT-VQA 25k  scripts/run_final_ws_mtvqa.sh     runs/final_ws_mtvqa_l15_<TAG>
#   5 mtvqa_next   LLaVA-NeXT x MT-VQA 25k  scripts/run_final_ws_mtvqa.sh     runs/final_ws_mtvqa_next_<TAG>
#
#   scripts/run_final_ws_chain.sh <TAG>          TAG = the UTC stamp of the chain, e.g. 20261211T060000Z
#
# The same command starts the chain and, after an interruption or a reboot, continues it (each combination's
# driver continues its own run).  It re-executes itself in a new session and returns at once.
#
# A combination is started when results/final_ws_chain_<TAG>/READY_<combination> exists (its code was rehearsed)
# and no other process computes on the GPU.  After a combination ends, the chain waits for
# PUBLISHED_<combination> (README section written, committed and pushed) for at most FINAL_WS_PUBLISH_WAIT_MIN
# minutes (default 120), so that the commit does not overlap a measurement; then it goes on.
#
# A combination whose gate FAILED (driver exit status 4) is reported and the chain goes on with the next one.
# A new failure of the existing tests (5) or a driver that does not complete stops the chain (STOPPED.json).
#
# Files: results/final_ws_chain_<TAG>/{chain.log, chain.pid, chain.lock, status.json, <combination>.result}
#   progress : cat results/final_ws_chain_<TAG>/status.json     (a combination's own: results/<run name>/status.json)
#   stop     : kill -TERM -- -$(cat results/final_ws_chain_<TAG>/chain.pid)
#   continue : this same command

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
TAG=${1:?usage: scripts/run_final_ws_chain.sh <TAG>}
RES=results/final_ws_chain_$TAG
COMBOS=${FINAL_WS_COMBOS:-mtgqa_l15 mtgqa_next convbench mtvqa_l15 mtvqa_next}
PUBLISH_WAIT_MIN=${FINAL_WS_PUBLISH_WAIT_MIN:-120}
DRIVER_STARTS=${FINAL_WS_DRIVER_STARTS:-3}
mkdir -p "$RES"

if [ "${FINAL_WS_CHAIN_DETACHED:-0}" != "1" ]; then
  FINAL_WS_CHAIN_DETACHED=1 setsid nohup "$SELF" "$TAG" >> "$RES/chain.log" 2>&1 < /dev/null &
  echo "chain started in a new session (pid file $RES/chain.pid, log $RES/chain.log, status $RES/status.json)"
  exit 0
fi

exec 8> "$RES/chain.lock"
if ! flock -n 8; then
  echo "$(date -u +%FT%TZ) another chain holds $RES/chain.lock (pid $(cat "$RES/chain.pid" 2>/dev/null)); this one exits"
  exit 3
fi
echo $$ > "$RES/chain.pid"
PY=/home/dblab/anaconda3/envs/mllm_ft/bin/python

log() { echo "=== $(date -u +%FT%TZ) $*"; }
status() {   # status key=value ...   (values kept as strings)
  $PY - "$RES/status.json" "$@" <<'PYEOF'
import json, os, sys, time
path = sys.argv[1]
try:
    doc = json.load(open(path))
except (OSError, ValueError):
    doc = {}
for kv in sys.argv[2:]:
    k, v = kv.split("=", 1)
    doc[k] = v
doc["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
tmp = path + ".tmp"
with open(tmp, "w") as f:
    json.dump(doc, f, indent=1, ensure_ascii=False)
    f.write("\n")
os.replace(tmp, path)
PYEOF
}
driver_of() {
  case "$1" in
    mtgqa_*) echo scripts/run_final_ws_mtgqa.sh ;;
    convbench) echo scripts/run_final_ws_convbench.sh ;;
    mtvqa_*) echo scripts/run_final_ws_mtvqa.sh ;;
  esac
}
run_of() {
  case "$1" in
    mtgqa_l15) echo "runs/final_ws_mtgqa_l15_$TAG" ;;
    mtgqa_next) echo "runs/final_ws_mtgqa_next_$TAG" ;;
    convbench) echo "results/final_ws_convbench_$TAG" ;;
    mtvqa_l15) echo "runs/final_ws_mtvqa_l15_$TAG" ;;
    mtvqa_next) echo "runs/final_ws_mtvqa_next_$TAG" ;;
  esac
}
on_signal() {
  log "signal received: the chain stops (continue with the same command)"
  status stage=stopped_by_signal chain_pid=null
  exit 130
}
trap on_signal TERM INT

log "CHAIN START pid $$ sid $(ps -o sid= -p $$ | tr -d ' ') boot $(cat /proc/sys/kernel/random/boot_id) combinations: $COMBOS"
status chain_pid=$$ started_utc="$(date -u +%FT%TZ)" combinations="$COMBOS" stage=starting \
       stop="kill -TERM -- -\$(cat $RES/chain.pid)" continue="scripts/run_final_ws_chain.sh $TAG"
if [ -e "$RES/STOPPED.json" ]; then
  log "removing $RES/STOPPED.json of the earlier chain run"; mv "$RES/STOPPED.json" "$RES/STOPPED.$(date -u +%Y%m%dT%H%M%SZ).json"
fi

for c in $COMBOS; do
  D=$(driver_of "$c"); R=$(run_of "$c")
  [ -n "$D" ] && [ -n "$R" ] || { log "unknown combination $c"; exit 2; }
  if [ -e "$RES/$c.result" ]; then
    log "SKIP $c (recorded: $(cat "$RES/$c.result"))"
  else
    n=0
    until [ -e "$RES/READY_$c" ] && [ -x "$D" ]; do      # the combination's code is rehearsed before it is released
      [ $n = 0 ] && { log "WAIT $c: $RES/READY_$c does not exist yet"; status stage="waiting_ready:$c"; }
      n=$((n + 1)); sleep 60
    done
    k=0; rc=1
    while [ $k -lt "$DRIVER_STARTS" ]; do
      k=$((k + 1))
      status stage="running:$c" current="$R" current_status="results/$(basename "$R")/status.json"
      log "START $c: $D $R (driver start $k of at most $DRIVER_STARTS)"
      FINAL_WS_DETACHED=1 FINAL_WS_CHAINED=1 "$D" "$R"; rc=$?
      log "END $c rc=$rc"
      case $rc in 0|4|5) break ;; esac
      sleep 300
    done
    case $rc in
      0) echo "done $(date -u +%FT%TZ)" > "$RES/$c.result"; status "$c=done" ;;
      4) echo "gate_fail $(date -u +%FT%TZ)" > "$RES/$c.result"; status "$c=gate FAIL: main phase not started (reported)" ;;
      5) log "the existing tests have a new failure: the chain stops"
         echo "{\"combination\": \"$c\", \"reason\": \"existing tests: new failure\", \"at_utc\": \"$(date -u +%FT%TZ)\"}" > "$RES/STOPPED.json"
         status stage=stopped "$c=existing tests FAIL" chain_pid=null; exit 1 ;;
      *) log "$c did not complete (rc=$rc): the chain stops; continue with: scripts/run_final_ws_chain.sh $TAG"
         echo "{\"combination\": \"$c\", \"reason\": \"driver rc=$rc\", \"at_utc\": \"$(date -u +%FT%TZ)\"}" > "$RES/STOPPED.json"
         status stage=stopped "$c=driver rc=$rc" chain_pid=null; exit 1 ;;
    esac
  fi
  if [ ! -e "$RES/PUBLISHED_$c" ]; then      # README section, commit and push of this combination, outside every measurement
    status stage="waiting_publish:$c"
    log "WAIT publish of $c (at most $PUBLISH_WAIT_MIN min): $RES/PUBLISHED_$c"
    n=0
    until [ -e "$RES/PUBLISHED_$c" ] || [ $n -ge "$PUBLISH_WAIT_MIN" ]; do n=$((n + 1)); sleep 60; done
    [ -e "$RES/PUBLISHED_$c" ] && log "published: $c" || { log "publish of $c is still owed; the chain goes on"; status "publish_owed_$c=yes"; }
  fi
done
status stage=done finished_utc="$(date -u +%FT%TZ)" chain_pid=null
log "CHAIN END rc=0"
exit 0
