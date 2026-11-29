#!/bin/bash
# Runs several experiment drivers of the "Ours = uniform 25 %" series one after another, detached.
#
#   scripts/run_ours_uniform_chain.sh <chain name> <driver script> <run dir> [<driver script> <run dir> ...]
#
# Example
#   scripts/run_ours_uniform_chain.sh mtgqa scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_next_<UTC> \
#                                           scripts/run_ours_uniform_mtgqa.sh runs/ours_uniform_mtgqa_l15_<UTC>
#
# * Re-executes itself in a new session (setsid + nohup): it does not depend on the terminal or the SSH connection.
# * All chains share one lock (results/ours_uniform_chain/chain.lock): a chain started while another one runs waits for it.
# * Each driver is run in the foreground of the chain (its own lock, status.json and resume logic are unchanged).
# * If a driver ends with a non-zero code (a gate failed, or a phase stopped), the chain stops there, writes
#   results/ours_uniform_chain/STOPPED.json and no later driver -- of this chain or of a chain waiting for the lock -- is started.
#   Remove STOPPED.json to allow chains again; the same command continues (finished drivers skip their finished stages).
#
# Files: results/ours_uniform_chain/<chain name>.log, <chain name>.pid, <chain name>.json (state), STOPPED.json

SELF=$(readlink -f "$0")
cd /home/dblab/hj/mllm_v2 || exit 2
NAME=${1:?usage: scripts/run_ours_uniform_chain.sh <chain name> <driver> <run> [<driver> <run> ...]}
shift
[ $# -ge 2 ] && [ $(( $# % 2 )) = 0 ] || { echo "arguments after the chain name must be <driver script> <run dir> pairs"; exit 2; }
DIR=results/ours_uniform_chain
mkdir -p "$DIR"

if [ "${OURS_UNIFORM_CHAIN_DETACHED:-0}" != "1" ]; then
  OURS_UNIFORM_CHAIN_DETACHED=1 setsid nohup "$SELF" "$NAME" "$@" >> "$DIR/$NAME.log" 2>&1 < /dev/null &
  echo "chain '$NAME' started in a new session (log $DIR/$NAME.log, pid file $DIR/$NAME.pid, state $DIR/$NAME.json)"
  exit 0
fi

log() { echo "=== $(date -u +%FT%TZ) [$NAME] $*"; }
state() { printf '{"chain": "%s", "state": "%s", "step": "%s", "at_utc": "%s", "pid": %s}\n' "$NAME" "$1" "$2" "$(date -u +%FT%TZ)" "$$" > "$DIR/$NAME.json"; }
echo $$ > "$DIR/$NAME.pid"
trap 'log "signal received: stopping (the driver in progress, if any, is stopped by the same signal)"; state stopped_by_signal ""; exit 130' TERM INT

log "CHAIN START pid $$ steps: $*"
state waiting_for_lock ""
exec 8> "$DIR/chain.lock"
flock 8
log "lock acquired"
if [ -e "$DIR/STOPPED.json" ]; then
  log "an earlier chain stopped ($(cat "$DIR/STOPPED.json")); this chain does not start"
  state not_started_earlier_chain_stopped ""
  exit 1
fi
export OURS_UNIFORM_DETACHED=1 CONVBENCH_UNIFORM_DETACHED=1 MTVQA_UNIFORM_DETACHED=1      # the drivers stay in the foreground of this chain
while [ $# -gt 0 ]; do
  DRIVER=$1; RUN=$2; shift 2
  log "START $DRIVER $RUN"
  state running "$RUN"
  "$DRIVER" "$RUN" 8>&-
  RC=$?
  log "END $DRIVER $RUN rc=$RC"
  if [ $RC != 0 ]; then
    printf '{"chain": "%s", "stopped_at": "%s", "driver": "%s", "rc": %s, "at_utc": "%s"}\n' "$NAME" "$RUN" "$DRIVER" "$RC" "$(date -u +%FT%TZ)" > "$DIR/STOPPED.json"
    state stopped "$RUN"
    log "CHAIN STOPPED at $RUN (rc=$RC); later steps are not started"
    exit 1
  fi
done
state done ""
log "CHAIN END rc=0"
exit 0
