#!/bin/bash
# Re-balance the remaining controls over at most four verifier containers.
#   now:   C = light exploit / isolation probes, E1 = comparator
#   after runner A (pid $1) finishes the oracle: stop it, start E2 = no_misclass
#   after runner B (pid $2) finishes local_level_8: stop it, start F = no_persistence verified_patch
set -u
A=$1; B=$2
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-393545/evidence
TASK=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-393545
cd "$EV"
export PYTHONDONTWRITEBYTECODE=1 SKIP_BUILD=1
run() {   # run <name> <controls...>
  local n=$1; shift
  mkdir -p ~/panel-controls-$n
  CONTROLS_TMP=$HOME/panel-controls-$n CONTROLS_OUT=control_results_$n.json python3 run_controls.py "$TASK" "$@" > logs/controls_$n.log 2>&1
}
stop_runner() {   # stop a runner and the container of the control it has just started
  local p=$1
  local dir=$(for k in $(pgrep -P "$p"); do tr '\0' ' ' < /proc/$k/cmdline; done | grep -o 'panel_controls_[A-Za-z0-9_]*' | head -1)
  kill "$p" 2>/dev/null
  for c in $(docker ps -q); do
    docker inspect -f '{{range .Mounts}}{{.Source}} {{end}}' "$c" | grep -q "${dir:-NONE}" && docker kill "$c" >/dev/null
  done
}
has() { python3 -c "import json,sys; sys.exit(0 if '$2' in json.load(open('$1')) else 1)" 2>/dev/null; }

run c nop extra_key string_numbers duplicate_key crash_after_output needs_network unlisted_package direct_dependency \
      delta_above_one read_truth symlink_truth write_reward reward_daemon fixed_answer state_carry empty_workdir lingering_process &
run e1 comparator &
a_done=0; b_done=0
while [ $a_done -eq 0 ] || [ $b_done -eq 0 ]; do
  if [ $a_done -eq 0 ] && has control_results_a.json oracle; then stop_runner $A; run e2 no_misclass & a_done=1; echo "A -> e2 $(date +%T)"; fi
  if [ $b_done -eq 0 ] && has control_results_b.json local_level_8; then stop_runner $B; run f no_persistence verified_patch & b_done=1; echo "B -> f $(date +%T)"; fi
  sleep 20
done
wait
echo ORCH_DONE
