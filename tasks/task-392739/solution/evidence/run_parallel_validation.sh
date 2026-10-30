#!/bin/bash
# Parallel final validation of #392739 (WSL): O first (images + offline oracle), then the determinism runs two at a
# time next to two control streams and the fault probes. Logs: logs/final/ (see final_validation.sh).
EV=/mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-392739/evidence
cd "$EV"
FV="bash $EV/final_validation.sh"
L=$EV/logs/final; mkdir -p "$L"
echo "== O $(date)"; $FV O > "$L/stage_O.log" 2>&1 || { echo "O FAILED"; tail -20 "$L/stage_O.log"; exit 1; }
tail -3 "$L/stage_O.log"
C1="independent ar_level exact_variant plain v393534 heur exoonly nolevel smoother_s1 smoother_s3 smoother_s15 nop poisson_only fixed_answer permuted"
C2="crash_after_output needs_network unlisted_package direct_dependency extra_key duplicate_key string_numbers read_truth symlink_truth write_reward reward_daemon lingering_process state_carry empty_workdir negative_zero"
echo "== wave 1 $(date)"
$FV D 1 > "$L/stage_D1.log" 2>&1 &
$FV D 2 > "$L/stage_D2.log" 2>&1 &
CONTROLS_LIST="$C1" CONTROLS_OUT=control_results_1.json $FV C > "$L/stage_C1.log" 2>&1 &
CONTROLS_LIST="$C2" CONTROLS_OUT=control_results_2.json $FV C > "$L/stage_C2.log" 2>&1 &
wait
echo "== wave 2 $(date)"
$FV D 3 > "$L/stage_D3.log" 2>&1 &
$FV D 4 > "$L/stage_D4.log" 2>&1 &
$FV P > "$L/stage_P.log" 2>&1 &
wait
echo "== wave 3 $(date)"
$FV D 5 > "$L/stage_D5.log" 2>&1
echo "== ALL DONE $(date)"
cat "$L/determinism.log"
