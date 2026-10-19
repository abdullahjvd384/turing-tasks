#!/bin/bash
# usage (WSL): bash lanes_v2.sh   - two verifier lanes after the fast lane: A = traps, B = correct methods,
# stand-ins and isolation probes; results in control_results_v2_A.json / control_results_v2_B.json
set -uo pipefail
E=/mnt/c/Users/abdul/OneDrive/Desktop/TB-tasks/dev/task-382828/evidence
CTRL_OUT=control_results_v2_A.json bash $E/controls.sh uniform_day edge_only right_only onset_trunc flat_risk short_stays \
    uniform_sieve cond_lognormal cond_aic joint_curve naive uniform_stay fixed_answer > $E/logs/controls_v2_A.log 2>&1 &
CTRL_OUT=control_results_v2_B.json bash $E/controls.sh oracle hist_density lingering_process state_carry model_gpt \
    model_opus extra_key string_numbers duplicate_key crash_after_output > $E/logs/controls_v2_B.log 2>&1 &
wait
