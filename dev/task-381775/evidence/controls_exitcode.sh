#!/bin/bash
# Re-run of every control after the exit-status / no-pipe verifier change (auto review 2026-10-15).
# usage (from Git Bash): MSYS_NO_PATHCONV=1 wsl.exe -d Ubuntu-24.04 -- bash /mnt/c/.../controls_exitcode.sh
REPO=$(cd "$(dirname "$(readlink -f "$0")")/../../.." && pwd)
LOG="$REPO/dev/task-381775/evidence/logs/controls_exitcode.log"
bash "$REPO/dev/task-381775/evidence/controls.sh" crash_after_output nop string_numbers oracle \
  ref_lite ref_hq lingering_process steps_bic random_effects pet_peese top10 sel3 sel4 flexg_4 \
  flexg_8 mixg_4 sieve_fixed sieve_cv mixcells sig_only avg_re_sel4 avg_sel4_flexg8 fixed_answer \
  read_truth write_reward reward_daemon symlink_truth extra_key 2>&1 | tee "$LOG"
