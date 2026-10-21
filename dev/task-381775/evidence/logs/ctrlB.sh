set -e
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381775/evidence
export PYTHONDONTWRITEBYTECODE=1 CTRL_NOBUILD=1
CTRL_OUT=control_results_B.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381775 direct_dependency read_truth write_reward reward_daemon symlink_truth fixed_answer random_effects pet_peese top10 sel3 sig_only avg_re_sel4 duplicate_key string_numbers extra_key crash_after_output 2>&1
