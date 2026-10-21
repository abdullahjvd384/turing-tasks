set -e
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381775/evidence
export PYTHONDONTWRITEBYTECODE=1
docker info >/dev/null 2>&1 || docker info >/dev/null
CTRL_OUT=control_results_A.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381775 nop unlisted_package oracle empty_workdir state_carry lingering_process ref_lite ref_hq 2>&1
