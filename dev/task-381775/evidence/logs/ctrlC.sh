set -e
cd /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/dev/task-381775/evidence
export PYTHONDONTWRITEBYTECODE=1 CTRL_NOBUILD=1
CTRL_OUT=control_results_C.json python3 run_controls.py /mnt/c/Users/abdul/OneDrive/Desktop/Turing-tasks/tasks/task-381775 logpoly empty_workdir 2>&1
