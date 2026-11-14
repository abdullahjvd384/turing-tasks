#!/bin/bash
# After the five determinism runs: every remaining control (replay science controls, baselines, exploits, isolation
# probes) on two CPU sets in parallel.
cd "$(dirname "$0")/../../.."
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
while powershell -c "Get-CimInstance Win32_Process -Filter \"name='python.exe'\" | Where-Object { \$_.CommandLine -match 'verifier_runs' } | Select -Expand ProcessId" | grep -q .; do sleep 20; done
REPLAY=$(.venv/Scripts/python.exe -c "import json; print(' '.join(sorted(json.load(open('tasks/task-390027/solution/evidence/replay_answers.json')))))")
.venv/Scripts/python.exe tasks/task-390027/solution/evidence/run_controls.py tasks/task-390027 $REPLAY nop poisson_only fixed_answer permuted negative_zero read_truth write_reward reward_daemon symlink_truth extra_key string_numbers duplicate_key crash_after_output needs_network unlisted_package site_bypass isolated_bypass guard_strip ensurepip_wheel lingering_process state_carry empty_workdir direct_dependency --cpusets "0-1;2-3" --out control_results_rest.json > dev/task-390027/evidence/logs/v2/controls_rest.log 2>&1
echo REST DONE
