#!/bin/bash
# v1.1.0 Docker validation, two streams (at most two verifier containers at once). Run from the repo root.
export MSYS_NO_PATHCONV=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1 SKIP_BUILD=1
T=tasks/task-393448; E=$T/solution/evidence; D=dev/task-393448; PY=.venv/Scripts/python.exe
streamA() {
  export CPUSET=0-1
  # offline oracle artifact reused (solution and agent image unchanged since the run in offline_oracle.txt)
  $PY $E/verifier_runs.py $T $D/docker/oracle_artifact $E/determinism run_1 run_2 run_3 run_4 run_5
  $PY $E/probes.py $T $E/fault_probes.txt
  echo STREAM A DONE
}
streamB() {
  export CPUSET=2-3
  CONTROLS_OUT=alternatives_results.json $PY $E/run_controls.py $T independent ar_level_variant exact_variant
  $PY $E/run_controls.py $T window600 nop poisson_only fixed_answer permuted marks thr74 thr80 plain norelay nolevel \
     smoother_w2 smoother_w10 v392739 window600x window1200 read_truth symlink_truth write_reward reward_daemon \
     extra_key duplicate_key string_numbers negative_zero crash_after_output needs_network unlisted_package \
     direct_dependency lingering_process state_carry empty_workdir
  echo STREAM B DONE
}
streamA > $D/docker/streamA.log 2>&1 &
streamB > $D/docker/streamB.log 2>&1 &
wait
echo ALL DONE
