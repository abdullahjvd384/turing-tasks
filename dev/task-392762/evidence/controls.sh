#!/bin/bash
# Every control graded by the real verifier image (inside WSL), three workers; then merged into control_results.json.
set -uo pipefail
EV=$(cd "$(dirname "$(readlink -f "$0")")" && pwd)
TASK=$(cd "$EV/../../../tasks/task-392762" && pwd)
export PYTHONDONTWRITEBYTECODE=1
docker info > /dev/null 2>&1 || docker info > /dev/null 2>&1 || true
docker build -q -t stops-verifier:local "$TASK/tests" > /dev/null || exit 1
rm -f "$EV"/control_results_[abc].json
CONTROL_RESULTS=control_results_a.json python3 "$EV/run_controls.py" "$TASK" oracle const   > "$EV/logs/controls_a.log" 2>&1 &
CONTROL_RESULTS=control_results_b.json python3 "$EV/run_controls.py" "$TASK" smoother_1min   > "$EV/logs/controls_b.log" 2>&1 &
CONTROL_RESULTS=control_results_c.json python3 "$EV/run_controls.py" "$TASK" mmpp lingering_process state_carry   empty_workdir nop poisson_only fixed_answer string_numbers extra_key duplicate_key negative_zero crash_after_output   needs_network unlisted_package direct_dependency read_truth symlink_truth write_reward reward_daemon   > "$EV/logs/controls_c.log" 2>&1 &
wait
python3 - "$EV" <<'PY'
import json, sys
from pathlib import Path
ev = Path(sys.argv[1]); out = {}
for f in ("control_results_a.json", "control_results_b.json", "control_results_c.json"):
    out.update(json.loads((ev / f).read_text()))
(ev / "control_results.json").write_text(json.dumps(out, indent=1))
bad = [k for k, v in out.items() if not v["as_expected"] or v["reward_json_present"]]
for k, v in out.items():
    print(f"{k:20s} expected {v['expected_reward']} reward {v['reward']} failed {v['n_failed']}/{v['n_failed'] + v['n_passed']} {v['seconds']}s")
print("ALL AS EXPECTED" if not bad else f"NOT AS EXPECTED: {bad}")
PY
