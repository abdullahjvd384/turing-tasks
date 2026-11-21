#!/bin/bash
# After the v2b calibration (jobs_v2bA / jobs_v2bB): tolerance table -> tolerances into tests/test_state.py and
# instruction.md -> stored answers (a control that passes every hidden file becomes an approximation, never a passing
# negative control) -> control margins -> final validation (dev/task-381775/evidence/run_final.sh).
set -u
cd "$(dirname "$0")"
V2=$(pwd); ROOT=$(cd ../../.. && pwd); EVS=$ROOT/tasks/task-381775/solution/evidence; PY=$ROOT/.venv/Scripts/python.exe
export PYTHONDONTWRITEBYTECODE=1 PYTHONUTF8=1
until grep -q "DOCK DONE" logs/q_v2bA.out 2>/dev/null && grep -q "DOCK DONE" logs/q_v2bB.out 2>/dev/null; do sleep 30; done
echo "calibration done $(date)"
bad=$(cat logs/q_v2bA.out logs/q_v2bB.out | grep -c "rc=[1-9]")
if [ "$bad" != "0" ] || grep -q "COPY-OUT FAILED" logs/q_v2bA.out logs/q_v2bB.out; then echo "FIT FAILURES ($bad) or copy-out failure: stopping"; exit 1; fi
"$PY" "$EVS/calibrate_table.py" "$V2" > "$EVS/calibration_table.txt" || { echo "calibrate_table failed"; exit 1; }
"$PY" apply_tol.py || { echo "apply_tol failed"; exit 1; }
approx=$("$PY" - <<'EOF'
import json, re, numpy as np
from pathlib import Path
task = Path("../../../tasks/task-381775")
src = (task / "tests/test_state.py").read_text(encoding="utf-8")
tol = {k: float(re.search(rf"^{k} = ([0-9.]+)\s*$", src, re.M).group(1)) for k in ("TOL_A", "TOL_RHO", "TOL_F")}
gt = json.loads((task / "tests/data/ground_truth.json").read_text())
out = []
for m in ("iid", "nolevel", "indep", "smooth5", "smooth15", "smooth45", "naive", "busystart"):
    fails = 0
    for h in range(1, 7):
        a = json.loads(Path(f"out/{m}_h{h}_k0.json").read_text()); t = gt[f"hidden_{h}"]
        A = np.array(a["cascade_matrix"]); T = np.array(t["cascade_matrix"])
        fails += (np.abs(A - T).max() > tol["TOL_A"] or abs(max(abs(np.linalg.eigvals(A))) - t["spectral_radius"]) > tol["TOL_RHO"]
                  or np.abs(np.array(a["caused_fraction"]) - t["caused_fraction"]).max() > tol["TOL_F"])
    if fails == 0:
        out.append({"iid": "iid_delay", "busystart": "busy_start", "smooth5": "smoother_5", "smooth15": "smoother_15",
                    "smooth45": "smoother_45"}.get(m, m))
print(",".join(out))
EOF
)
echo "approximations (pass every hidden file): ${approx:-none}"
if [ -n "$approx" ]; then "$PY" ../evidence/collect_answers.py --approx "$approx"; else "$PY" ../evidence/collect_answers.py; fi
"$PY" "$EVS/control_margins.py" > "$EVS/control_margins.txt"
cat "$EVS/calibration_table.txt" | tail -25; cat "$EVS/control_margins.txt"
echo "starting final validation $(date)"
bash ../evidence/run_final.sh > ../evidence/logs/run_final.log 2>&1
echo "final validation finished $(date)"
