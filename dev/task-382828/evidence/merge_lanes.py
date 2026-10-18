"""Merge the control lanes (control_results_a.json from controls_v3, control_results_b.json from
controls_v3b) into control_results.json; lane B wins for controls graded in both. usage: python merge_lanes.py"""
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
a = json.loads((HERE / "control_results.json").read_text())
b = json.loads((HERE / "control_results_b.json").read_text())
c = json.loads((HERE / "control_results_c.json").read_text())   # lane C: re-run of the controls killed in A/B
for k in ("sieve_coarse", "exp_sieve", "three_positions", "smooth_profile"):   # informational, not in the final set
    a.pop(k, None)
    b.pop(k, None)
a.update(b)
a.update(c)
(HERE / "control_results.json").write_text(json.dumps(a, indent=1))
print(len(a), "controls:", ", ".join(f"{k}={v['reward']}" for k, v in a.items()))
