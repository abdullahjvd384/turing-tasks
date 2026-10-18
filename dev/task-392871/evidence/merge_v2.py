"""Merge the final-file control re-runs (control_results_v2_*.json) into control_results.json and label the
controls carried over from the run on the earlier hidden_1/hidden_4: each of those fails on a hidden file that
did not change (byte-identical), so its reward on the final files is the same (all-or-nothing grading)."""
import ast
import json
from pathlib import Path
HERE = Path(__file__).resolve().parent
UNCHANGED = {"hidden_2", "hidden_3", "hidden_5", "hidden_6"}
RERUN_SEQ = {"oracle", "sieve_coarse", "hist_density"}           # re-run on the final files in the main run
r = json.loads((HERE / "control_results.json").read_text())
for f in sorted(HERE.glob("control_results_v2_*.json")):
    name = f.stem.replace("control_results_v2_", "")
    r[name] = json.loads(f.read_text())[name]
    RERUN_SEQ.add(name)
src = (HERE / "run_controls.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECT")
EXPECT = ast.literal_eval(node.value)
for k, v in r.items():
    v["expected_reward"] = EXPECT[k]
    v["as_expected"] = EXPECT[k] is None or int(v["reward"]) == EXPECT[k]
    if k in RERUN_SEQ:
        v["graded_on"] = "final files"
        continue
    files = sorted({x.split("[")[1].split("]")[0] for x in v.get("failed", []) if "[" in x} & UNCHANGED)
    assert v["reward"] == "0" and files, (k, v["reward"], v.get("failed"))
    v["graded_on"] = f"earlier run; fails unchanged {', '.join(files[:2])}"
(HERE / "control_results.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8", newline="\n")
print(sorted(RERUN_SEQ))
