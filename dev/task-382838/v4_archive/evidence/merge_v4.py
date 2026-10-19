"""Merge the v4 control runs (control_results_v4_*.json: final data, 28,000-30,000 reports per file, tolerances
0.15 / 0.40) into control_results.json. Four contract controls are carried over from the previous run on the same
verifier code: each writes correct values in a non-conforming form (extra key, numeric strings, a repeated key,
exit status 1) and fails the output contract on every file before any value is compared, so its reward does not
depend on the data or the tolerances."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARRIED = {"extra_key", "string_numbers", "duplicate_key", "crash_after_output"}
old = json.loads((HERE / "control_results.json").read_text())
new = {}
for f in sorted(HERE.glob("control_results_v4_*.json")):
    for k, v in json.loads(f.read_text()).items():
        if f.stem.endswith(("_A", "_B", "_C", "_D", "_E")) and k in old and v is old.get(k):
            continue
        new[k] = v
src = (HERE / "run_controls.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECT")
EXPECT = ast.literal_eval(node.value)
out = {}
for k in EXPECT:
    if k in CARRIED:
        v = dict(old[k])
        v["graded_on"] = "previous version (fails the output contract on every file)"
    else:
        assert k in new, f"missing v4 result for {k}"
        v = dict(new[k])
        v["graded_on"] = "final files"
    v["expected_reward"] = EXPECT[k]
    v["as_expected"] = EXPECT[k] is None or int(v["reward"]) == EXPECT[k]
    out[k] = v
(HERE / "control_results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print({k: (v["reward"], v["expected_reward"]) for k, v in out.items()})
