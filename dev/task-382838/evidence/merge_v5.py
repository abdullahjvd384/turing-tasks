"""Merge the v5 control runs (control_results_v5_*.json, final data) into control_results.json. Six controls
are carried over from the previous version's run on the same verifier code (tests/test_state.py unchanged
apart from the data): four write correct values in a non-conforming form (extra key, numeric strings, a
repeated key, exit status 1) and fail the output contract on every file before any value is compared; two are
isolation probes (state_carry, lingering_process) that test the verifier's reset between runs, not the data."""
import ast
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARRIED = ["extra_key", "string_numbers", "duplicate_key", "crash_after_output"]
ALLOW = {"oracle", "hist_density", "state_carry", "lingering_process", "unlisted_package", "direct_dependency"}
old = json.loads((HERE / "control_results_v3_carry.json").read_text())
new = {}
for f in sorted(HERE.glob("control_results_v5_*.json")) + sorted(HERE.glob("control_results_v5b_*.json")):
    new.update(json.loads(f.read_text()))           # v5b: re-graded with the package-allowlist verifier
src = (HERE / "run_controls.py").read_text(encoding="utf-8")
node = next(n for n in ast.parse(src).body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "EXPECT")
EXPECT = ast.literal_eval(node.value)
out = {}
for k in EXPECT:
    if k in new:
        v = dict(new[k])
        v["graded_on"] = "final files, package-allowlist verifier" if k in ALLOW else "final files"
    elif k in CARRIED:
        v = dict(old[k]); v["graded_on"] = "previous version (contract check unchanged)"
    else:
        continue                                           # optional variant, not run for this version
    v["expected_reward"] = EXPECT[k]
    v["as_expected"] = EXPECT[k] is None or int(v["reward"]) == EXPECT[k]
    out[k] = v
(HERE / "control_results.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8", newline="\n")
print({k: (v["reward"], v["expected_reward"], v["graded_on"][:5]) for k, v in out.items()})
