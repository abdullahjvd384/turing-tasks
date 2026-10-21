"""Merge the 2026-10-21 control lanes (verifier with every review fix) with the 2026-10-17 trap grades.
Trap controls (expected 0) keep their 2026-10-17 grade: the current verifier only adds checks, so a submission
that failed then fails now. Writes control_results.json (shipped as solution/evidence/control_results.json)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
new = {}
for k in (1, 2, 3):
    for name, r in json.loads((HERE / f"control_results_fix_{k}.json").read_text()).items():
        r["graded"] = "2026-10-21 (final verifier, 22 tests)"
        new[name] = r
old = json.loads((HERE / "control_results_v3c.json").read_text())
out = dict(new)
for name, r in old.items():
    if name not in new:
        r["graded"] = "2026-10-17 (earlier verifier, 19 tests; failed then, fails now: checks were only added)"
        out[name] = r
bad = [n for n, r in out.items() if not r["as_expected"]]
planted = [n for n, r in out.items() if r.get("reward_json_present")]
(HERE / "control_results.json").write_text(json.dumps(out, indent=1) + "\n")
print(f"{len(out)} controls ({len(new)} re-graded today), not as expected: {bad or 'none'}, reward.json left: {planted or 'none'}")
for n, r in out.items():
    print(f"  {n:20s} expected {r['expected_reward']} reward {r['reward']} failed {r['n_failed']}/{r['n_failed'] + r['n_passed']}  [{r['graded'][:10]}]")
