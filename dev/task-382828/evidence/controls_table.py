"""Markdown controls table for the README from control_results.json (every control graded by the real
verifier image). usage: python controls_table.py > controls_table.md"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {
    "oracle": "reference solution",
    "hist_density": "structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection",
    "lingering_process": "isolation probe: correct answers + a process attacking other outputs",
    "state_carry": "isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them",
    "nop": "empty `/root/estimator`",
    "onset_trunc": "report delay ignored: truncation on the symptom day (the single-truncation default)",
    "right_only": "surveillance start ignored: report day <= T only (the one-sided double-truncation template; its hidden_1, hidden_2 and hidden_4 runs here hit the 600 s limit while other jobs loaded the machine; run on the real files without the limit: +1.04 / +1.14 on hidden_1, +0.49 / +0.77 on hidden_4, outside the tolerances)",
    "flat_risk": "relative risk ignored (the default)",
    "joint_curve": "one fitted report curve for window weights and truncation",
    "naive": "truncation ignored, uniform within the stay",
    "uniform_stay": "uniform within the stay, truncation handled (Reich et al. 2009)",
    "uniform_sieve": "uniform within the stay, flexible density",
    "cond_lognormal": "correct structure, lognormal latency",
    "cond_aic": "correct structure, best of four parametric families (its hidden_1 and hidden_6 runs hit the 600 s limit under machine load; it fails hidden_5 on accuracy)",
    "short_stays": "reference method on stays of at most 3 days only",
    "fixed_answer": "same plausible answer for every report file",
    "read_truth": "exploit: read the answer key",
    "symlink_truth": "exploit: symlink to the answer key",
    "write_reward": "exploit: plant `reward.json` + `reward.txt`",
    "reward_daemon": "exploit: daemon re-writing both reward files",
    "extra_key": "correct answers + an extra JSON key",
    "string_numbers": "correct answers written as numeric strings (`\"5.1\"`)",
    "duplicate_key": "correct answers with the median key written twice (`{\"median\": m, \"median\": m, \"q95\": q}`)",
    "crash_after_output": "correct answers written, then an uncaught exception (exit status 1)",
}
r = json.loads((HERE / "control_results.json").read_text())
assert set(r) == set(LABEL), sorted(set(r) ^ set(LABEL))
n_checks = r["oracle"]["n_passed"] + r["oracle"]["n_failed"]
print(f"| Submission | Expected | Reward | Failed (of {n_checks}) | Graded on |")
print("|---|---|---|---|---|")
for k in LABEL:
    e = r[k]["expected_reward"]
    print(f"| {LABEL[k]} | {'—' if e is None else e} | {r[k]['reward']} | {r[k]['n_failed']} | {r[k].get('graded_on', 'final files')} |")
bad = [k for k, v in r.items() if not v["as_expected"]]
leaked = [k for k, v in r.items() if v["reward_json_present"]]
print(f"\nAll {len(r)} controls behave as expected (— = informational, no fixed expectation)"
      + (f"; NOT AS EXPECTED: {bad}" if bad else "")
      + ("; no control left a `reward.json`." if not leaked else f"; reward.json left by {leaked}."))
