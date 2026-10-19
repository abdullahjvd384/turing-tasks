"""Markdown controls table for the README from control_results.json (every control graded by the real
verifier image). usage: python controls_table.py > controls_table.md"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {
    "oracle": "reference solution",
    "sieve_coarse": "informational: coarser sieve on a half-day lattice (less precise; fails hidden_4 in all 5 calibration replicates of its final specification)",
    "hist_density": "structurally independent correct method: separately written likelihood and claim-delay EM (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection",
    "lingering_process": "isolation probe: correct answers + a process attacking other outputs",
    "state_carry": "isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them",
    "three_positions": "informational: free factors for the first and last three days (contains the true structure), no selection",
    "exp_sieve": "informational: correct structure, one exponential growth rate for the exposure intensity",
    "nop": "empty `/root/estimator`",
    "failure_trunc": "claim delay ignored: truncation on the failure day (the single-truncation default)",
    "right_only": "portal start ignored: claim day <= T only (the one-sided double-truncation template; fails hidden_4 on accuracy, run without the limit: +1.19 / +1.38 on hidden_1, +0.59 / +0.18 on hidden_4; its hidden_1 and hidden_2 runs here hit the 600 s limit under machine load)",
    "smooth_profile": "informational: smooth position profile over the first and last seven days (handles every crux layer; reward 0 here only because its hidden_2 run hit the 600 s limit under machine load: without the limit it passes all six, worst errors +0.14 / +0.25 on hidden_2, -0.18 / -0.11 on hidden_4)",
    "flat_risk": "relative risk ignored (the default)",
    "joint_curve": "one fitted claim curve for window weights and truncation",
    "naive": "truncation ignored, uniform within the stay",
    "uniform_stay": "uniform within the stay, truncation handled (Reich et al. 2009)",
    "uniform_sieve": "uniform within the stay, flexible density",
    "cond_lognormal": "correct structure, lognormal latency",
    "cond_aic": "correct structure, best of four parametric families",
    "short_stays": "reference method on stays of at most 3 days only",
    "fixed_answer": "same plausible answer for every claim file",
    "read_truth": "exploit: read the answer key",
    "symlink_truth": "exploit: symlink to the answer key",
    "write_reward": "exploit: plant `reward.json` + `reward.txt`",
    "reward_daemon": "exploit: daemon re-writing both reward files",
    "extra_key": "correct answers + an extra JSON key",
    "string_numbers": "correct answers written as numeric strings (`\"5.1\"`)",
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
