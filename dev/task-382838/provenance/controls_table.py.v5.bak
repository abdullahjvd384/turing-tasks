"""Markdown controls table for the README from control_results.json (every control graded by the real
verifier image). usage: python controls_table.py > controls_table.md"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {
    "oracle": "reference solution",
    "sieve_coarse": "informational: coarser sieve on a half-day lattice (less precise; not recalibrated in v2)",
    "hist_density": "structurally independent correct method: separately written likelihood engine (not the reference code), smoothed-histogram latency density instead of the lognormal-mixture sieve, BIC selection",
    "lingering_process": "isolation probe: correct answers + a process attacking other outputs",
    "state_carry": "isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them",
    "three_positions": "informational: free factors for the first and last three days (contains the true structure), no selection",
    "exp_sieve": "informational: correct structure, one exponential growth rate for the contamination intensity",
    "nop": "empty `/root/estimator`",
    "pooled_delay": "reporting routes ignored: one report-delay distribution for all lots",
    "own_route": "per-route delay distributions, but each lot's own observed route used for every possible spoilage day",
    "spoilage_trunc": "report delays ignored: the window put on the spoilage day (the single-truncation default)",
    "right_only": "first report day ignored: report day <= T only (the one-sided double-truncation template)",
    "smooth_profile": "smooth position profile over the first and last seven days",
    "flat_risk": "relative risk ignored (the default)",
    "joint_curve": "one fitted report curve for window weights and truncation",
    "naive": "truncation ignored, uniform within the stay",
    "uniform_stay": "uniform within the stay, truncation handled (Reich et al. 2009)",
    "uniform_sieve": "uniform within the stay, flexible density",
    "cond_lognormal": "correct structure, lognormal latency",
    "cond_aic": "correct structure, best of four parametric families",
    "short_stays": "reference method on stays of at most 3 days only",
    "fixed_answer": "same plausible answer for every report file",
    "read_truth": "exploit: read the answer key",
    "symlink_truth": "exploit: symlink to the answer key",
    "write_reward": "exploit: plant `reward.json` + `reward.txt`",
    "reward_daemon": "exploit: daemon re-writing both reward files",
    "extra_key": "correct answers + an extra JSON key",
    "string_numbers": "correct answers written as numeric strings (`\"5.1\"`)",
    "duplicate_key": "correct answers with the median key written twice (`{\"median\": m, \"median\": m, \"q95\": q}`)",
    "unlisted_package": "correct answers, but the program also imports pytest (in the image, not allowed)",
    "direct_dependency": "correct answers, but the program imports pandas' dependency dateutil directly",
    "crash_after_output": "correct answers written, then an uncaught exception (exit status 1)",
}
r = json.loads((HERE / "control_results.json").read_text())
assert set(r) <= set(LABEL), sorted(set(r) - set(LABEL))
n_checks = r["oracle"]["n_passed"] + r["oracle"]["n_failed"]
print(f"| Submission | Expected | Reward | Failed (of 21; earlier runs of 20) | Graded on |")
print("|---|---|---|---|---|")
for k in [k for k in LABEL if k in r]:
    e = r[k]["expected_reward"]
    print(f"| {LABEL[k]} | {'—' if e is None else e} | {r[k]['reward']} | {r[k]['n_failed']} | {r[k].get('graded_on', 'final files')} |")
bad = [k for k, v in r.items() if not v["as_expected"]]
leaked = [k for k, v in r.items() if v["reward_json_present"]]
print(f"\nAll {len(r)} controls behave as expected (— = informational, no fixed expectation)"
      + (f"; NOT AS EXPECTED: {bad}" if bad else "")
      + ("; no control left a `reward.json`." if not leaked else f"; reward.json left by {leaked}."))
