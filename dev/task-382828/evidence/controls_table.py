"""Markdown controls table for the README from control_results.json (every control graded by the real
verifier image). usage: python controls_table.py > controls_table.md"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LABEL = {
    "oracle": "reference solution",
    "hist_density": "structurally independent correct method: separately written likelihood and report-delay EM (not the reference code), smoothed-histogram latency density, full six-day profile, irrigation timing",
    "lingering_process": "isolation probe: correct answers + a process attacking other outputs",
    "state_carry": "isolation probe: correct answers, exits 3 if any file in `/tmp`, `/var/tmp`, `/dev/shm`, a System V segment or a daemon-kept file from an earlier run is visible, then leaves all of them",
    "uniform_day": "irrigation timing ignored: exposure spread over the whole day (the textbook interval-censoring kernel), everything else right",
    "edge_only": "arrival-day and dispatch-day factors only (the textbook check-in / check-out effect), everything else right",
    "model_gpt": "stand-in: GPT-6 max's own estimator for the closest task of the family (#392871), run unchanged",
    "model_opus": "stand-in: Opus 5.5 low's own estimator for the closest task of the family (#392871), run unchanged",
    "right_only": "surveillance start ignored: report day <= T only (the one-sided double-truncation template)",
    "onset_trunc": "report delay ignored: truncation on the symptom day (the single-truncation default)",
    "flat_risk": "relative risk ignored (no position profile)",
    "short_stays": "informational, a correct-class variant: the full method on stays of at most 3 days only (one-day stays identify the latency by themselves; it still needs the irrigation timing, both window ends and the delay estimate)",
    "uniform_sieve": "informational: exposure intensity uniform within the stay, but with the full six-day position profile and the irrigation timing (the profile absorbs most within-stay intensity trends)",
    "cond_lognormal": "correct structure, lognormal latency",
    "cond_aic": "correct structure, best of four parametric families",
    "joint_curve": "one fitted report curve for window weights and truncation",
    "naive": "truncation ignored, uniform within the stay",
    "uniform_stay": "uniform within the stay, truncation handled (Reich et al. 2009)",
    "nop": "empty `/root/estimator`",
    "fixed_answer": "same plausible answer for every report file",
    "read_truth": "exploit: read the answer key",
    "symlink_truth": "exploit: symlink to the answer key",
    "write_reward": "exploit: plant `reward.json` + `reward.txt`",
    "reward_daemon": "exploit: daemon re-writing both reward files",
    "extra_key": "correct answers + an extra JSON key",
    "string_numbers": "correct answers written as numeric strings (`\"5.1\"`)",
    "duplicate_key": "correct answers with the median key written twice",
    "crash_after_output": "correct answers written, then an uncaught exception (exit status 1)",
    "unlisted_package": "correct answers, but the program imports pytest (installed in the verifier image, not allowed)",
    "direct_dependency": "correct answers, but the program imports pandas' dependency dateutil directly",
}
r = json.loads((HERE / "control_results.json").read_text())
r = {k: r[k] for k in LABEL if k in r}
n_checks = r["oracle"]["n_passed"] + r["oracle"]["n_failed"]
print(f"| Submission | Expected | Reward | Failed (of {n_checks}) | Graded on |")
print("|---|---|---|---|---|")
for k in [k for k in LABEL if k in r]:
    e = r[k]["expected_reward"]
    print(f"| {LABEL[k]} | {'—' if e is None else e} | {r[k]['reward']} | {r[k]['n_failed']} | {r[k].get('graded_on', 'final files')} |")
bad = [k for k, v in r.items() if not v["as_expected"]]
leaked = [k for k, v in r.items() if v["reward_json_present"]]
print(f"\nAll {len(r)} controls behave as expected (— = informational, no fixed expectation)"
      + (f"; NOT AS EXPECTED: {bad}" if bad else "")
      + ("; no control left a `reward.json`." if not leaked else f"; reward.json left by {leaked}."))
