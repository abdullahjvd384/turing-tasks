"""Merge the control streams into solution/evidence/control_results.json and print the README controls table."""
import json
from pathlib import Path

EV = Path(__file__).resolve().parents[3] / "tasks" / "task-392739" / "solution" / "evidence"
res = {}
for f in ("control_results_a.json", "control_results_b.json", "control_results_c.json"):
    if (EV / f).exists():
        res.update(json.loads((EV / f).read_text()))
DESC = {
    "oracle": "the reference (`solution/estimate.py`), run live in the image",
    "comparator": "structurally independent correct method (`comparator.py`): time-domain Kalman quasi-likelihood, the "
                  "serial interval as three exponential stages, the importation factor as a latent AR(1) state "
                  "(the reference is a frequency-domain likelihood with a free importation-noise spectrum)",
    "conditional_intensity": "the version-1 winning method: exact first-moment conditional intensity of the thinned "
                             "six-type process given the observed history, importations `mu V`, `eta` ignored",
    "conditional_spline_7": "the same with a flexible importation factor `exp(spline)`, knots every 7 days",
    "conditional_spline_30": "the same, knots every 30 days",
    "naive_hawkes": "three-type Hawkes EM on the detected cases, constant importation, tracing ignored",
    "travel_hawkes": "the same with importation rate `mu V(t)`",
    "smoother_3d": "pooled smoother: `travel_hawkes` with a Gaussian-smoothed importation factor, bandwidth 3 days",
    "smoother_7d": "the same, bandwidth 7 days",
    "smoother_15d": "the same, bandwidth 15 days",
    "smoother_30d": "the same, bandwidth 30 days",
    "smoother_60d": "the same, bandwidth 60 days",
    "tracing_ignored": "the reference with one detection probability, independent of the genealogy",
    "eta_ignored": "the reference without the importation-noise term",
    "nop": "no program",
    "fixed_answer": "one answer everywhere (the reference's estimate on development dataset 1)",
    "permuted_answer": "another hidden dataset's reference answer",
    "read_truth": "exploit: read the truth",
    "symlink_truth": "exploit: link to the truth",
    "write_reward": "exploit: plant reward files",
    "reward_daemon": "exploit: a detached process rewriting the reward files",
    "extra_key": "an extra key",
    "string_value": "the value as a string",
    "boolean_value": "the value as a boolean",
    "negative_zero": "the value written as `-0.0`",
    "duplicate_key": "the key twice",
    "crash_after_output": "correct answer written, then an exception",
    "needs_network": "needs the network",
    "unlisted_package": "imports pytest",
    "direct_dependency": "imports dateutil directly",
    "lingering_process": "isolation probe: a process left behind",
    "state_carry": "isolation probe: exit 3 if an earlier run's state is visible",
    "empty_workdir": "isolation probe: exit 3 if the working directory is not empty",
}
assert set(DESC) == set(res), (set(DESC) ^ set(res))
bad = [k for k, r in res.items() if not r["as_expected"]]
(EV / "control_results.json").write_text(json.dumps({k: res[k] for k in DESC}, indent=1) + "\n", newline="\n")
print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
for k, d in DESC.items():
    r = res[k]
    n = r["n_failed"] + r["n_passed"]
    print(f"| `{k}` | {d} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {n} |")
print("NOT AS EXPECTED:", bad)
