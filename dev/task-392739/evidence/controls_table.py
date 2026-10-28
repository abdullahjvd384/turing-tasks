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
    "comparator": "structurally independent correct method (`comparator.py`): Whittle fit of the cross-spectra of daily "
                  "counts, flagged importations against other detected cases, `S_OI = (H - I) S_II` with the six-type "
                  "transfer function; no latent events, no likelihood of the line list",
    "naive_hawkes": "three-type Hawkes EM on the detected cases, constant importation, flags ignored",
    "rescaled_naive": "`naive_hawkes` divided by the detection share implied by `pi_symptom`, `pi_trace`",
    "detected_parents": "flagged importations as background, every other case caused by a detected case",
    "tracing_ignored": "the reference with one detection probability, independent of the genealogy",
    "smoother_7d": "generic smoother: `naive_hawkes` with a Gaussian-smoothed importation level, bandwidth 7 days",
    "smoother_15d": "the same, bandwidth 15 days",
    "smoother_20d": "the same, bandwidth 20 days",
    "smoother_30d": "the same, bandwidth 30 days",
    "smoother_45d": "the same, bandwidth 45 days",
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
