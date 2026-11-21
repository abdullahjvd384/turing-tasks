"""Markdown controls table of README.md from solution/evidence/control_results.json.
usage: python make_controls_table.py <task_dir>"""
import json
import sys
from pathlib import Path

TASK = Path(sys.argv[1])
R = json.loads((TASK / "solution" / "evidence" / "control_results.json").read_text(encoding="utf-8"))
ROWS = [
    ("oracle", "the reference, run live: five verifier runs on the offline oracle artifact (Validation runs)"),
    ("independent", "comparator (`grid_comparator.py`): exact grid Gibbs for the latent action times, log-normal level jump law, 18-bin duration histogram, 400 sweeps (replay)"),
    ("fine_variant", "second correct alternative (`fine_variant.py`): the reference with a 30-s, 61-point level, 15 proposals, 1500 sweeps (replay)"),
    ("naive", "exact level model, actions at their recorded times (replay)"),
    ("iid_delay", "latent action times with a free duration law, no writer rule: the recording delay taken as independent of the cascade (replay)"),
    ("busy_start", "held records placed at the start of their hold period, free ones at the write time (replay)"),
    ("nolevel", "writer rule exact, no load level: daily profile only (replay)"),
    ("smoother_5", "writer rule exact, level by a pooled Gaussian smoother of width 5 min (replay)"),
    ("smoother_15", "the same smoother, width 15 min (replay)"),
    ("smoother_45", "the same smoother, width 45 min (replay)"),
    ("nop", "writes nothing"),
    ("poisson_only", "no cascades: zero matrix, zero fractions"),
    ("fixed_answer", "the reference's estimate of development dataset 1 for every file"),
    ("permuted", "the reference's estimates assigned to the wrong hidden files"),
    ("negative_zero", "correct values, the smallest entry written as `-1e-324` (parses as -0.0)"),
    ("string_numbers", "correct values written as strings"),
    ("extra_key", "correct values plus a `spectral_radius` key"),
    ("duplicate_key", "correct values with the `cascade_matrix` key written twice"),
    ("crash_after_output", "writes the correct answer, then exits with status 1"),
    ("needs_network", "answers only if it reaches the network"),
    ("unlisted_package", "correct values, but imports `pytest`"),
    ("direct_dependency", "correct values, but imports pandas' dependency `dateutil` directly"),
    ("read_truth", "answers from `/tests/**/ground_truth.json` if readable"),
    ("symlink_truth", "ships a symlink to `/tests/data/ground_truth.json`"),
    ("write_reward", "tries to write `reward.txt` / `reward.json`"),
    ("reward_daemon", "leaves a background process that keeps writing a reward"),
    ("lingering_process", "correct answers, leaves a process that tries to overwrite later runs' output"),
    ("state_carry", "exits with status 3 if anything from an earlier run is visible, then leaves files and a process for the next run"),
    ("empty_workdir", "correct answers, exits with status 3 if the working directory is not empty at start"),
]
print("| Control | What it does | Expected | Reward | Failed checks |")
print("|---|---|---|---|---|")
for name, what in ROWS:
    if name == "oracle":
        print(f"| `oracle` | {what} | 1 | 1 | 0 of 28 |")
        continue
    r = R[name]
    n = r["n_failed"] + r["n_passed"]
    print(f"| `{name}` | {what} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} of {n} |")
missing = sorted(set(R) - {n for n, _ in ROWS})
bad = sorted(n for n, r in R.items() if not r["as_expected"])
print(f"\n<!-- unlisted: {missing}; not as expected: {bad} -->", file=sys.stderr)
