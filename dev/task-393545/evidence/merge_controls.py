"""Merge the control result files of the parallel streams (control_results_{a..g}.json; later files override
earlier ones) into control_results.json and print the README controls table (task 393545).

usage: python merge_controls.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
merged = {}
for part in ("a", "b", "c", "d", "e", "f", "g"):
    p = HERE / f"control_results_{part}.json"
    if p.exists():
        merged.update(json.loads(p.read_text()))

ROWS = [
    ("oracle", "reference solution"),
    ("comparator", "structurally independent correct method: parametric three-component log-normal tempo law on 9 nodes, 20-knot (log-spaced) piecewise-linear base densities, mixture emissions, likelihood by the expanded bout-age-counter chain under every node; a different model class and computation from the reference's free tempo weights, histogram base laws and segment recursion (`solution/evidence/independent_comparator.py`)"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("pooled", "crux: exact nonparametric HSMM with one bout law per state for all animals (the v3 reference: stationary start, censored last bout, loss model, animal step scales), SD from per-animal ratios"),
    ("ratio", "crux: per-animal ratio estimator (expected hours in a state / expected number of its bouts, under the pooled fit), mean and SD over the animals"),
    ("viterbi", "crux: per-animal mean of the complete bouts decoded by the pooled fit, mean and SD over the animals"),
    ("hmm", "crux: two-state HMM, the movement-ecology default (geometric bouts, lognormal steps, von Mises angles, loss ignored, no animal scales), SD from per-animal ratios"),
    ("frailty_naive", "crux: the reference's heterogeneous-animal model with the textbook edge treatment (first bout starts at the track start, last bout complete)"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `mean_encamped` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("negative_zero", "two correct values, `mean_encamped` written as `-1e-400` (a float parser reads `-0.0`)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]
(HERE / "control_results.json").write_text(json.dumps(merged, indent=1))
print("| Submission | Expected | Reward | Failed test items (of 27) |")
print("|---|---|---|---|")
bad = []
for key, label in ROWS:
    r = merged.get(key)
    if r is None:
        bad.append(f"{key}: not run")
        continue
    print(f"| {label} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} |")
    if not r["as_expected"] or r.get("reward_json_present"):
        bad.append(f"{key}: reward {r['reward']} (expected {r['expected_reward']}), reward.json {r.get('reward_json_present')}")
extra = sorted(set(merged) - {k for k, _ in ROWS})
print("\nNOT AS EXPECTED:" if bad else "\nall controls as expected, no reward.json left", *bad, sep="\n  ")
if extra:
    print("not in the table:", extra)
for key, label in ROWS:
    r = merged.get(key)
    if r and r["failed"]:
        print(f"\n{key}:", *r["failed"][:12], sep="\n  ")
