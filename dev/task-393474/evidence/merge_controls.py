"""Merge the control result files of the parallel streams (control_results_{a..e}.json; later files
override earlier ones, so the re-runs in c replace the runs killed by a Docker restart) into
control_results.json and print the README controls table.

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
    ("mmpp", "structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, free 14 × 14 transition matrix; Baum–Welch) with the suppressed and outage errors imputed, a different model class from the reference's fixed-grid level with a parametric jump-or-AR(1) transition (`solution/evidence/mmpp_comparator.py`)"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("ignore_suppressed", "crux: reference level model, logged errors fitted as if they were all the errors (suppression counts unused)"),
    ("uniform_local", "crux: suppressed errors placed uniformly after each interval's last logged error, types in proportion to that interval's logged errors, kept fixed; reference level model"),
    ("uniform_global", "crux: suppressed errors placed uniformly after each interval's last logged error, types in proportion to the dataset's logged type shares, kept fixed; reference level model"),
    ("session_level", "crux: suppressed and outage errors imputed as in the reference, one constant level per night"),
    ("global_session", "crux, two mistakes combined: the uniform_global fill and one level per night"),
    ("smoother_1min", "crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min, on the uniform_global-filled errors"),
    ("smoother_1p5min", "crux: the same smoother, σ = 1.5 min"),
    ("nop", "empty `/root/estimator`"),
    ("poisson_only", "no excitation (A = 0, f = 0)"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `branching_matrix` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("negative_zero", "correct answers with one matrix entry written as `-1e-324` (a float parser reads `-0.0`)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]

(HERE / "control_results.json").write_text(json.dumps(merged, indent=1))
print("| Submission | Expected | Reward | Failed checks (of 27) |")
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
