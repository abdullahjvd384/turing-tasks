"""Merge the control result files of the parallel streams (control_results_{a..e}.json; later files
override earlier ones, so the re-runs in c replace the runs killed by a Docker restart) into
control_results.json and print the README controls table.

usage: python merge_controls.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
merged = {}
for part in ("a", "b", "c", "d", "e", "v11a", "v11b", "v11c"):   # v11a/b: final code and verifier (2026-10-30), override
    p = HERE / f"control_results_{part}.json"
    if p.exists():
        merged.update(json.loads(p.read_text()))

ROWS = [
    ("oracle", "reference solution"),
    ("mmpp", "correct method with an independent level model: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the suppressed alarms imputed, a different model class from the reference's continuous lognormal level; kernel, excitation and lockout imputation shared with the reference (`solution/evidence/mmpp_comparator.py`)"),
    ("full_imputation", "second correct alternative: the reference's code with the outage alarms imputed as well (30-s latent windows per type, same Metropolis–Hastings move, compensators over whole shifts), so its likelihood has no outage approximation (`solution/evidence/full_imputation_variant.py`)"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("mask_lockout", "crux: reference level model, each type's lockout windows masked out of its likelihood, suppressed alarms not restored"),
    ("session_level", "crux: suppressed alarms imputed as in the reference, one constant level per shift"),
    ("mask_session", "crux, two mistakes combined: masked lockouts and one level per shift"),
    ("ignore_lockout", "crux: reference level model, lockout ignored"),
    ("smoother_1min", "crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min"),
    ("smoother_1p5min", "crux: the same smoother, σ = 1.5 min"),
    ("nop", "empty `/root/estimator`"),
    ("poisson_only", "no excitation (A = 0, f = 0)"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("permuted", "correct answers with the type labels relabelled cyclically (matrix rows, columns and fractions moved together; spectral radius unchanged)"),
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
