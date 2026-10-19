"""Merge the control result files of the parallel streams (control_results_{a..e}.json; later files
override earlier ones, so the re-runs in c replace the runs killed by a Docker restart) into
control_results.json and print the README controls table.

usage: python merge_controls.py
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
merged = {}
for part in ("a", "b", "c", "d", "e"):
    p = HERE / f"control_results_{part}.json"
    if p.exists():
        merged.update(json.loads(p.read_text()))

ROWS = [
    ("oracle", "reference solution"),
    ("mmpp", "structurally independent correct method: finite-state Markov-modulated shared level (14 free level values, one switching probability, learned jump distribution; Baum–Welch) with the latent polled times imputed, a different model class from the reference's continuous lognormal level (`solution/evidence/mmpp_comparator.py`)"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("jitter_times", "crux: reference model, each polled fault placed once uniformly in its poll interval (never revised)"),
    ("redraw_times", "crux: reference model, polled faults redrawn uniformly in their poll interval at every EM iteration (uniform position averaged over)"),
    ("poll_times", "crux: reference model, polled faults taken at their recorded poll time"),
    ("mid_times", "crux: reference model, polled faults taken at the middle of their poll interval"),
    ("smoother_1min", "crux: GPT-6's pooled nonparametric smoother of the level (sibling task), σ = 1 min"),
    ("smoother_1p5min", "crux: the same smoother, σ = 1.5 min"),
    ("smoother_2min", "crux: the same smoother, σ = 2 min"),
    ("smoother_6min", "crux: the same smoother, σ = 6 min"),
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
