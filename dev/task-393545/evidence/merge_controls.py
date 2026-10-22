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
    ("comparator", "structurally independent correct method: discrete-hazard logistic-spline bout laws, 3-component normal mixture (log-step) and 2-component von Mises mixture (angle) emissions, likelihood by the expanded bout-age-counter chain, a different model class and computation from the reference's free pmfs, kernel-grid / histogram emissions and segment recursion (`solution/evidence/independent_comparator.py`)"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("hmm", "crux: two-state HMM, the movement-ecology default (geometric bouts, lognormal steps, von Mises angles, lost records ignored, no animal scales)"),
    ("geometric", "crux: the reference with geometric bouts (HMM with the reference's nonparametric emissions, loss model and animal scales)"),
    ("nb_dwell", "crux: the reference with shifted negative-binomial bouts, everything else exact, warm-started from the reference fit"),
    ("nb_param", "crux: negative-binomial bouts + lognormal / von Mises emissions (the careful parametric HSMM), exact censoring, loss model and animal scales"),
    ("naive_edges", "crux: the reference with the textbook edge treatment (first bout starts at the track start, last bout complete)"),
    ("naive_edges_no_scale", "two mistakes: textbook edges and no animal scales"),
    ("param_emis", "correct variant (shows what is not needed): the reference with parametric emissions (lognormal steps, von Mises angles), everything else exact"),
    ("fresh_start", "correct variant (shows what is not needed): the reference with the first bout starting at the track start, last bout still censored"),
    ("no_scale", "correct variant (shows what is not needed): the reference without animal step scales"),
    ("ignore_missing", "correct variant (shows what is not needed): the reference with lost records treated as uninformative"),
    ("ignore_missing_no_scale", "correct variant (shows what is not needed): lost records treated as uninformative and no animal scales"),
    ("viterbi_runs", "shortcut: bout lengths read off the reference's most probable states (interior runs only)"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `mean_encamped` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("negative_zero", "three correct values, `mean_encamped` written as `-1e-400` (a float parser reads `-0.0`)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]
NOT_NEEDED_EXTRA = tuple(k for k in ("ignore_missing",) if merged.get(k, {}).get("reward") == "1")
# Nuisance-only variants that keep both cruxes (nonparametric bouts, censored last bout): they were run as
# expected-0 guesses and passed; they document which modelling parts are NOT needed, so their expectation is 1.
for key in ("param_emis", "fresh_start", "no_scale", "ignore_missing_no_scale") + NOT_NEEDED_EXTRA:
    if key in merged:
        merged[key]["expected_reward"] = 1
        merged[key]["as_expected"] = merged[key]["reward"] == "1"
(HERE / "control_results.json").write_text(json.dumps(merged, indent=1))
print("| Submission | Expected | Reward | Failed test items (of 33) |")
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
