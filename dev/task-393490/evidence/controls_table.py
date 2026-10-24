"""Markdown controls table for the README from control_results.json (task 393490)."""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
DESC = [
    ("oracle", "reference solution"),
    ("comparator", "structurally independent correct method (replay): $ G_0 $ as a sum of Gaussian radial basis functions, "
                   "$ \\ln D $ piecewise linear, 0.28-nm grid (`solution/evidence/comparator.py`), a different model "
                   "class from the reference's cubic B-splines"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, "
                    "`/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("one_path", "crux (replay): the complete v1 reference (exact one-path likelihood, nonparametric $ G $ and $ D(x) $, noise "
                 "and coarse sampling exact), the method that solved the one-path version (`one_path_ref.py`)"),
    ("dwell_bell", "crux (replay): per-force dwell analysis (hysteresis at a and b) + Bell's law (ln tau linear in force)"),
    ("dwell_dhs", "crux: per-force dwell analysis + Dudko-Hummer-Szabo law (cubic barrier, nu = 2/3)"),
    ("dwell_quad", "crux (replay): per-force dwell analysis + ln tau quadratic in force"),
    ("hist_km", "crux: landscape from the raw tilted histograms + Kramers-Moyal diffusivity + closed-form MFPT"),
    ("km_deconv", "(replay) strongest generic nonparametric route: noise SD from increment autocovariances, Richardson-Lucy "
                  "deconvolved landscape, noise-corrected Kramers-Moyal diffusivity, closed-form MFPT"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("permuted", "the reference's answers for a different dataset (cyclic permutation)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `tau_ab_ms` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("negative_zero", "correct answers with `tau_ab_ms` written as `-1e-324` (a float parser reads `-0.0`)"),
    ("underflow_zero", "correct answers with `tau_ab_ms` written as `1e-400` (a float parser reads `0.0`)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]
res = json.loads((HERE / "control_results.json").read_text())
rows = ["| Submission | Expected | Reward | Failed checks (of 18) |", "|---|---|---|---|"]
for key, desc in DESC:
    if key not in res:
        continue
    r = res[key]
    rows.append(f"| {desc} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} |")
ok = all(r["as_expected"] for r in res.values()) and not any(r["reward_json_present"] for r in res.values())
print("\n".join(rows))
print("ALL AS EXPECTED" if ok else "MISMATCH", len(res))
for key in ("one_path", "dwell_bell", "dwell_quad", "km_deconv", "fixed_answer", "permuted"):
    if key in res:
        print(key, [f.split("::")[1][:45] for f in res[key]["failed"]])
