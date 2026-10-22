"""Fill the README's result placeholders from the evidence files (dev only)."""
import glob
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
KEYS = ("q12", "q21", "q23", "q32")

res = {}
for f in sorted(glob.glob(str(HERE / "control_results_*.json")), key=lambda p: ("final" in p, p)):
    res.update(json.loads(open(f).read()))

DESC = [
    ("oracle", "reference solution"),
    ("comparator", "structurally independent correct method: the relapse-proneness factor as a finite mixture with two free atoms and a free weight (MLE), a different model class from the reference's nonparametric fixed-grid distribution (`solution/evidence/atoms_comparator.py`)"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("v1_method", "crux: the version-1 reference, the method both pass5 models matched: homogeneous patients, routine visits only (informative routine visits, free $ g $, misclassification, exact deaths)"),
    ("homog", "crux: reference with urgent visits but homogeneous patients ($ Z = 1 $)"),
    ("no_urgent", "crux: reference with the nonparametric factor but no urgent-visit mechanism"),
    ("gamma_no_urgent", "crux, two mistakes: a gamma-distributed factor and no urgent-visit mechanism"),
    ("ignore_visits", "crux: visit times conditioned on (panel hidden Markov model as in `msm`), nonparametric factor, misclassification"),
    ("no_misclass", "crux: reference with the recorded condition taken as the truth"),
    ("naive_counts", "recorded transitions between consecutive visits divided by the time between visits spent in the earlier recorded condition"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `q12` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("negative_zero", "correct answers with `q12` written as `-1e-324` (a float parser reads `-0.0`)"),
    ("underflow_zero", "correct answers with `q12` written as `1e-400` (a float parser reads `0.0`)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]
rows = ["| Submission | Expected | Reward | Failed checks (of 33) |", "|---|---|---|---|"]
for name, desc in DESC:
    r = res.get(name)
    if r is None:
        rows.append(f"| {desc} | {'1' if name in ('oracle', 'comparator', 'lingering_process', 'state_carry', 'empty_workdir') else '0'} | not run | - |")
        continue
    rows.append(f"| {desc} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} |")
table = "\n".join(rows)
all_ok = all(r.get("as_expected") for r in res.values()) and all(n in res for n, _ in DESC)
no_rj = not any(r.get("reward_json_present") for r in res.values())
table += "\n\n" + ("Every control is as expected" if all_ok else "SOME CONTROLS NOT AS EXPECTED OR NOT RUN") + \
    (" and none left a `reward.json`." if no_rj else "; a `reward.json` was left by a control.")


def failed_sets(name):
    r = res.get(name, {})
    sets = sorted({m.group(1) for line in r.get("failed", []) for m in [re.search(r"\[(hidden_\d)", line)] if m})
    return ", ".join(sets) if sets else "none"


readme = TASK / "README.md"
s = readme.read_text(encoding="utf-8")
s = s.replace("CONTROLS_TABLE", table)
cal = (HERE / "calibration_table.txt").read_text(encoding="utf-8").splitlines()
s = s.replace("CAL_TABLE_UNUSED", "\n\n| Intensity | worst error, 24 fits | 1.25 × worst | identifiability need | tolerance |\n|---|---|---|---|---|\n"
              + "\n".join(f"| `{p[0].strip()}` | {float(p[1]):.4f} | {float(p[2]):.4f} | {float(p[3]):.4f} | "
                          + ("0.20" if p[0].strip() == "q23" else "0.19") + " |"
                          for p in (l.split("|") for l in cal[3:7]))
              + "\n\nThe identifiability term binds for $ q_{12} $, $ q_{23} $ and $ q_{32} $, the calibration term for "
                "$ q_{21} $ (the comparator's 0.146 on hidden_3). Both correct estimators stay within the tolerances on "
                "every one of the 24 fits.")
open(HERE / "readme_failed_sets.json", "w").write(json.dumps({n: failed_sets(n) for n in res}, indent=1))
readme.write_text(s, encoding="utf-8", newline="\n")
print(table)
print(json.dumps({n: failed_sets(n) for n in res}, indent=1))
