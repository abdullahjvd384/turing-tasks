"""Compose tasks/task-393545/README.md from readme_template.md and the measured evidence (dev only).

Reads solution/evidence/{calibration_runs.jsonl, profile_table.txt, control_results.json, facts.txt, runs.txt}
and the tolerances in tests/test_state.py; writes the README. usage: python fill_readme.py
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "tasks", "task-393545")
EV = os.path.join(TASK, "solution", "evidence")
src = open(os.path.join(TASK, "tests", "test_state.py"), encoding="utf-8").read()
TG = float(re.search(r"^TOL_GAMMA = ([0-9.]+)", src, re.M).group(1))
TD = float(re.search(r"^TOL_DELTA = ([0-9.]+)", src, re.M).group(1))
cal = [json.loads(l) for l in open(os.path.join(EV, "calibration_runs.jsonl"))]
ctl = json.load(open(os.path.join(EV, "control_results.json")))
prof = open(os.path.join(EV, "profile_table.txt"), encoding="utf-8").read()
runs = open(os.path.join(EV, "runs.txt"), encoding="utf-8").read()
P = json.load(open(os.path.join(HERE, "readme_numbers.json")))       # numbers written by finalize step

ROWS = [
    ("oracle", "reference solution"),
    ("comparator", "structurally independent correct method: $ W $ on a fixed 11-level grid with free stationary weights and a "
                   "reversible redraw + nearest-neighbour kernel, $ \\alpha $ on a fixed half-integer grid, its own forward-backward and "
                   "M-step (`solution/evidence/comparator.py`), a different model class from the reference's free 6-state chain"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, "
                    "`/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("pooled_logit", "crux: pooled logit of the report on $ (1, \\text{previous report}, x_t) $"),
    ("wooldridge", "crux: dynamic random-effects logit with Wooldridge's (2005) initial-condition solution (no $ W $)"),
    ("no_persistence", "crux: the reference without $ W $ (nonparametric $ \\alpha $, misreporting, stationary start)"),
    ("no_misclass", "crux: the reference with $ W $, but the reports taken as the true statuses"),
    ("verified_patch", "crux: the reference with $ W $, reports replaced by the verified value where there is one, the rest "
                       "taken as true statuses"),
    ("local_level_2", "generic local smoother: Wooldridge's estimator + each person's local level (logit of the mean state over "
                      "months $ t \\pm 2 $ other than $ t-1, t $)"),
    ("local_level_8", "generic local smoother, $ t \\pm 8 $"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "one plausible answer for every dataset (the generating values of development dataset 1)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `gamma` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("delta_above_one", "correct `gamma`, `delta` written as `1.0000000000000001` (a float parser reads 1.0)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]
ntests = None
table = ["| Submission | Expected | Reward | Failed checks (of {N}) |", "|---|---|---|---|"]
EXPECT1 = {"oracle", "comparator", "lingering_process", "state_carry", "empty_workdir"}
for key, label in ROWS:
    r = ctl.get(key)
    if r is None:                      # not yet graded when this README was built
        table.append(f"| {label} | {1 if key in EXPECT1 else 0} | pending | pending |")
        continue
    n = r["n_failed"] + r["n_passed"]
    ntests = ntests or n
    exp = "—" if r["expected_reward"] is None else str(r["expected_reward"])
    table.append(f"| {label} | {exp} | {r['reward']} | {r['n_failed']} |")
table[0] = table[0].replace("{N}", str(ntests or 18))

v = open(os.path.join(HERE, "readme_verification.md"), encoding="utf-8").read()
v = v.format(TG=TG, TD=TD, TABLE="\n".join(table), NT=ntests, **P)
t = open(os.path.join(HERE, "readme_template.md"), encoding="utf-8").read()
t = t.replace("{FLAT}", P["FLAT"]).replace("{ORACLE_TIME}", P["ORACLE_TIME"]).replace("{VERIFICATION}", v)
open(os.path.join(TASK, "README.md"), "w", encoding="utf-8", newline="\n").write(t)
print("README written")
