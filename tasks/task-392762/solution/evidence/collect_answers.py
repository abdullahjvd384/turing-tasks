"""Collect stored estimates for the replay controls from the laptop fits of dev/task-392762/cal/ (runfit.py):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  approximation_answers.json  the same for the two approximations of the stated model (exo: every exogenous
                       decision may be anticipated; indep: independent instrument levels, no common factor), which
                       stay within the class-wide bounds: reported by control_margins.py, never graded as controls
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs: cal/out/<method>_hidden_<h>_k0.json (k0 = the shipped file, staged byte for byte as
cal/data/hidden_<h>_k0/trades.csv; its SHA-256 is checked against tests/data/hidden_<h>/hidden_trades.csv) for
<method> in none, bursts, nocomp, nolevel, indep, exo, v393492, smoother_s3, smoother_s15 and ref; noinherit is the reporting
variant of the reference fit, cal/out/ref_hidden_<h>_k0.noinherit.json; fixed_answer from cal/out/ref_dev_1.json.
A control with a missing fit is dropped (and reported), never stored for only some files.
usage: python collect_answers.py [dev_task_dir]   (default: dev/task-392762 of this repository)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-392762"
OUT = DEV / "cal" / "out"
KEYS = ("branching_matrix", "endogenous_fraction", "anticipatory_fraction")
NEGATIVE = {"none": "none_hidden_{h}_k0.json", "bursts": "bursts_hidden_{h}_k0.json",
            "nocomp": "nocomp_hidden_{h}_k0.json", "nolevel": "nolevel_hidden_{h}_k0.json",
            "noinherit": "ref_hidden_{h}_k0.noinherit.json", "v393492": "v393492_hidden_{h}_k0.json",
            "smoother_s3": "smoother_s3_hidden_{h}_k0.json", "smoother_s15": "smoother_s15_hidden_{h}_k0.json"}
APPROX = {"exo": "exo_hidden_{h}_k0.json", "indep": "indep_hidden_{h}_k0.json"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    r = json.loads(Path(p).read_text())
    return {k: r[k] for k in KEYS}


oracle, replay, missing = {}, {}, {}
for h in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{h}" / "hidden_trades.csv")
    assert sha(DEV / "cal" / "data" / f"hidden_{h}_k0" / "trades.csv") == s, \
        f"staged hidden_{h}_k0 differs from the shipped hidden_{h}"
    oracle[s] = dict(load(OUT / f"ref_hidden_{h}_k0.json"), order=h)
    for m, pattern in list(NEGATIVE.items()) + list(APPROX.items()):
        p = OUT / pattern.format(h=h)
        if p.exists():
            replay.setdefault(m, {})[s] = load(p)
        else:
            missing.setdefault(m, []).append(h)
for m in missing:
    replay.pop(m, None)
approx = {m: replay.pop(m) for m in APPROX if m in replay}
fixed = load(OUT / "ref_dev_1.json")
print("replay controls:", sorted(replay), "| approximations:", sorted(approx),
      "| dropped (missing hidden files):", missing or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay),
                  ("approximation_answers.json", approx), ("fixed_answer.json", fixed)):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
