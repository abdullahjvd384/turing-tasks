"""Collect stored estimates for the replay controls from the laptop fits of dev/task-380007/cal/ (runfit.py):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs: cal/out/<method>_hidden_<h>_k0.json (k0 = the shipped file, staged byte for byte as
cal/data/hidden_<h>_k0/trades.csv; its SHA-256 is checked against tests/data/hidden_<h>/hidden_trades.csv) for
<method> in ref, shared, firstgen, nobursts, noinherit, nolevel, indep, smoother_s3, smoother_s15;
fixed_answer from cal/out/ref_dev_1.json. A control with a missing fit is dropped (and reported), never stored for
only some files.
usage: python collect_answers.py [dev_task_dir]   (default: dev/task-380007 of this repository)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-380007"
OUT = DEV / "cal" / "out"
KEYS = ("response_matrix", "damping", "endogenous_fraction")
NEGATIVE = ("shared", "firstgen", "nobursts", "noinherit", "nolevel", "indep", "smoother_s3", "smoother_s15")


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
    for m in NEGATIVE:
        p = OUT / f"{m}_hidden_{h}_k0.json"
        if p.exists():
            replay.setdefault(m, {})[s] = load(p)
        else:
            missing.setdefault(m, []).append(h)
for m in missing:
    replay.pop(m, None)
fixed = load(OUT / "ref_dev_1.json")
print("replay controls:", sorted(replay), "| dropped (missing hidden files):", missing or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
