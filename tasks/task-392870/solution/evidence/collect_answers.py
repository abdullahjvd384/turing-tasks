"""Collect stored estimates for the replay controls from the laptop fits of dev/task-392870 (runfit.py):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs: out/<method>_hidden_<h>_k0.json, each {"method", "data", "secs", "answer": {branching_matrix,
endogenous_fraction, news_fraction}, "diag"} (k0 = the shipped file, staged byte for byte as
cal/hidden_<h>_k0/trades.csv and record.csv; both SHA-256 are checked against tests/data/hidden_<h>/hidden_trades.csv
and hidden_record.csv) for <method> in ref and NEGATIVE below; fixed_answer from out/ref_dev_1_k0.json. A control
with a missing fit is dropped (and reported), never stored for only some files. A fit output whose "answer" breaks
the output contract (keys, shapes, signs, fractions in [0, 1]) stops the script.
usage: python collect_answers.py [dev_task_dir]   (default: dev/task-392870 of this repository)
"""
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-392870"
OUT = DEV / "out"
CAL = DEV / "cal"
N_HIDDEN = 6
D = 3
KEYS = ("branching_matrix", "endogenous_fraction", "news_fraction")
NEGATIVE = ("nonews", "noboost", "fastlevel", "noburst", "noinherit", "nolevel", "detect", "smoother_s3", "smoother_s15")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    """The three output keys of one fit output (its "answer" field), checked against the output contract."""
    r = json.loads(Path(p).read_text())
    ans = r["answer"] if "answer" in r else r
    assert set(ans) == set(KEYS), f"{p}: answer keys {sorted(ans)}"
    A, f, n = (ans[k] for k in KEYS)
    assert len(A) == D and all(len(row) == D for row in A), f"{p}: branching_matrix is not {D} x {D}"
    assert len(f) == D and len(n) == D, f"{p}: fractions must have {D} entries"
    vals = [x for row in A for x in row] + list(f) + list(n)
    assert all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) for x in vals), \
        f"{p}: non-numeric or non-finite entries"
    assert all(x >= 0 for row in A for x in row), f"{p}: negative branching_matrix entry"
    assert all(0 <= x <= 1 for x in list(f) + list(n)), f"{p}: fraction outside [0, 1]"
    return {k: ans[k] for k in KEYS}


oracle, replay, missing = {}, {}, {}
for h in range(1, N_HIDDEN + 1):
    shipped = TASK / "tests" / "data" / f"hidden_{h}"
    s = sha(shipped / "hidden_trades.csv")
    staged = CAL / f"hidden_{h}_k0"
    assert sha(staged / "trades.csv") == s, f"staged hidden_{h}_k0/trades.csv differs from the shipped hidden_{h}"
    assert sha(staged / "record.csv") == sha(shipped / "hidden_record.csv"), \
        f"staged hidden_{h}_k0/record.csv differs from the shipped hidden_{h}"
    oracle[s] = dict(load(OUT / f"ref_hidden_{h}_k0.json"), order=h)
    for m in NEGATIVE:
        p = OUT / f"{m}_hidden_{h}_k0.json"
        if p.exists():
            replay.setdefault(m, {})[s] = load(p)
        else:
            missing.setdefault(m, []).append(h)
for m in missing:
    replay.pop(m, None)
fixed = load(OUT / "ref_dev_1_k0.json")
print("replay controls:", sorted(replay), "| dropped (missing hidden files):", missing or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
