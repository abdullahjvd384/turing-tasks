"""Collect stored estimates for the replay controls from the laptop fits of dev/task-404488/v3cal/fits/ (runfit.py, runq.py):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs: v3cal/fits/<method>/hidden_<h>_k0.json, fitted on v3cal/data/hidden_<h>_k0/trades.csv (a byte-for-byte
copy of tests/data/hidden_<h>/hidden_trades.csv: its SHA-256 is checked here), for <method> in ref (the reference) and
the negative science controls
  perfect     the reference with exact reading (eps = delta = 0: a trade is a cut iff its decision differs from the
              previous trade's on its instrument)
  indep       the reference with three independent instrument levels (no common factor)
  v393492    #393492's estimator unchanged (no supersession; it reports no abandoned share: stored as 0)
  lastprint   the reference with every later trade on the instrument ending a trade's liveness (no decisions)
  linear      the reference with nothing ever superseded
  merge2      the reference with heuristic decisions (runs of an instrument's trades within 2 s)
  nolevel     the reference with the activity level fixed at 1
  merge2_nolevel the two mistakes merge2 and nolevel together (opposite-sign spectral-radius biases)
  smoother_s3 GPT-6's pooled level smoother (smoother_gpt.py: plain Hawkes sum, no bursts), width 3 x 120 s; abandoned share 0
  smoother_s15 the same at width 15 x 120 s (30 min)
  approx_em   an approximate EM (an independent estimator, kept unchanged in dev/task-404488/claude_sol:
              Gaussian-smoothed level at 60 and 90 min, soft burst and
              reaction responsibilities, decisions by hard assignment, abandoned share from sampled partitions)
fixed_answer from v3cal/fits/ref/dev_1.json. Each fit output is a JSON object holding at least the three output keys
(branching_matrix, endogenous_fraction, abandoned_share); extra keys (secs) are ignored.
A control with a missing fit is dropped (and reported), never stored for only some files.
usage: python collect_answers.py [dev_task_dir]   (default: dev/task-404488 of this repository)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else TASK.parents[1] / "dev" / "task-404488"
FITS = DEV / "v3cal" / "fits"
DATA = DEV / "v3cal" / "data"
KEYS = ("branching_matrix", "endogenous_fraction", "abandoned_share")
NEGATIVE = ("perfect", "indep", "v393492", "lastprint", "linear", "merge2", "nolevel", "merge2_nolevel", "smoother_s3",
            "smoother_s15", "approx_em")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    """The three output keys of one fit output (a method without an abandonment mechanism stores 0)."""
    r = json.loads(Path(p).read_text())
    r.setdefault("abandoned_share", [0.0, 0.0, 0.0])
    return {k: r[k] for k in KEYS}


oracle, replay, missing = {}, {}, {}
for h in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{h}" / "hidden_trades.csv")
    assert sha(DATA / f"hidden_{h}_k0" / "trades.csv") == s, \
        f"v3cal/data/hidden_{h}_k0/trades.csv differs from the shipped hidden_{h}"
    oracle[s] = dict(load(FITS / "ref" / f"hidden_{h}_k0.json"), order=h)
    for m in NEGATIVE:
        p = FITS / m / f"hidden_{h}_k0.json"
        if p.exists():
            replay.setdefault(m, {})[s] = load(p)
        else:
            missing.setdefault(m, []).append(h)
for m in missing:
    replay.pop(m, None)
assert len(oracle) == 6, "two shipped hidden files have the same trades.csv"
fixed = load(FITS / "ref" / "dev_1.json")
print("replay controls:", sorted(replay), "| dropped (missing hidden files):", missing or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
