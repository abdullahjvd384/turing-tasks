"""Collect stored estimates for the replay controls from the fit outputs of dev/task-404404/cal/:
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs are named <method>_k0_hidden_<i>.json (k0 = the shipped file, staged byte for byte as
dev/task-404404/shipped/hidden_<i>/trades.csv; its SHA-256 is checked against tests/data/hidden_<i>/hidden_trades.csv).
usage: python collect_answers.py <dev_task_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve()
KEYS = ("same_side_response", "opposite_side_response", "imbalance_reflexivity", "endogenous_fraction",
        "misclassified_fraction")
NEGATIVE = ("face", "blind", "tied", "indep", "thresh0p2", "thresh0p5", "thresh2", "thresh3", "thresh5", "indeptied", "indepthresh2", "nolevel", "noburst", "noinherit",
            "smoother_s3", "smoother_s15")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    r = json.loads(Path(p).read_text())
    return {k: r[k] for k in KEYS}


oracle, replay = {}, {}
for i in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{i}" / "hidden_trades.csv")
    assert sha(DEV / "shipped" / f"hidden_{i}" / "trades.csv") == s, f"staged hidden_{i} differs from the shipped file"
    oracle[s] = dict(load(DEV / "cal" / f"ref_k0_hidden_{i}.json"), order=i)
    for m in NEGATIVE:
        p = DEV / "cal" / f"{m}_k0_hidden_{i}.json"
        if p.exists():
            replay.setdefault(m, {})[s] = load(p)
incomplete = {lab: len(v) for lab, v in replay.items() if len(v) < 6}
for lab in incomplete:
    del replay[lab]
fixed = load(DEV / "cal" / "ref_dev_1.json")
print("replay controls:", sorted(replay), "| dropped (missing files):", incomplete or "none",
      "| never stored:", sorted(set(NEGATIVE) - set(replay) - set(incomplete)) or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
