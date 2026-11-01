"""Collect stored estimates for the replay controls from the fit outputs of dev/task-404460/cal/:
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the comparator, the correct alternatives and every
                       science control that has an estimate of every shipped hidden file
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs are named <method>_k0_hidden_<i>.json (k0 = the shipped file, staged byte for byte as
val/hidden_<i>_k0/trades.csv; its SHA-256 is checked against tests/data/hidden_<i>/hidden_trades.csv).
rho_trade is derived from the reference's own fit (diagnostics: the spectral radius of the trade-weighted
trade-level matrix replaces the reflexivity index; decision matrix and fractions unchanged).
usage: python collect_answers.py <dev_task_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
DEV = Path(sys.argv[1]).resolve()
KEYS = ("decision_matrix", "reflexivity_index", "endogenous_fraction")
LABELS = {"mmpp": "independent", "arlevel": "ar_level", "exact": "exact_variant", "v393492": "v393492",
          "shared": "shared", "plain": "plain", "noinherit": "noinherit", "aggregate2": "aggregate2",
          "nolevel": "nolevel", "hourblocks": "hourblocks", "smoother_s3": "smoother_s3",
          "smoother_s15": "smoother_s15"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    r = json.loads(Path(p).read_text())
    return {k: r[k] for k in KEYS}


oracle, replay = {}, {}
for i in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{i}" / "hidden_trades.csv")
    assert sha(DEV / "val" / f"hidden_{i}_k0" / "trades.csv") == s, f"staged hidden_{i} differs from the shipped file"
    ref = DEV / "cal" / f"ref_k0_hidden_{i}.json"
    oracle[s] = dict(load(ref), order=i)
    diag = json.loads((DEV / "cal" / f"ref_k0_hidden_{i}.diag.json").read_text())
    replay.setdefault("rho_trade", {})[s] = dict(load(ref), reflexivity_index=round(diag["rho_trade_weighted"], 6))
    for m, label in LABELS.items():
        p = DEV / "cal" / f"{m}_k0_hidden_{i}.json"
        if p.exists():
            replay.setdefault(label, {})[s] = load(p)
incomplete = {lab: len(v) for lab, v in replay.items() if len(v) < 6}
for lab in incomplete:
    del replay[lab]
fixed = load(DEV / "cal" / "devref_dataset_1.json")
assert sha(DEV / "shipped" / "environment" / "data" / "dataset_1" / "trades.csv") == \
    sha(TASK / "environment" / "data" / "dataset_1" / "trades.csv")
print("replay controls:", sorted(replay), "| dropped (missing files):", incomplete or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    (HERE / name).write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
