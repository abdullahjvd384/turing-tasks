"""Collect stored estimates for the replay controls from the fit outputs (<work>/cal/):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of events.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the comparator, the correct alternative and every science
                       control that has an estimate of every shipped hidden file
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs are named <method>_k0_hidden_<i>.json (k0 = the shipped file, staged byte for byte as
stage/k0/run/hidden_<i>/events.csv; its SHA-256 is checked against tests/data/hidden_<i>/hidden_events.csv).
usage: python collect_answers.py <task_dir> <work_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = Path(sys.argv[1]).resolve()
WORK = Path(sys.argv[2]).resolve()
LABELS = {"grid": "independent", "fine": "fine_variant", "naive": "naive", "iid": "iid_delay",
          "busystart": "busy_start", "nolevel": "nolevel", "smooth5": "smoother_5", "smooth15": "smoother_15",
          "smooth45": "smoother_45"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    r = json.loads(Path(p).read_text())
    return {"cascade_matrix": r["A"], "caused_fraction": r["f"]}


oracle, replay = {}, {}
for i in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{i}" / "hidden_events.csv")
    assert sha(WORK / "stage" / "k0" / "run" / f"hidden_{i}" / "events.csv") == s, f"staged hidden_{i} differs"
    oracle[s] = dict(load(WORK / "cal" / f"mh_k0_hidden_{i}.json"), order=i)
    for m, label in LABELS.items():
        p = WORK / "cal" / f"{m}_k0_hidden_{i}.json"
        if p.exists():
            replay.setdefault(label, {})[s] = load(p)
incomplete = {lab: len(v) for lab, v in replay.items() if len(v) < 6}
for lab in incomplete:
    del replay[lab]
assert sha(WORK / "stage" / "k0" / "run" / "dev_1" / "events.csv") == \
    sha(TASK / "environment" / "data" / "dataset_1" / "events.csv")
fixed = load(WORK / "cal" / "mh_k0_dev_1.json")
print("replay controls:", sorted(replay), "| dropped (missing files):", incomplete or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    (HERE / name).write_text(json.dumps(obj, indent=1), encoding="utf-8", newline="\n")
