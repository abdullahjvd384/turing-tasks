"""Collect stored estimates for the replay controls (run from the repo root):
  oracle_answers.json  the reference's estimates of the six shipped hidden files, keyed by the SHA-256 of
                       hidden_trades.csv (handed to the program as trades.csv, byte for byte), with "order" = index
  replay_answers.json  {control: {sha256: estimate}} for the negative science controls
  fixed_answer.json    the reference's estimate of development dataset 1
Sources: dev/task-393445/val/out/ref_hidden_<k>_k0.json (reference, shipped files), ctl/out/<method>_hidden_<k>_k0.json
(negative controls), ctl/out/ref_dev1.json. #393492's estimator has no fast share: its stored answer gets 0.
usage: python dev/task-393445/evidence/collect_answers.py
"""
import hashlib
import json
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
TASK = DEV.parents[1] / "tasks" / "task-393445"
EVID = DEV / "evidence"
NAMES = {"v393492": "v393492", "nolegs": "nolegs", "noasym": "noasym", "legnofast": "legnofast", "nofast": "nofast",
         "noinherit": "noinherit", "nolevel": "nolevel", "aggregate2": "aggregate2",
         "smoothers3": "smoother_s3", "smoothers15": "smoother_s15",
         "noasymlegnofast": "noasym_legnofast"}


def norm(r):
    return {"branching_matrix": r["branching_matrix"], "endogenous_fraction": r["endogenous_fraction"],
            "fast_share": r.get("fast_share", [0.0, 0.0, 0.0])}


oracle, replay, missing = {}, {v: {} for v in NAMES.values()}, []
for k in range(1, 7):
    shipped = (TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv").read_bytes()
    copy = (DEV / "val" / f"hidden_{k}_k0" / "trades.csv").read_bytes()
    assert copy == shipped, f"val/hidden_{k}_k0 differs from the shipped file"
    sha = hashlib.sha256(shipped).hexdigest()
    p = DEV / "val" / "out" / f"ref_hidden_{k}_k0.json"
    if p.exists():
        oracle[sha] = dict(norm(json.loads(p.read_text())), order=k)
    else:
        missing.append(("ref", k))
    for meth, name in NAMES.items():
        p = DEV / "ctl" / "out" / f"{meth}_hidden_{k}_k0.json"
        if p.exists():
            replay[name][sha] = norm(json.loads(p.read_text()))
        else:
            missing.append((name, k))
print("missing:", missing or "none")
(EVID / "oracle_answers.json").write_text(json.dumps(oracle, indent=1), newline="\n")
(EVID / "replay_answers.json").write_text(json.dumps(replay, indent=1), newline="\n")
fx = DEV / "ctl" / "out" / "ref_dev1.json"
if fx.exists():
    (EVID / "fixed_answer.json").write_text(json.dumps(norm(json.loads(fx.read_text())), indent=1), newline="\n")
print("written", len(oracle), {c: len(v) for c, v in replay.items()}, "fixed" if fx.exists() else "no fixed answer")
