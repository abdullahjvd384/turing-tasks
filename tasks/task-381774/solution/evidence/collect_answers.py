"""Collect stored estimates from the fit records (make_records.py) for the replay controls:
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of calls.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {method: {sha256: estimate}} for every other label (science controls, the comparator and
                       the correct alternatives) that has an estimate of every shipped hidden file
  fixed_answer.json    the reference's estimate of development dataset 1
A record is used only if the SHA-256 of the calls.csv the fit read (make_records.py) equals that of a shipped file
(hidden_calls.csv is handed to the program as calls.csv, byte for byte), so calibration realisations and stale
fits of earlier files are ignored whatever their paths.
usage: python collect_answers.py <records.jsonl> [more.jsonl ...]   (label of the reference: "ref")
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


shipped = {sha(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_calls.csv"): k for k in range(1, 7)}
dev1 = sha(TASK / "environment" / "data" / "dataset_1" / "calls.csv")
recs = [json.loads(l) for f in sys.argv[1:] for l in open(f) if l.strip()]

oracle, replay, fixed = {}, {}, None
for r in recs:                                   # later records of the same label and file win
    if r.get("rc") != 0 or "est" not in r:
        continue
    est = {k: r["est"][k] for k in ("response_matrix", "response_fraction")}
    if r["label"] == "ref" and r["sha256"] == dev1:
        fixed = est
    k = shipped.get(r["sha256"])
    if k is None:
        continue
    if r["label"] == "ref":
        oracle[r["sha256"]] = dict(est, order=k)
    else:
        replay.setdefault(r["label"], {})[r["sha256"]] = est
incomplete = {lab: sorted(shipped[s] for s in shipped if s not in v) for lab, v in replay.items() if len(v) < 6}
for lab in incomplete:
    del replay[lab]
print("reference: hidden files covered", sorted(v["order"] for v in oracle.values()))
print("replay methods:", sorted(replay), "| dropped (missing files):", incomplete or "none")
(HERE / "oracle_answers.json").write_text(json.dumps(oracle, indent=1), encoding="utf-8")
(HERE / "replay_answers.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
if fixed is not None:
    (HERE / "fixed_answer.json").write_text(json.dumps(fixed, indent=1), encoding="utf-8")
print("written", len(oracle), {c: len(v) for c, v in replay.items()}, "fixed" if fixed else "no fixed answer")
