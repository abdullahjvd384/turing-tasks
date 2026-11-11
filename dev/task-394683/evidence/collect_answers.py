"""Collect stored estimates from main.jsonl (run_queue.py output) for the replay controls:
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of trades.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the negative science controls
  fixed_answer.json    the reference's estimate of development dataset 1
The SHA-256 recorded by run_queue.py was taken before each fit; it is checked here against the shipped
hidden files (hidden_trades.csv is handed to the program as trades.csv, byte for byte).
usage: python collect_answers.py
"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-394683"
# negative science controls only: the correct alternatives run live (run_controls.py), never from stored outputs
CONTROLS = ("v393492", "plain", "noinherit", "meanfield", "nolevel", "hourblocks", "smoother_s3", "smoother_s15")

shipped = {}
for k in range(1, 7):
    p = TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv"
    shipped[hashlib.sha256(p.read_bytes()).hexdigest()] = k
recs = [json.loads(l) for f in ("main.jsonl", "b.jsonl", "c.jsonl") if (HERE / f).exists() for l in open(HERE / f) if l.strip()]

oracle, replay, fixed = {}, {c: {} for c in CONTROLS}, None
for r in recs:
    if r["rc"] != 0:
        continue
    d = r["data"].replace("\\", "/")
    if r["label"] == "ref" and d == "bench3/d1_k0":
        fixed = r["est"]
    if not (d.startswith("bench3/h") and d.endswith("_k0")):
        continue
    k = int(d.split("/h")[1].split("_")[0])
    assert shipped.get(r["sha256"]) == k, f"{r['label']} {r['data']}: hash does not match the shipped file"
    if r["label"] == "ref":
        oracle[r["sha256"]] = dict(r["est"], order=k)
    elif r["label"] in replay:
        replay[r["label"]][r["sha256"]] = r["est"]
missing = [(c, k) for c in CONTROLS for s, k in shipped.items() if s not in replay[c]] + \
          [("ref", k) for s, k in shipped.items() if s not in oracle]
print("missing:", missing or "none")
(HERE / "oracle_answers.json").write_text(json.dumps(oracle, indent=1))
(HERE / "replay_answers.json").write_text(json.dumps(replay, indent=1))
if fixed is not None:
    (HERE / "fixed_answer.json").write_text(json.dumps(fixed, indent=1))
print("written", len(oracle), {c: len(v) for c, v in replay.items()}, "fixed" if fixed else "no fixed answer")
