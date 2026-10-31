"""Collect stored estimates (run_method.py output, main*.jsonl.w*) for the replay controls:
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of calls.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the science controls and the correct alternatives
  fixed_answer.json    the reference's estimate of development dataset 1
The fits ran on dev/task-393474/shipped/<name>/calls.csv; each copy is checked here byte for byte against the
shipped hidden_calls.csv (handed to the program as calls.csv by the verifier).
usage: python collect_answers.py
"""
import glob
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393474"
CONTROLS = ("plain", "warmstart", "nocm", "nolevel", "hourblocks", "smoother_s1p5",
            "smoother_s3", "smoother_s15", "independent", "exact_variant")

sha = {}
for k in range(1, 7):
    shipped = (TASK / "tests" / "data" / f"hidden_{k}" / "hidden_calls.csv").read_bytes()
    copy = (HERE.parent / "shipped" / f"hidden_{k}" / "calls.csv").read_bytes()
    assert shipped == copy, f"hidden_{k}: the fitted copy differs from the shipped file"
    sha[f"hidden_{k}"] = hashlib.sha256(shipped).hexdigest()
recs = [json.loads(l) for f in sorted(glob.glob(str(HERE / "main*.jsonl.w*"))) for l in open(f) if l.strip()]
oracle, replay, fixed = {}, {c: {} for c in CONTROLS}, None
for r in recs:
    name = r["data"].rsplit("/", 1)[1]
    if r["tag"] == "ref_dev" and name == "dataset_1":
        fixed = r["est"]
    if not r["data"].startswith("../shipped/hidden_"):
        continue
    if r["tag"] == "ref":
        oracle[sha[name]] = dict(r["est"], order=int(name.split("_")[1]))
    elif r["tag"] in replay:
        replay[r["tag"]][sha[name]] = r["est"]
missing = [(c, k) for c in CONTROLS for k, s in sha.items() if s not in replay[c]] + \
          [("ref", k) for k, s in sha.items() if s not in oracle]
print("missing:", missing or "none")
(HERE / "oracle_answers.json").write_text(json.dumps(oracle, indent=1))
(HERE / "replay_answers.json").write_text(json.dumps(replay, indent=1))
if fixed is not None:
    (HERE / "fixed_answer.json").write_text(json.dumps(fixed, indent=1))
print("written", len(oracle), {c: len(v) for c, v in replay.items()}, "fixed" if fixed else "no fixed answer")
