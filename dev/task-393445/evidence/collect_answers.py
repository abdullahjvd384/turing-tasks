"""Stored answers for the replay / exploit controls (controls.py), from the fits on the shipped files (fits_main.jsonl).

  oracle_answers.json  {sha256(calls.csv): reference estimate + "order" (hidden index)}   (exploit / isolation probes)
  replay_answers.json  {control: {sha256(calls.csv): estimate}}                         (beta0, nocm, smoother_w2/w8)
  fixed_answer.json    the reference's estimate of development dataset 1

usage: python collect_answers.py [FITS_JSONL ...]   (default fits_main.jsonl)
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
files = sys.argv[1:] or [str(HERE / f) for f in ("fits_main.jsonl", "fits_main2.jsonl") if (HERE / f).exists()]
oracle, replay, fixed = {}, {}, None
for f in files:
    for line in Path(f).read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        name = r["data"].rstrip("/").split("/")[-1]
        if r["tag"] == "ref" and name.startswith("hidden_"):
            oracle[r["sha"]] = dict(r["est"], order=int(name.split("_")[1]))
        elif r["tag"] == "ref" and name == "dev_1":
            fixed = r["est"]
        elif r["tag"] in ("beta0", "nocm", "smoother_w2", "smoother_w8") and name.startswith("hidden_"):
            replay.setdefault(r["tag"], {})[r["sha"]] = r["est"]
assert len(oracle) == 6, f"reference fits on the hidden files: {len(oracle)} of 6"
assert fixed is not None, "no reference fit of dev_1"
for k in ("beta0", "nocm", "smoother_w2", "smoother_w8"):
    assert len(replay.get(k, {})) == 6, f"{k}: {len(replay.get(k, {}))} of 6"
(HERE / "oracle_answers.json").write_text(json.dumps(oracle, indent=1), encoding="utf-8")
(HERE / "replay_answers.json").write_text(json.dumps(replay, indent=1), encoding="utf-8")
(HERE / "fixed_answer.json").write_text(json.dumps(fixed, indent=1), encoding="utf-8")
print("oracle", len(oracle), "replay", {k: len(v) for k, v in replay.items()}, "fixed_answer ok")
