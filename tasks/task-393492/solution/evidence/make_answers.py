"""answers.json for replay: {method: {fingerprint: answer}} from fits.jsonl (every fit computed once outside the verifier
by the calibration queue, on the shipped files: k = 0). The fingerprint is the SHA-256 of the hidden catalog.csv. The
reference's stored answers ("oracle") are used only by the answer, exploit and isolation controls; the reference itself is
graded live. fixed_answer.json is one plausible answer used everywhere: the reference's answer on development dataset 1.

usage: python make_answers.py <task dir>
"""
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "..")
fp = {}
for ds in sorted(os.listdir(os.path.join(TASK, "tests", "data"))):
    f = os.path.join(TASK, "tests", "data", ds, "hidden_catalog.csv")
    if os.path.isfile(f):
        fp[ds] = hashlib.sha256(open(f, "rb").read()).hexdigest()[:16]
ans, fixed = {}, None
for line in open(os.path.join(HERE, "fits.jsonl")):
    r = json.loads(line)
    if r["k"] != 0:
        continue
    m = "oracle" if r["method"] == "reference" else r["method"]
    a = {"branching_ratio": r["branching_ratio"], "background_fraction": r["background_fraction"]}
    if r["dataset"] in fp:
        ans.setdefault(m, {})[fp[r["dataset"]]] = a
    elif r["dataset"] == "dataset_1" and m == "oracle":
        fixed = a
json.dump(ans, open(os.path.join(HERE, "answers.json"), "w", newline="\n"), sort_keys=True)
if fixed is not None:
    json.dump(fixed, open(os.path.join(HERE, "fixed_answer.json"), "w", newline="\n"))
print({m: len(v) for m, v in ans.items()}, "fixed_answer =", fixed or "missing (no reference fit on dataset_1)")
