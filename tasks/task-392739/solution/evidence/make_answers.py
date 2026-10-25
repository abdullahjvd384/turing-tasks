"""answers.json for replay: {method: {fingerprint: answer}} from fits_*.jsonl (every run computed once outside the
verifier by run_method.py, stamped with the SHA-256 of the dataset taken before the run). The reference's stored
answers ("oracle") are used only by the answer, exploit and isolation controls; the reference itself is graded live.
fixed_answer.json is the reference's answer on development dataset 1 (one plausible answer used everywhere)."""
import glob
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ans, fixed = {}, None
lines = [l for f in sorted(glob.glob(os.path.join(HERE, "fits_*.jsonl"))) for l in open(f)]
for line in lines:
    r = json.loads(line)
    m = "oracle" if r["method"] == "reference" else r["method"]
    if r["dataset"].startswith("hidden_"):
        ans.setdefault(m, {})[r["sha256"][:16]] = r["answer"]
    elif r["dataset"] == "dataset_1" and m == "oracle":
        fixed = r["answer"]
json.dump(ans, open(os.path.join(HERE, "answers.json"), "w", newline="\n"), sort_keys=True)
json.dump(fixed, open(os.path.join(HERE, "fixed_answer.json"), "w", newline="\n"))
print({m: len(v) for m, v in ans.items()}, "fixed_answer r =", fixed and fixed["num_sources"])
