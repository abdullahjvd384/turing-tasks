"""answers.json for replay: {method: {fingerprint: answer}} from fits.jsonl (every run computed once outside the
verifier by run_method.py, stamped with the SHA-256 of followup.csv taken before the run; the reference's hidden-set
answers come from the live verifier run, see dev/task-392739/evidence/build_answers.py). The reference's stored
answers ("oracle") are used only by the answer, exploit and isolation controls; the reference itself is graded live.
fixed_answer.json is one plausible answer used everywhere: the exact quantiles of development dataset 1 computed from
its generating parameters (dev/task-392739/evidence), or the reference's answer on that dataset when one is recorded."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ans, fixed = {}, None
for line in open(os.path.join(HERE, "fits.jsonl")):
    r = json.loads(line)
    m = "oracle" if r["method"] == "reference" else r["method"]
    if r["dataset"].startswith("hidden_"):
        ans.setdefault(m, {})[r["sha256"][:16]] = r["answer"]
    elif r["dataset"] == "dataset_1" and m == "oracle":
        fixed = r["answer"]
json.dump(ans, open(os.path.join(HERE, "answers.json"), "w", newline="\n"), sort_keys=True)
if fixed is not None:
    json.dump(fixed, open(os.path.join(HERE, "fixed_answer.json"), "w", newline="\n"))
print({m: len(v) for m, v in ans.items()}, "fixed_answer =", fixed or "kept (exact quantiles of dataset_1)")
