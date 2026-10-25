"""answers.json for replay: {method: {fingerprint: {log10_mfpt_1, log10_mfpt_2}}} from fits.jsonl, the records of every
fit computed once outside the verifier (reference: solution/estimate.py via run_reference.py; comparator: comparator.py;
science controls: science_controls.py), each stamped with the SHA-256 of the dataset's frames file taken before the fit.
The reference's stored answers ("oracle") are used only by the answer, exploit and isolation controls; the reference
itself is graded live."""
import json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("log10_mfpt_1", "log10_mfpt_2")
ans = {}
for line in open(os.path.join(HERE, "fits.jsonl")):
    r = json.loads(line)
    if r["dataset"].startswith("hidden_"):
        m = "oracle" if r["method"] == "reference" else r["method"]
        ans.setdefault(m, {})[r["sha256"][:16]] = {k: r["answer"][k] for k in KEYS}
json.dump(ans, open(os.path.join(HERE, "answers.json"), "w"), indent=1, sort_keys=True)
print({m: len(v) for m, v in ans.items()})
