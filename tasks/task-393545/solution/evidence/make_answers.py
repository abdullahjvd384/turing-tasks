"""answers.json for replay: {method: {fingerprint: {change_1, change_2}}} from fits.jsonl, the records of every fit
computed once outside the verifier (reference: solution/estimate.py; comparator: comparator.py; science controls:
science_controls.py), each stamped with the SHA-256 of the dataset's log.csv taken before the fit."""
import json
import os
HERE = os.path.dirname(os.path.abspath(__file__))
ans = {}
for line in open(os.path.join(HERE, "fits.jsonl")):
    r = json.loads(line)
    if r["dataset"].startswith("hidden_"):
        m = "oracle" if r["label"] == "ref" else r["label"]
        ans.setdefault(m, {})[r["sha256"][:16]] = {k: r["estimate"][k] for k in ("change_1", "change_2")}
json.dump(ans, open(os.path.join(HERE, "answers.json"), "w"), indent=1, sort_keys=True)
print({m: len(v) for m, v in ans.items()})
