"""answers.json for replay: {method: {fingerprint: {lost_share, join_2, join_6}}} from logs/<method>.jsonl
(science controls computed once by timed_compute.py / controls.py outside the verifier)."""
import json, glob, os
HERE = os.path.dirname(os.path.abspath(__file__))
ans = {}
for f in sorted(glob.glob(os.path.join(HERE, "logs", "*.jsonl"))):
    m = os.path.basename(f)[:-6]
    if m.startswith("screen_"):
        continue
    for l in open(f):
        r = json.loads(l)
        if r["dir"].startswith("hidden_"):
            ans.setdefault(m, {})[r["fp"]] = {k: r[k] for k in ("lost_share", "join_2", "join_6")}
json.dump(ans, open(os.path.join(HERE, "answers.json"), "w"), indent=1, sort_keys=True)
print({m: len(v) for m, v in ans.items()})
