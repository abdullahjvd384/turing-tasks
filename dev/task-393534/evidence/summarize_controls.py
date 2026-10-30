"""Per-method error ranges of the science controls on the six shipped hidden files (main.jsonl).
usage: python summarize_controls.py"""
import json
from collections import defaultdict
rows = defaultdict(list)
for l in open("main.jsonl"):
    r = json.loads(l)
    if r["rc"] == 0 and r["data"].startswith("shipped/hidden_") and r["label"] not in ("ref", "independent"):
        rows[r["label"]].append((r["data"][-1], r["maxA"], r["drho"], r["maxf"], max(r["df"], key=abs)))
for m, v in rows.items():
    v.sort()
    print(f"{m:13s} n={len(v)} maxA {min(x[1] for x in v):.3f}..{max(x[1] for x in v):.3f}  drho {min(x[2] for x in v):+.3f}..{max(x[2] for x in v):+.3f}  maxf {min(x[3] for x in v):.3f}..{max(x[3] for x in v):.3f}  worst-signed df " + " ".join(f"{x[4]:+.3f}" for x in v))
