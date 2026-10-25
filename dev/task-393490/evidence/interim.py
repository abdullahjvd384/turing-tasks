import json, collections
t = json.load(open("tests/data/ground_truth.json"))
tab = collections.defaultdict(dict)
for l in open("solution/evidence/fits.jsonl"):
    r = json.loads(l)
    if r["dataset"] in t:
        tab[r["method"]][r["dataset"]] = [r["answer"][k] - t[r["dataset"]][k] for k in ("log10_mfpt_1", "log10_mfpt_2")]
for m, d in tab.items():
    cells = " ".join(f"{ds[-1]}:{e[0]:+.3f}/{e[1]:+.3f}" for ds, e in sorted(d.items()))
    worst = max(max(abs(x) for x in e) for e in d.values())
    print(f"{m:22s} worst {worst:.3f} | {cells}")
