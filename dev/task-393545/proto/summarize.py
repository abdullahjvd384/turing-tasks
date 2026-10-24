import glob, json, collections
rows = []
for f in sorted(glob.glob("out/*.jsonl")):
    for l in open(f):
        d = json.loads(l)
        if "method" in d:
            rows.append(d)
by = collections.defaultdict(dict)
for d in rows:
    by[(d["method"], d["seed"])][d["name"]] = d
for (m, seed), v in sorted(by.items(), key=lambda x: (x[0][1], x[0][0])):
    cells = " ".join(f"{n[-1]}:{v[n]['err_g']:+.3f}/{v[n]['err_d']:+.4f}" for n in sorted(v))
    mg = max(abs(x["err_g"]) for x in v.values()); md = max(abs(x["err_d"]) for x in v.values())
    print(f"{m:15s} s{seed:<4d} max|g| {mg:.3f} max|d| {md:.4f} | {cells} | {max(x['sec'] for x in v.values()):.0f}s")
