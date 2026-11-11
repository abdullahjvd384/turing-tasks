import json, glob, os, collections
W = collections.defaultdict(lambda: [0, 0, 0, 0, ""])
for f in sorted(glob.glob("dev/task-393448/fits/main/*.json")):
    if f.endswith(".output.json") or "jobs" in f: continue
    r = json.load(open(f)); m = os.path.basename(f).split("_")[0]
    if r.get("rc") != 0: print("FAILED", f); continue
    v = [abs(r["dA"]), abs(r["drho"]), abs(r["df"]), abs(r["dshare"])]
    w = W[m]
    for i in range(4):
        if v[i] > w[i]: w[i] = v[i]
    w[4] += "."
for m, w in W.items():
    print(f"{m:14s} n={len(w[4]):2d} worst dA {w[0]:.3f} drho {w[1]:.3f} df {w[2]:.3f} dshare {w[3]:.4f}")
