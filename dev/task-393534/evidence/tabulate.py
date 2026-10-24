import json, glob, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
T = json.load(open(os.path.join(HERE, "..", "..", "..", "tasks", "task-393534", "tests", "data", "ground_truth.json")))
tl, tj = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) > 2 else (0.03, 0.08)
rows = {}
for f in sorted(glob.glob(os.path.join(HERE, "logs", "*.jsonl"))):
    m = os.path.basename(f)[:-6]
    if m.startswith("screen_"):
        continue
    for l in open(f):
        r = json.loads(l)
        t = T.get(r["dir"])
        if t:
            rows.setdefault(m, {})[r["dir"]] = (r["lost_share"] - t["lost_share"], r["join_2"] - t["join_2"], r["join_6"] - t["join_6"], r.get("seconds"))
for m, d in rows.items():
    fails = 0
    print(m)
    for ds in sorted(d):
        a, b, c, s = d[ds]
        ok = abs(a) <= tl and abs(b) <= tj and abs(c) <= tj
        fails += not ok
        print(f"   {ds}  L {a:+.3f}  b2 {b:+.3f}  b6 {c:+.3f}  {'pass' if ok else 'FAIL'}  {s}s")
    print(f"   -> {len(d)} datasets, {fails} failing at tol {tl}/{tj}")
