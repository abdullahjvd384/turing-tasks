import json, glob, os, numpy as np
rows = {}
for f in sorted(glob.glob("out/b*_*.json")):
    name = os.path.basename(f)[:-5]; b, m = name.split("_", 1)
    tr = json.load(open(f"data/{b}/truth.json")); e = json.load(open(f))
    A = np.array(e["branching_matrix"]); rho = max(abs(np.linalg.eigvals(A)))
    eA = np.abs(A - np.array(tr["branching_matrix"])).max(); er = rho - tr["spectral_radius"]
    ef = np.abs(np.array(e["endogenous_fraction"]) - tr["endogenous_fraction"]).max()
    rr = e.get("released_fraction", [0, 0, 0])
    eR = np.abs(np.array(rr) - tr["released_fraction"]).max()
    rows.setdefault(m, {})[b] = f"{eA:.3f}/{er:+.3f}/{ef:.3f}/{eR:.3f}"
bs = ["b1", "b2", "b3", "b4"]
print("method".ljust(12), *[b.ljust(24) for b in bs])
for m, d in rows.items():
    print(m.ljust(12), *[d.get(b, "-").ljust(24) for b in bs])
