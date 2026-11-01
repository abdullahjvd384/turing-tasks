import json, sys, glob, numpy as np
T = {}
for f in glob.glob("data/truth_*.json"):
    T.update(json.load(open(f)))
for fn in sorted(glob.glob("out/*.json")):
    tag, name = fn[4:-5].rsplit("_", 1)
    if name not in T: continue
    o = json.load(open(fn)); t = T[name]
    A = np.array(o["response_matrix"]); At = np.array(t["response_matrix"])
    rho = max(abs(np.linalg.eigvals(A)))
    dA = np.abs(A - At).max(); dr = rho - t["spectral_radius"]; df = np.abs(np.array(o["evoked_fraction"]) - t["evoked_fraction"]).max()
    print(f"{name:4s} {tag:10s} maxdA={dA:.3f} drho={dr:+.3f} maxdf={df:.3f} secs={o['info'].get('seconds',0):.0f} it={o['info'].get('iters')}")
    if "-v" in sys.argv: print("   A", np.round(A,3).tolist(), "\n   eff", o['info'].get('eff'))
