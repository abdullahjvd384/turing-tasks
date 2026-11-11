import json, os, numpy as np
for d in sorted(os.listdir("edge")):
    t = json.load(open(f"edge/{d}/truth.json"))
    for m in ("ref", "nonews"):
        fn = f"cal/{m}_{d}.json"
        if not os.path.exists(fn): continue
        e = json.load(open(fn))
        r = [np.abs(np.subtract(e["response_matrix"], t["response_matrix"])).max() / .03, abs(e["reflexivity"] - t["reflexivity"]) / .025,
             np.abs(np.subtract(e["endogenous_fraction"], t["endogenous_fraction"])).max() / .025, np.abs(np.subtract(e["shock_fraction"], t["shock_fraction"])).max() / .02]
        print(f"{m:7s} {d:12s} error / tolerance: B {r[0]:.2f} R {r[1]:.2f} f {r[2]:.2f} s {r[3]:.2f}  worst {max(r):.2f}")
