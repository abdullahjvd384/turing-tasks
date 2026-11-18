"""v3 reference EM with the exogenous rate fixed at its true value (dev). usage: python em_mutrue.py NAME SWEEPS"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stationarity as ST
G, E, bench = ST.G, ST.E, ST.bench
name, sweeps = sys.argv[1], int(sys.argv[2])
truth = json.loads((HERE / "data" / name / "truth.json").read_text())
spec = [bench.v3(sp, truth["recognition"]["eps"], truth["recognition"]["delta"]) for sp in G.SHIP.values()
        if sp["seed"] == truth["seed"]][0]
paths = []; orig = G.level_path
G.level_path = lambda rng, lev, te: paths.append(orig(rng, lev, te)) or paths[-1]
sim = G.simulate(spec, np.random.default_rng(spec["seed"] + 1000 * truth["seed_offset"]))
G.level_path = orig
(cbr, cv), *dp = paths
tr = np.round(sim["t"], 3); o = np.lexsort((sim["inst"], tr)); tt = sim["t"][o]; c = sim["inst"][o]
mu = np.empty(tt.size)
for i in range(3):
    sel = c == i; br, v = dp[i]; xx = tt[sel]
    mu[sel] = (cv[np.searchsorted(cbr, xx, side="right") - 1] * v[np.searchsorted(br, xx, side="right") - 1]
               * spec["m"][i] * G.day_shape((xx % G.DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
est = E.fit(str(HERE / "data" / name), sweeps=sweeps, verbose=True, mu_true=mu)
A = np.asarray(est["A"]); At = np.asarray(truth["branching_matrix"])
print("RESULT", name, "A", round(float(np.abs(A - At).max()), 4), "rho", round(est["rho"] - truth["spectral_radius"], 4),
      "f", np.round(np.asarray(est["f"]) - truth["endogenous_fraction"], 4).tolist(),
      "q", np.round(np.asarray(est["q"]) - truth["abandoned_share"], 4).tolist(), "eps", round(est["eps"], 3), round(est["delta"], 3))
