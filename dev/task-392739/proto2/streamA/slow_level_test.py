"""Variant: same outbreak parameters as b11 but a slower hidden level (Markov switching, mean dwell DWELL days).
Two stochastic-EM chains from opposite starts. Usage: python slow_level_test.py <dwell> <rho0> <seed>"""
import sys, json, time, numpy as np
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import sim
import ref_sem as R
dwell, rho0, seed = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3])
orig = sim.level_path
def slow(rng, T, form):
    t, seg = 0.0, []
    while t < T:
        d = rng.exponential(dwell); seg.append((t, min(t + d, T), rng.lognormal(-0.18, 0.6))); t += d
    return seg
sim.level_path = slow
tr = json.loads((Path(__file__).resolve().parents[1] / "bench/truth.json").read_text())["b11"]
td, cd, n = sim.simulate(11, np.array(tr["A"]), np.array(tr["mu"]), tr["pi0"], tr["pi1"], tr["T"], 3.0, 6.0, "switch")
t0 = time.time()
Ah, rho, hist = R.run(td.astype(float), cd.astype(np.int64), tr["T"], tr["pi0"], tr["pi1"], iters=300, avg=150, seed=seed,
                      log=sys.stdout, rho0=rho0)
print(json.dumps(dict(dwell=dwell, rho0=rho0, rho_true=tr["rho"], rho_hat=float(rho), err=float(rho - tr["rho"]),
                      last100_min=float(min(hist[-100:])), last100_max=float(max(hist[-100:])), sec=round(time.time() - t0))), flush=True)
