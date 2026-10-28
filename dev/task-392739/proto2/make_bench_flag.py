"""Benchmark v2 (fix for the level/latent/rho trade-off found by Streams A and B): same 8 outbreaks as bench/
(same seeds, parameters and simulator), but every DETECTED importation is flagged (imported = 1), as travel-
associated cases are in real line lists. Undetected importations stay unseen. Arrays: time, type, imported."""
import json, numpy as np
from pathlib import Path
import sim
out = Path("bench_flag"); out.mkdir(exist_ok=True)
truth = json.loads(Path("bench/truth.json").read_text())
def simulate_flag(seed, A, mu, pi0, pi1, T, gshape, gmean, form):
    rng = np.random.default_rng(seed); K = len(mu); gscale = gmean / gshape
    tim, typ = [], []
    for a, b, lev in sim.level_path(rng, T, form):
        for i in range(K):
            n = rng.poisson(mu[i] * lev * (b - a)); tim += list(rng.uniform(a, b, n)); typ += [i] * n
    n_imp = len(tim); det = list(rng.random(len(tim)) < pi0)
    frontier = list(range(len(tim))); pt = pi1 + (1 - pi1) * pi0
    while frontier:
        new = []
        for p in frontier:
            for i in range(K):
                m = rng.poisson(A[i][typ[p]])
                if m:
                    tc = tim[p] + rng.gamma(gshape, gscale, m)
                    for x in tc[tc < T]:
                        tim.append(x); typ.append(i); det.append(rng.random() < (pt if det[p] else pi0)); new.append(len(tim) - 1)
        frontier = new
    tim = np.array(tim); typ = np.array(typ); det = np.array(det); imp = np.arange(len(tim)) < n_imp
    o = np.argsort(tim); tim, typ, det, imp = tim[o], typ[o], det[o], imp[o]
    return tim[det], typ[det], imp[det].astype(int), len(tim)
for name, t in truth.items():
    seed = int(name[1:])
    tim, typ, imp, ninf = simulate_flag(seed, np.array(t["A"]), np.array(t["mu"]), t["pi0"], t["pi1"], t["T"],
                                        t["serial_shape"], t["serial_mean"], t["form"])
    assert ninf == t["n_infections"] and len(tim) == t["n_detected"], (name, ninf, len(tim))   # same outbreak as bench/
    np.savez(out / f"{name}.npz", time=tim, type=typ, imported=imp)
    print(name, "detected", len(tim), "flagged imports", int(imp.sum()), flush=True)
(out / "truth.json").write_text(json.dumps(truth, indent=1))
