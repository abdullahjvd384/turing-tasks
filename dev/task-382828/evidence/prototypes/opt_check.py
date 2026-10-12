"""Is the largest reference error an optimisation problem? Refit one calibration dataset with
more starts and a tighter tolerance and compare likelihood and errors."""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "dev/task-382828/provenance")); sys.path.insert(0, str(ROOT / "dev/task-382828/evidence"))
import generate_data as GD, variants as V
E = V.E
spec, rep = sys.argv[1], int(sys.argv[2])
S = GD.HIDDEN[spec]
g = GD.simulate(S, seed=S["seed"] + 7919 * (rep + 1))
gal = pd.DataFrame({k: g[k] for k in ("cz", "mag", "mag_err", "logw", "logw_err")}); meta = GD.survey_meta(S)
tq = np.array(GD.scatter_quantiles(S))
a0, b0 = E.quick_start(gal, meta)
for ftol in (1e-8, 1e-10):
    one = E.TFModel(gal, meta, frac_knots=None, ftol=ftol); r1 = one.fit(one.start(a0, b0))
    m = E.TFModel(gal, meta, nodes=(one.off, one.nmu, one.nlom, one.nvar), ftol=ftol)
    k = 2 + m.ns + m.nk
    starts = list(E.mixture_starts(m, a0, b0, r1.x))
    for phi, D in ((np.linspace(2.0, -2.0, m.nf), 0.8), (np.full(m.nf, 1.5), 1.0), (np.full(m.nf, -1.5), 1.0), (np.zeros(m.nf), 1.2)):
        p0 = m.start(a0, b0, core=r1.x); p0[k] = D; p0[k + 1:k + 1 + m.nf] = phi; starts.append(p0)
    for i, p0 in enumerate(starts):
        t = time.time(); r = m.fit(p0)
        q = np.array(E.scatter_quantiles(m, r.x)) - tq
        print(f"ftol {ftol:g} start {i}: nll {r.fun:.3f} nit {r.nit} {time.time()-t:.0f}s | zp {r.x[0]-S['a']:+.4f} slope {r.x[1]-S['b']:+.3f} Delta {r.x[k]:.3f} | q " + " ".join(f"{x:+.3f}" for x in q.ravel()) + f" | max {np.abs(q).max():.3f}", flush=True)
