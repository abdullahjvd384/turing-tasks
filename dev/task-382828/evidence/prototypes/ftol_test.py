"""Runtime of the reference against the optimiser tolerance: fit one hidden survey with several
ftol values and compare estimates, likelihood, iterations and time.

usage: python ftol_test.py <hidden survey> <ftol,ftol,...>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-382828" / "solution"))
import estimate as E  # noqa: E402

T = ROOT / "tasks" / "task-382828" / "tests" / "data"
s = sys.argv[1]
gal = pd.read_csv(T / s / "hidden_galaxies.csv"); meta = json.loads((T / s / "hidden_survey.json").read_text())
truth = json.loads((T / "ground_truth.json").read_text())[s]
for ftol in (float(x) for x in sys.argv[2].split(",")):
    t0 = time.time()
    a0, b0 = E.quick_start(gal, meta)
    one = E.TFModel(gal, meta, frac_knots=None, ftol=ftol)
    r1 = one.fit(one.start(a0, b0))
    t1 = time.time() - t0
    model = E.TFModel(gal, meta, nodes=(one.off, one.nmu, one.nlom, one.nvar), ftol=ftol)
    fits = []
    for p0 in E.mixture_starts(model, a0, b0, r1.x):
        t = time.time(); r = model.fit(p0); fits.append((r.fun, r.nit, round(time.time() - t, 1), r))
    best = min(fits, key=lambda f: f[0])[3]
    q = np.array(E.scatter_quantiles(model, best.x)) - np.array(truth["scatter_quantiles"])
    print(f"{s} ftol {ftol:g}: total {time.time() - t0:.0f}s (stage1 {t1:.0f}s nit {r1.nit}; starts "
          + ", ".join(f"nll {f[0]:.3f} nit {f[1]} {f[2]}s" for f in fits)
          + f") | zp {best.x[0] - truth['zero_point']:+.4f} slope {best.x[1] - truth['slope']:+.4f} max_q {np.abs(q).max():.4f}", flush=True)
