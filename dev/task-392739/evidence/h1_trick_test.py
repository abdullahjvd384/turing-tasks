"""Smart generic shortcut: choose eps1 so that a free rational (AAA) fit in the contrast passes through the
homogeneous point A(h=1) = 1 (both directions jointly), then evaluate the fit at the DC contrast."""
import sys, json
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "tasks/task-392739/tests"), str(ROOT / "dev/task-392739/proto")]
import generate_data as G
from estimators_proto import aaa
for name in G.HIDDEN:
    for i in range(3):
        spec = dict(G.SPECS[name], seed=G.SPECS[name]["seed"] + 1000 * i); G.SPECS["_v"] = spec
        ph, csv, q, tr = G.make("_v"); data = np.loadtxt(csv.splitlines()[1:], delimiter=","); om = 2 * np.pi * data[:, 0]
        Y = {"sigma_xx": data[:, 1] + 1j * data[:, 2], "sigma_yy": data[:, 3] + 1j * data[:, 4]}
        g2 = ph["sigma2"] + 1j * om * ph["eps2"]; s1 = ph["sigma1"]; k2 = q["sigma2_dc"] / s1
        best = None
        for e in np.geomspace(3, 8, 101):
            g1 = s1 + 1j * om * e * G.EPS0; fits = {k: aaa(g2 / g1, y / g1, tol=3 * G.NOISE) for k, y in Y.items()}
            miss = sum(abs(f(1.0)[0] - 1) for f in fits.values())
            if best is None or miss < best[0]: best = (miss, e, {k: f(k2)[0].real * s1 / tr[k] - 1 for k, f in fits.items()})
        print(f"{name} seed={spec['seed']} true eps1={spec['eps1_r']} chosen={best[1]:.2f} miss={best[0]:.3f} err xx={best[2]['sigma_xx']:+.3f} yy={best[2]['sigma_yy']:+.3f}", flush=True)
