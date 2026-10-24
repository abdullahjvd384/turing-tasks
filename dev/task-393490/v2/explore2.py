import math, sys
import numpy as np
sys.path.insert(0, "../../../tasks/task-393490/tests")
from generate_data import landscape, log_d, KT
import graph as Gr


def window(xl, xr):
    return lambda x: np.where((x > xl) & (x < xr), np.sin(np.pi * (np.clip(x, xl, xr) - xl) / (xr - xl)) ** 2, 0.0)


def path(G0, w, bumps):
    def G(x):
        x = np.asarray(x, float)
        d = sum(a * np.exp(-(x - c) ** 2 / (2 * s * s)) for a, c, s in bumps)
        return G0(x) + w(x) * d
    return G


def spec(p):
    G0 = landscape(p["cx"], p["cu"], p["f_ref"])
    w = window(p["xl"], p["xr"])
    G1 = path(G0, w, p["b1"]); G2 = path(G0, w, p["b2"])
    return G0, G1, G2, log_d(*p["D"])


P = dict(cx=[-4, -2, 0, 2, 4.5, 7, 9.5, 12, 14.5, 17, 19.5, 22, 24.5],
         cu=[8, 2.2, 0, 1.5, 2.4, 2.6, 2.4, 1.8, 0.9, 0.3, 0.5, 2.2, 5.6], f_ref=14.0,
         xl=1.0, xr=16.0, b1=[(1.6, 4.0, 1.2), (-1.4, 10.5, 1.8)], b2=[(-1.4, 4.0, 1.2), (1.2, 10.5, 1.8)],
         D=(9.0, []), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=0.05, target=12.6, a=0.0, b=18.0)

if __name__ == "__main__":
    G0, G1, G2, logD = spec(P)
    x = np.linspace(-4, 24, 2801)
    for nm, G in (("G0", G0), ("G1", G1), ("G2", G2)):
        U = G(x) - P["f_ref"] * x / KT
        print(nm, "max|G''|", round(np.abs(np.gradient(np.gradient(G(x), x), x)).max(), 2),
              "Uref at 0,4,7,10.5,14,18:", [round(float(U[np.argmin(abs(x - v))]), 2) for v in (0, 4, 7, 10.5, 14, 18)])
    fs = sorted(set(P["forces"] + [P["target"], 12.2, 15.0, 15.4]))
    rows = []
    for f in fs:
        t2 = Gr.times(G0, G1, G2, logD, f, P["a"], P["b"], P["xl"], P["xr"])
        t1a = Gr.times(G0, G1, G1, logD, f, P["a"], P["b"], P["xl"], P["xr"])
        t1b = Gr.times(G0, G2, G2, logD, f, P["a"], P["b"], P["xl"], P["xr"])
        rows.append((f, t2, t1a, t1b))
        print(f"f={f:5.2f} two-path T_ab={t2[0]:9.1f} T_ba={t2[1]:9.1f} | path1 only {t1a[0]:9.1f} {t1a[1]:9.1f} | path2 only {t1b[0]:9.1f} {t1b[1]:9.1f}"
              f"  (dt units: {t2[0]/P['dt']:.0f}, {t2[1]/P['dt']:.0f})", flush=True)
    F = np.array([r[0] for r in rows]); L = np.log([r[1][0] for r in rows]); Lb = np.log([r[1][1] for r in rows])
    print("d2 ln T_ab / df2 (should be <0 for parallel paths):", np.round(np.diff(L, 2) / np.diff(F)[:-1] ** 2, 3))
    print("d2 ln T_ba / df2:", np.round(np.diff(Lb, 2) / np.diff(F)[:-1] ** 2, 3))
