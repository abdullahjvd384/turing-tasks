"""Candidate scenario family: 3 development + 5 hidden specs."""
import math
import numpy as np
from generate_draft import landscape, log_d, mfpt, KT

L35 = math.log(0.35)

SPECS = {
    # two barriers, outer one 9.5 nm further out with a low-D region: limits unfolding only below the range
    "dev_1": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24], cu=[8, 2.2, 0, 1.6, 3.3, 2.1, 1.4, 1.7, 1.1, 0.3, 0.4, 2.0, 5.5],
                  f_ref=14.0, D=(9.0, [(L35, 11.5, 3.0)]), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=[0.05] * 5,
                  nobs=[60000] * 5, sigma=1.0, target=12.4, a=0.0, b=18.0),
    # single broad barrier, diffusivity falling towards the unfolded side; target above the range
    "dev_2": dict(cx=[-4, -2, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5], cu=[8, 2.4, 0, 2.0, 3.6, 3.2, 1.9, 0.5, 0.2, 0.9, 2.6, 6.0],
                  f_ref=12.0, D=(12.0, [(math.log(0.4), 14.0, 4.0)]), forces=[11.4, 11.7, 12.0, 12.3], dt=[0.04] * 4,
                  nobs=[70000] * 4, sigma=0.8, target=13.2, a=0.0, b=14.0),
    # two barriers with a shallow intermediate, noisier and coarser; target below
    "dev_3": dict(cx=[-4, -2, 0, 2, 4.5, 7, 9.5, 12, 14.5, 17, 19.5, 22], cu=[8, 2.0, 0, 1.7, 3.0, 1.6, 1.9, 1.2, 0.2, 0.6, 2.2, 5.6],
                  f_ref=15.0, D=(8.0, [(math.log(0.45), 9.5, 2.5)]), forces=[14.4, 14.7, 15.0, 15.3, 15.6], dt=[0.06] * 5,
                  nobs=[50000] * 5, sigma=1.2, target=13.6, a=0.0, b=15.0),
    "hidden_1": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24], cu=[8, 2.4, 0, 1.7, 3.1, 2.0, 1.2, 1.5, 0.9, 0.2, 0.3, 1.9, 5.5],
                     f_ref=13.0, D=(10.0, [(math.log(0.3), 12.0, 3.0)]), forces=[12.4, 12.7, 13.0, 13.3, 13.6], dt=[0.05] * 5,
                     nobs=[60000] * 5, sigma=0.9, target=11.5, a=0.0, b=18.0),
    # outer barrier limits unfolding in the range, inner one (low D) at the higher target force
    "hidden_2": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24], cu=[8, 2.2, 0, 1.8, 2.8, 2.2, 2.2, 2.9, 1.6, 0.4, 0.3, 1.9, 5.5],
                     f_ref=14.0, D=(10.0, [(math.log(0.35), 4.0, 2.5)]), forces=[13.4, 13.7, 14.0, 14.3, 14.6], dt=[0.05] * 5,
                     nobs=[60000] * 5, sigma=1.0, target=15.6, a=0.0, b=18.0),
    "hidden_3": dict(cx=[-4, -2, 0, 2.5, 5, 7.5, 10, 12.5, 15, 17.5, 20, 22.5], cu=[8, 2.0, 0, 2.0, 2.9, 2.1, 2.4, 1.0, 0.3, 0.6, 2.4, 6.0],
                     f_ref=13.5, D=(9.0, [(math.log(2.0), 6.0, 3.5), (math.log(0.5), 11.0, 3.0)]),
                     forces=[12.9, 13.1, 13.3, 13.5, 13.7, 13.9], dt=[0.08] * 6, nobs=[40000] * 6, sigma=1.3, target=12.2, a=0.0, b=16.0),
    # shorter construct at lower force, four forces with two sampling intervals
    "hidden_4": dict(cx=[-4, -2, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18], cu=[8, 2.2, 0, 1.9, 2.9, 1.7, 1.9, 0.8, 0.2, 0.8, 2.6, 6.0],
                     f_ref=10.0, D=(7.0, [(math.log(0.4), 7.5, 2.5)]), forces=[9.4, 9.8, 10.2, 10.6], dt=[0.05, 0.08, 0.05, 0.08],
                     nobs=[70000, 45000, 70000, 45000], sigma=0.7, target=8.4, a=0.0, b=12.0),
    "hidden_5": dict(cx=[-4, -2, 0, 2, 4, 6.5, 9, 11.5, 14, 16.5, 19, 21.5, 24], cu=[8, 2.4, 0, 1.6, 3.2, 1.9, 1.0, 1.6, 1.4, 0.6, 0.3, 2.0, 5.5],
                     f_ref=14.5, D=(11.0, [(math.log(0.4), 12.5, 3.5)]), forces=[13.9, 14.2, 14.5, 14.8, 15.1], dt=[0.05] * 5,
                     nobs=[60000] * 5, sigma=1.1, target=12.8, a=0.0, b=18.0),
}


def build(name):
    s = SPECS[name]
    return dict(s, G0=landscape(s["cx"], s["cu"], s["f_ref"]), logD=log_d(*s["D"]))


def describe(name):
    import naive
    s = build(name)
    G0, logD = s["G0"], s["logD"]
    x = np.linspace(-4, 26, 3001)
    G2 = np.gradient(np.gradient(G0(x), x), x)
    D1 = np.gradient(logD(x), x)
    out = [f"{name}: max|G0''|={np.abs(G2).max():.2f} max|dlnD/dx|={np.abs(D1).max():.2f} "
           f"D in [{math.exp(logD(x).min()):.2f}, {math.exp(logD(x).max()):.2f}]"]
    T = []
    for f, dt, n in zip(s["forces"], s["dt"], s["nobs"]):
        tab, tba = mfpt(G0, logD, f, s["a"], s["b"])
        T.append((tab, tba))
        out.append(f"  f={f}: T_ab={tab / dt:8.0f} dt  T_ba={tba / dt:8.0f} dt  transitions~{2 * n * dt / (tab + tba):5.1f}")
    T = np.array(T)
    Tt = mfpt(G0, logD, s["target"], s["a"], s["b"])
    out.append(f"  target f*={s['target']}: T_ab={Tt[0]:.1f} ms T_ba={Tt[1]:.1f} ms")
    for nm, fn in [("bell", naive.bell_extrap), ("dhs23", lambda F, k, t: naive.dhs_extrap(F, k, t, 2 / 3)),
                   ("dhs12", lambda F, k, t: naive.dhs_extrap(F, k, t, 1 / 2)),
                   ("quad", lambda F, k, t: math.exp(np.polyval(np.polyfit(F, np.log(k), 2), t)))]:
        e = [1 / fn(s["forces"], 1 / T[:, j], s["target"]) for j in range(2)]
        out.append(f"  {nm:6s} on exact per-force T: err ln {math.log(e[0] / Tt[0]):+.2f} {math.log(e[1] / Tt[1]):+.2f}")
    # how much each barrier region contributes at the target and at the measured forces
    return "\n".join(out)


if __name__ == "__main__":
    import sys
    for n in (sys.argv[1:] or SPECS):
        print(describe(n), flush=True)
