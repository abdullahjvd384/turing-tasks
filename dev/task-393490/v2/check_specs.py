import sys, math, numpy as np
import generate_data_v2 as G
sys.path.insert(0, "../proto"); import naive
x = np.linspace(-15, 45, 60001)
for name, s in G.SPECS.items():
    G0, G1, G2, logD = G.model(name)
    g2 = max(np.abs(np.gradient(np.gradient(Gf(x), x), x)).max() for Gf in (G0, G1, G2))
    marg = min(min((Gf(x) - f * x / G.KT)[(x < -4) | (x > 26)].min() - min((Gq(x) - f * x / G.KT).min() for Gq in (G0, G1, G2)) for Gf in (G0, G1, G2))
               for f in s["forces"] + [s["target"]])
    T = np.array([G.mfpts(name, f, h=0.025) for f in s["forces"]])
    Tt = G.mfpts(name, s["target"], h=0.025)
    trans = [2 * n * dt / (t[0] + t[1]) for n, dt, t in zip(s["nobs"], s["dt"], T)]
    bell = [math.log((1 / naive.bell_extrap(s["forces"], 1 / T[:, j], s["target"])) / Tt[j]) for j in range(2)]
    print(f"{name}: max|G''| {g2:.2f} confine {marg:.1f} T* {Tt[0]:.1f}/{Tt[1]:.1f} ms; transitions/force "
          f"{min(trans):.0f}-{max(trans):.0f}; Bell-on-exact err {bell[0]:+.2f} {bell[1]:+.2f}", flush=True)
