"""Representation error of the reference's bases: project the planted profiles and ln D onto the bases (least
squares on the coarse graph) and compare the MFPTs at the target with the truth."""
import sys, math, numpy as np
import calibrate as Cb
O, G = Cb.O, Cb.G
kG, kP = float(sys.argv[1]), float(sys.argv[2])
for name in G.HIDDEN + G.DEV:
    s = G.SPECS[name]; G0, G1, G2, logD = G.model(name)
    lo, hi = -5.0, max(s["b"] + 8.0, s["xr"] + 8.0)
    segs = [np.zeros(100)]; conds = [(s["forces"][0], s["dt"][0])]
    m = O.Model(segs, conds, lo, hi, s["xl"], s["xr"])
    # rebuild bases at the requested knot spacings
    m.nG = int(round((hi - lo) / kG)) + 3; m.BG, m.tG = O.bspline(m.xs, lo, hi, m.nG)
    m.nP = max(5, int(round((s["xr"] - s["xl"]) / kP)) + 3)
    Bp, m.tP = O.bspline(m.xs, s["xl"], s["xr"], m.nP)
    inside = (m.xs > s["xl"]) & (m.xs < s["xr"])
    m.B1 = Bp * ((m.lab == 1) & inside)[:, None]; m.B2 = Bp * ((m.lab == 2) & inside)[:, None]
    m.free = np.arange(1, m.nP - 1); nf = len(m.free); m.sizes = (m.nG, nf, nf, m.nD, 1)
    xc = m.xs
    c = np.linalg.lstsq(m.BG[m.lab == 0], G0(xc[m.lab == 0]), rcond=None)[0]
    base = m.BG @ c
    p = []
    for k, Gk in ((1, G1), (2, G2)):
        sel = (m.lab == k) & inside
        B = (m.B1 if k == 1 else m.B2)[sel][:, m.free]
        p.append(np.linalg.lstsq(B, Gk(xc[sel]) - base[sel], rcond=None)[0])
    d = np.linalg.lstsq(m.BD, logD(m.xe), rcond=None)[0]
    th = np.concatenate([c, p[0], p[1], d, [0.0]])
    est = m.mfpt(th, s["target"], s["a"], s["b"]); tr = G.mfpts(name, s["target"], h=0.025)
    print(f"{name} knots G {kG} P {kP}: params {len(th)}  repr. err ln {math.log(est[0]/tr[0]):+.3f} {math.log(est[1]/tr[1]):+.3f}", flush=True)
