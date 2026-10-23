"""Generic control: posterior conformation path from the 2-state + blinking model, then a per-molecule
Gaussian-kernel local L->H rate (smoothed transitions / smoothed time in L), time-averaged; k_HL global."""
import numpy as np, lik2, fit, exper

def smoother(data, mols, widths=(5, 10, 20, 40, 80)):
    r, P = exper.fitK(data, 1, 2)
    Q1, Q2, emis = fit.matrices(P)
    E1t, _ = lik2.table(Q1); E2t, _ = lik2.table(Q2)
    em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
    post = lik2.posterior(*data, E1t, E2t, em3, lik2.stat(Q1), lik2.stat(Q2))
    pL = post[:, 1, :].sum(1)
    delays, colors, starts = data
    out = {}
    tH = nHL = 0.0
    per = []
    for m in range(len(starts) - 1):
        k0, k1 = starts[m], starts[m + 1]
        t = np.cumsum(delays[k0:k1]) * 0.001
        keep = colors[k0:k1] != 2
        t, s = t[keep], (pL[k0:k1][keep] > 0.5).astype(int)
        T = mols[m][2] * 0.001
        nbin = int(np.ceil(T))
        # path: state s holds from photon to next photon
        dt = np.diff(np.concatenate([t, [T]]))
        b = np.minimum(t.astype(int), nbin - 1)
        occL = np.bincount(b, weights=dt * s, minlength=nbin)
        occH = np.bincount(b, weights=dt * (1 - s), minlength=nbin)
        trLH = np.bincount(b[1:], weights=((s[:-1] == 1) & (s[1:] == 0)).astype(float), minlength=nbin)
        trHL = np.bincount(b[1:], weights=((s[:-1] == 0) & (s[1:] == 1)).astype(float), minlength=nbin)
        tH += occH.sum(); nHL += trHL.sum()
        per.append((occL, trLH))
    for W in widths:
        x = np.arange(-4 * W, 4 * W + 1); ker = np.exp(-0.5 * (x / W) ** 2)
        num = den = 0.0
        for occL, trLH in per:
            so = np.convolve(occL, ker, "same"); st = np.convolve(trLH, ker, "same")
            rate = st / np.maximum(so, 1e-9)
            num += rate.sum(); den += len(rate)
        out[W] = dict(kHL=nHL / tH, kLH=num / den)
    return out
