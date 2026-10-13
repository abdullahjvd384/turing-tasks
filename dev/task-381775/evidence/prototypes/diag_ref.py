"""Why the first reference prototype missed on some kill-test datasets.

For one dataset: the likelihood, BIC, AIC and estimate of a grid of structures (C components of G,
R ramps of p), each reached by the best of several parents, and of the fit started at the truth.
Usage: python diag_ref.py TYPE REP
"""
import sys

import numpy as np

import sp_core as sp

tid, rep = int(sys.argv[1]), int(sys.argv[2])
y, s, truth, share = sp.gen_type(tid, rep)
eng = sp.E1(y, s); K = len(y)
npar = lambda C, R: 3 * C - 1 + 3 * R
fits = {}
x, ll = eng.fit(1, 0, sp.e1_start(1, 0, mu0=sp.re_dl(y, s)))
fits[(1, 0)] = (x, ll)
for C in range(1, 5):
    for R in range(0, 5):
        if (C, R) == (1, 0):
            continue
        best = None
        if (C - 1, R) in fits:
            for x0 in sp._split_starts(eng, fits[(C - 1, R)][0], C - 1, R):
                x1, l1 = eng.fit(C, R, x0)
                if best is None or l1 > best[1]:
                    best = (x1, l1)
        if (C, R - 1) in fits:
            scr = sorted(((eng.fit(C, R, x0, maxiter=25)[::-1]) for x0 in
                          sp._ramp_starts(eng, fits[(C, R - 1)][0], C, R - 1)), key=lambda z: -z[0])
            for _, x0 in scr[:4]:
                x1, l1 = eng.fit(C, R, x0)
                if best is None or l1 > best[1]:
                    best = (x1, l1)
        fits[(C, R)] = best
print("T%d rep %d truth %.3f" % (tid, rep, truth))
print("C R      ll       BIC       AIC     err    ramps (m, w) and levels")
for (C, R), (x, ll) in sorted(fits.items()):
    al, mu, lt, lam, m, lw = eng.split(x, C, R)
    print("%d %d %9.2f %9.2f %9.2f %+.4f   m=%s w=%s L=%s" % (
        C, R, ll, -2 * ll + npar(C, R) * np.log(K), -2 * ll + 2 * npar(C, R),
        eng.mean(x, C, R) - truth, np.round(m, 2), np.round(np.exp(lw), 2),
        np.round(np.exp(lam), 2)), flush=True)
