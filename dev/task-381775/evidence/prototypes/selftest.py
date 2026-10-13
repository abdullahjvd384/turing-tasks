"""Checks of the prototype engines on development seeds (990000+), never the kill-test seeds.

1. analytic gradients of both engines against central finite differences;
2. the node interpolation of the normaliser in engine 2 against the exact normaliser;
3. the generator's published share and the analytic truth against a large latent sample.
"""
import sys

import numpy as np
from scipy.special import ndtr

import sp_core as sp


def fd(f, x, h=1e-6):
    g = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = h
        g[i] = (f(x + e) - f(x - e)) / (2 * h)
    return g


def main():
    y, s, truth, share = sp.generate(sp.TYPES[4]["G"], sp.TYPES[4]["p"], 990001, K=1500)
    print("generated K=%d truth=%.4f share published=%.3f" % (len(y), truth, share))

    eng = sp.E1(y, s)
    rng = np.random.default_rng(1)
    for C, R in ((1, 0), (1, 3), (2, 2), (3, 4)):
        x = sp.e1_start(C, R, m=np.linspace(-1.5, 2.5, R), lam=rng.normal(0, 0.4, R),
                        lw=np.log(rng.uniform(0.1, 1.0, R))) + rng.normal(0, 0.05, 3 * C - 1 + 3 * R)
        v, g = eng.nll(x, C, R)
        gn = fd(lambda z: eng.nll(z, C, R)[0], x)
        print("E1 C=%d R=%d  max |grad - fd| = %.2e  (|grad| max %.1f)"
              % (C, R, np.abs(g - gn).max(), np.abs(g).max()))

    e2 = sp.E2(y, s, sp.fine_cuts(0.5)); e2.setup(lam2=3.0, lam1=0.5, lamG=0.2)
    x = np.concatenate([rng.normal(0, 0.3, e2.J), rng.normal(0, 0.3, len(e2.freep))])
    v, g = e2.obj(x)
    gn = fd(lambda z: e2.obj(z)[0], x)
    print("E2 max |grad - fd| = %.2e  (|grad| max %.1f)" % (np.abs(g - gn).max(), np.abs(g).max()))

    # exact normaliser against the interpolated one
    a = x[:e2.J]; w = np.exp(a - a.max()); w /= w.sum()
    _, p = e2._pvec(x[e2.J:])
    ext = np.concatenate([[-np.inf], e2.cuts, [np.inf]])
    u = e2.theta[None, :] / s[:, None]
    Zex = np.einsum("kjm,m,j->k", np.diff(ndtr(ext[None, None, :] - u[:, :, None]), axis=2), p, w)
    Zin = e2.W @ ((e2.B @ p) @ w)
    print("E2 normaliser: max relative interpolation error = %.2e" % np.abs(Zin / Zex - 1).max())

    for tid, spec in sp.TYPES.items():
        r = np.random.default_rng(990100 + tid)
        th = sp.g_draw(spec["G"], 2_000_000, r)
        print("T%d  analytic mean %.4f  sample mean %.4f  sd %.4f  share<0 %.3f  p range %.2f-%.2f"
              % (tid, sp.g_mean(spec["G"]), th.mean(), th.std(), (th < 0).mean(),
                 sp.p_eval(spec["p"], np.linspace(-12, 12, 4801)).min(),
                 sp.p_eval(spec["p"], np.linspace(-12, 12, 4801)).max()))


if __name__ == "__main__":
    sys.exit(main())
