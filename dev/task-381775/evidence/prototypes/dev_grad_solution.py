"""Gradient check of the reference's likelihood, including the bound penalty (dev seeds)."""
import numpy as np

import sp_core as sp
from dev_ref2 import solution

S = solution()
y, s, truth, share = sp.generate(sp.TYPES[4]["G"], sp.TYPES[4]["p"], 990001, K=1500)
mod = S.Model(y, s)
rng = np.random.default_rng(3)
for C, R, lam in ((2, 2, [-3.2, 1.0]), (3, 3, [0.5, -2.9, 2.0]), (1, 1, [-0.5])):
    x = np.concatenate([np.zeros(C - 1), 0.2 + 0.1 * np.arange(C), np.full(C, np.log(0.2)),
                        lam, np.linspace(-1.0, 2.0, R), np.log(rng.uniform(0.2, 1.0, R))])
    v, g = mod.nll(x, C, R)
    gn = np.zeros_like(x)
    for i in range(len(x)):
        e = np.zeros_like(x); e[i] = 1e-6
        gn[i] = (mod.nll(x + e, C, R)[0] - mod.nll(x - e, C, R)[0]) / 2e-6
    print("C=%d R=%d value %.3f  max |grad - fd| / max |grad| = %.2e" % (C, R, v, np.abs(g - gn).max() / np.abs(g).max()))
