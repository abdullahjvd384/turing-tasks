"""Run the reference (and the 4th-order-cumulant control) on gen2 data; print angles per source family."""
import sys, time, json
import numpy as np
from scipy.optimize import linear_sum_assignment
import gen2
import estimate


def angles(Ahat, A):
    C = np.abs(Ahat.T @ A)
    ri, ci = linear_sum_assignment(-C)
    return np.degrees(np.arccos(np.clip(C[ri, ci], 0, 1))), ci


def cumulant4(X, seed=0):
    """overcomplete 4th-order cumulant method (FOOBI-like rank-1 extraction in the flattening's span)"""
    g = np.random.default_rng(seed)
    X = X.astype(np.float64)
    T, d = X.shape
    Xc = X - X.mean(0)
    sym = estimate.Sym(d)
    XX = sym.vec(Xc[:, :, None] * Xc[:, None, :])        # T x m
    m2 = Xc.T @ Xc / T
    M4 = XX.T @ XX / T                                     # E[svec(xx') svec(xx')']
    v2 = sym.vec(m2)
    # cumulant flattening: E[..] - svec(m2)svec(m2)' - 2 * (m2 kron m2 sym part)
    K = np.zeros((d, d, d, d))
    iu = sym.iu
    Ef = np.einsum("ti,tj,tk,tl->ijkl", Xc, Xc, Xc, Xc, optimize=True) / T
    K = Ef - np.einsum("ij,kl->ijkl", m2, m2) - np.einsum("ik,jl->ijkl", m2, m2) - np.einsum("il,jk->ijkl", m2, m2)
    F = K[iu[0], iu[1]][:, iu[0], iu[1]] * sym.w[:, None] * sym.w[None, :]
    # noise floor via 10 blocks
    blocks = np.array_split(np.arange(T), 10)
    Fs = []
    for b in blocks:
        Y = Xc[b]; mm = Y.T @ Y / len(b)
        Eb = np.einsum("ti,tj,tk,tl->ijkl", Y, Y, Y, Y, optimize=True) / len(b)
        Kb = Eb - np.einsum("ij,kl->ijkl", mm, mm) - np.einsum("ik,jl->ijkl", mm, mm) - np.einsum("il,jk->ijkl", mm, mm)
        Fs.append(Kb[iu[0], iu[1]][:, iu[0], iu[1]] * sym.w[:, None] * sym.w[None, :])
    Fs = np.array(Fs)
    noise = [np.tensordot(g.choice([-1., 1.], 10), Fs - Fs.mean(0), 1) / 10 for _ in range(12)]
    r, ratios, Vt = estimate.rank_test(F, noise, estimate.RANK_RATIO)
    r = int(min(max(r, estimate.R_MIN), estimate.R_MAX))
    obj, cand = estimate.rank_one_points(Vt[:r].T, sym, g)
    A0 = estimate.distinct(obj, cand, r)
    A = estimate.refine(F, A0, sym)
    return A / np.linalg.norm(A, axis=0), ratios


import os
RLO, RHI = int(os.environ.get('RLO', 6)), int(os.environ.get('RHI', 8))
if __name__ == "__main__":
    s0, s1 = int(sys.argv[1]), int(sys.argv[2])
    T = int(sys.argv[3]) if len(sys.argv) > 3 else 400_000
    for seed in range(s0, s1):
        g = np.random.default_rng(5000 + seed)
        r = int(g.integers(RLO, RHI + 1))
        X, A, kinds, pars = gen2.make(seed, d=5, r=r, T=T)
        t0 = time.time()
        info = {}
        Ah = estimate.identify(X, info=info)
        t1 = time.time() - t0
        ang, ci = angles(Ah, A)
        ok = Ah.shape[1] == r
        a1, _ = angles(info['A1'], A)
        print(f"seed {seed} r {r} rhat {Ah.shape[1]} ref max {ang.max():.2f} (stage1 r {info['A1'].shape[1]} max {a1.max():.2f}) time {t1:.0f}s r1 {info['ratios1']} r2 {info['ratios2']}")
        print("   ", " ".join(f"{kinds[c]}:{a:.2f}" for a, c in zip(ang, ci)), flush=True)
        if os.environ.get('NOCUM'):
            continue
        Ac, rat4 = cumulant4(X)
        ang4, ci4 = angles(Ac, A)
        print(f"    cum4 rhat {Ac.shape[1]} max {ang4.max():.1f} ratios {[round(x,1) for x in rat4]}")
        print("   ", " ".join(f"{kinds[c]}:{a:.1f}" for a, c in zip(ang4, ci4)), flush=True)
