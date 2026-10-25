"""Prototype reference v2: block sums in one pass, linearised noise replicates, projected sequential
rank test, rank-1 extraction, refinement."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from ref import Sym, rank1, dedup, refine, angles, choose_points


def block_sums(X, U, sym, B=20, batch=60):
    T, d = X.shape
    Xc = X - X.mean(0)
    XX = sym.vec(Xc[:, :, None] * Xc[:, None, :])
    m = XX.shape[1]
    K = len(U)
    edges = np.linspace(0, T, B + 1).astype(int)
    S0 = np.zeros((B, K), complex); S1 = np.zeros((B, d, K), complex); S2 = np.zeros((B, m, K), complex)
    C = np.zeros((B, m))
    for b in range(B):
        sl = slice(edges[b], edges[b + 1])
        C[b] = XX[sl].sum(0)
        for k0 in range(0, K, batch):
            E = np.exp(1j * (Xc[sl] @ U[k0:k0 + batch].T))
            S0[b, k0:k0 + batch] = E.sum(0)
            S1[b, :, k0:k0 + batch] = Xc[sl].T @ E
            S2[b, :, k0:k0 + batch] = XX[sl].T @ E
    n = np.diff(edges).astype(float)
    return n, S0, S1, S2, C


def D_from(n, S0, S1, S2, C, sym):
    """Hessian differences (K x m, complex) from summed moments"""
    N = n.sum()
    phi = S0.sum(0) / N
    g1 = 1j * S1.sum(0) / N
    g2 = -S2.sum(0) / N
    cov = C.sum(0) / N
    H = g2.T / phi[:, None] - sym.vec(np.einsum("ik,jk->kij", g1, g1)) / (phi[:, None] ** 2)
    return H + cov[None, :], np.abs(phi)


def noise_reps(n, S0, S1, S2, C, sym, R, g):
    """linearised: D(sums + delta) - D(sums) with delta = random-sign combination of block deviations"""
    B = len(n)
    base, _ = D_from(n, S0, S1, S2, C, sym)
    reps = []
    eps_scale = 1e-3
    for j in range(R):
        e = g.choice([-1.0, 1.0], B)
        # deviation of block b from its share of the total
        w = n / n.sum()
        dS0 = (S0 - w[:, None] * S0.sum(0)) ; dS1 = (S1 - w[:, None, None] * S1.sum(0))
        dS2 = (S2 - w[:, None, None] * S2.sum(0)); dC = (C - w[:, None] * C.sum(0))
        t = eps_scale
        pert = lambda S, dS: S.sum(0)[None] * 0 + 0  # unused
        # build perturbed totals: total + t * sum_b e_b dS_b ; scaled back by 1/t (linearisation)
        P0 = S0.sum(0) + t * np.tensordot(e, dS0, 1)
        P1 = S1.sum(0) + t * np.tensordot(e, dS1, 1)
        P2 = S2.sum(0) + t * np.tensordot(e, dS2, 1)
        PC = C.sum(0) + t * np.tensordot(e, dC, 1)
        Dp, _ = D_from(np.array([n.sum()]), P0[None], P1[None], P2[None], PC[None], sym)
        reps.append((Dp - base) / t)
    return base, reps


def stack(D, w):
    return np.vstack([D.real * w[:, None], D.imag * w[:, None]])


def rank_test(M, Es, c=2.0, verbose=False):
    m = M.shape[1]
    P = np.eye(m)
    r = 0
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    ratios = []
    for k in range(m):
        Pk = np.eye(m) - Vt[:k].T @ Vt[:k]
        sM = np.linalg.svd(M @ Pk, compute_uv=False)[0]
        sE = np.mean([np.linalg.svd(E @ Pk, compute_uv=False)[0] for E in Es])
        ratios.append(sM / sE)
        if sM / sE > c:
            r = k + 1
        else:
            break
    if verbose:
        print("rank ratios", np.round(ratios, 2))
    return r


def estimate(X, seed=0, K=300, verbose=False, c=2.0):
    g = np.random.default_rng(seed)
    T, d = X.shape
    sym = Sym(d)
    U = choose_points(X, K, g)
    sums = block_sums(X, U, sym)
    D, aphi = D_from(*sums, sym)
    base, reps = noise_reps(*sums, sym, R=8, g=g)
    w = aphi
    M = stack(D, w)
    Es = [stack(E, w) for E in reps]
    r = rank_test(M, Es, c=c, verbose=verbose)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt[:r].T
    cl = dedup(rank1(V, sym, g), r)
    A0 = np.array([a for _, a in cl]).T
    A = refine(M, A0, sym)
    return r, A0, A


if __name__ == "__main__":
    import sys, time
    import gen
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        g = np.random.default_rng(1000 + seed)
        r = int(g.integers(d + 1, d + 4))
        X, A, kinds = gen.make(seed, d=d, r=r, T=int(sys.argv[3]))
        t0 = time.time()
        rhat, A0, Ah = estimate(X.astype(np.float64), seed, verbose=True)
        a1, ci = angles(Ah, A)
        print(f"seed {seed} d {d} r {r} rhat {rhat} time {time.time()-t0:.0f}s max {a1.max():.2f}")
        print("  refine", np.round(a1, 2), [kinds[c] for c in ci], flush=True)
