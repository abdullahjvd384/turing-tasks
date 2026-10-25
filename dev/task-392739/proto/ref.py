"""Prototype reference: Hessians of the empirical second characteristic function at many points,
noise floor from split halves, rank-1 extraction in the Hessian span, alternating refinement."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import linear_sum_assignment


class Sym:
    def __init__(self, d):
        self.d = d
        self.iu = np.triu_indices(d)
        self.w = np.where(self.iu[0] == self.iu[1], 1.0, np.sqrt(2))

    def vec(self, M):
        return M[..., self.iu[0], self.iu[1]] * self.w

    def mat(self, v):
        d = self.d
        M = np.zeros(v.shape[:-1] + (d, d), dtype=v.dtype)
        M[..., self.iu[0], self.iu[1]] = v / self.w
        M[..., self.iu[1], self.iu[0]] = v / self.w
        return M


def hessians(X, U, sym, batch=50):
    """returns complex D(u) = H(u) - H(0) as svec rows (K x m) and |phi(u)|"""
    T, d = X.shape
    Xc = X - X.mean(0)
    Cov = Xc.T @ Xc / T
    XX = sym.vec(Xc[:, :, None] * Xc[:, None, :])
    out = []
    aphi = []
    for b in range(0, len(U), batch):
        Ub = U[b:b + batch]
        E = np.exp(1j * (Xc @ Ub.T))
        phi = E.mean(0)
        g1 = 1j * (Xc.T @ E) / T
        g2 = -(XX.T @ E) / T
        H = g2.T / phi[:, None] - sym.vec(np.einsum("ik,jk->kij", g1, g1)) / (phi[:, None] ** 2)
        out.append(H + sym.vec(Cov)[None, :])
        aphi.append(np.abs(phi))
    return np.vstack(out), np.concatenate(aphi)


def choose_points(X, K, g, lo=0.3, hi=0.85):
    T, d = X.shape
    Xs = X[:: max(1, T // 50000)]
    Xs = Xs - Xs.mean(0)
    dirs = g.standard_normal((K, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    tgt = g.uniform(lo, hi, K)
    ts = np.linspace(0.05, 6, 120)
    U = np.zeros((K, d))
    proj = Xs @ dirs.T  # n x K
    sd = proj.std(0)
    for k in range(K):
        ph = np.abs(np.exp(1j * np.outer(ts / sd[k], proj[:, k])).mean(1))
        j = np.argmax(ph < tgt[k]) if np.any(ph < tgt[k]) else len(ts) - 1
        U[k] = dirs[k] * ts[j] / sd[k]
    return U


def stack(D, aphi):
    w = aphi[:, None]
    return np.vstack([D.real * w, D.imag * w])


def rank1(V, sym, g, nstart=400, iters=400):
    d = sym.d
    sols = []
    for s in range(nstart):
        a = g.standard_normal(d)
        a /= np.linalg.norm(a)
        for it in range(iters):
            P = sym.mat(V @ (V.T @ sym.vec(np.outer(a, a))))
            ev, evec = np.linalg.eigh(P)
            an = evec[:, np.argmax(np.abs(ev))]
            if abs(an @ a) > 1 - 1e-13:
                a = an
                break
            a = an
        sols.append((np.linalg.norm(V.T @ sym.vec(np.outer(a, a))), a))
    return sols


def dedup(sols, k, thr=0.9, sep_deg=3.0):
    sols = sorted(sols, key=lambda t: -t[0])
    out = []
    for obj, a in sols:
        if obj < thr:
            break
        if all(abs(a @ b) < np.cos(np.radians(sep_deg)) for _, b in out):
            out.append((obj, a))
        if len(out) == k:
            break
    return out


def refine(M, A, sym, iters=200):
    """M: rows = weighted svec of Hessian differences; model rows = C @ B with B rows svec(a a^T)"""
    r = A.shape[1]
    for it in range(iters):
        B = np.stack([sym.vec(np.outer(A[:, i], A[:, i])) for i in range(r)])  # r x m
        C = np.linalg.lstsq(B.T, M.T, rcond=None)[0].T  # n x r
        Anew = A.copy()
        for i in range(r):
            R = M - C @ B + np.outer(C[:, i], B[i])
            S = sym.mat(C[:, i] @ R)  # sum_k c_ik R_k
            ev, evec = np.linalg.eigh(S)
            a = evec[:, np.argmax(np.abs(ev))]
            Anew[:, i] = a * np.sign(a @ A[:, i])
            B[i] = sym.vec(np.outer(Anew[:, i], Anew[:, i]))
        delta = np.max(1 - np.abs(np.sum(Anew * A, 0)))
        A = Anew
        if delta < 1e-12:
            break
    return A


def estimate(X, seed=0, K=300, verbose=False):
    g = np.random.default_rng(seed)
    T, d = X.shape
    sym = Sym(d)
    U = choose_points(X, K, g)
    D, aphi = hessians(X, U, sym)
    M = stack(D, aphi)
    h = T // 2
    D1, a1 = hessians(X[:h], U, sym)
    D2, a2 = hessians(X[h:], U, sym)
    E = stack((D1 - D2) / 2, aphi)
    sv = np.linalg.svd(M, compute_uv=False)
    sve = np.linalg.svd(E, compute_uv=False)
    r = int(np.sum(sv > 3.0 * sve[0]))
    if verbose:
        print("sv", np.round(sv, 3))
        print("noise sv", np.round(sve[:5], 3), "-> r =", r)
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    V = Vt[:r].T
    cl = dedup(rank1(V, sym, g), r)
    A0 = np.array([a for _, a in cl]).T
    if verbose:
        print("rank-1 found", A0.shape[1], "objs", np.round([o for o, _ in cl], 4))
    A = refine(M, A0, sym)
    return r, A0, A


def angles(Ahat, A):
    C = np.abs(Ahat.T @ A)
    ri, ci = linear_sum_assignment(-C)
    return np.degrees(np.arccos(np.clip(C[ri, ci], 0, 1))), ci


if __name__ == "__main__":
    import sys, time
    import gen
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        g = np.random.default_rng(1000 + seed)
        r = int(g.integers(8, 14))
        X, A, kinds = gen.make(seed, r=r, T=int(sys.argv[3]) if len(sys.argv) > 3 else 300_000)
        t0 = time.time()
        rhat, A0, Ah = estimate(X.astype(np.float64), seed, verbose=True)
        a0, _ = angles(A0, A)
        a1, ci = angles(Ah, A)
        print(f"seed {seed} r {r} rhat {rhat} time {time.time()-t0:.0f}s")
        print("  init  ", np.round(a0, 2))
        print("  refine", np.round(a1, 2), [kinds[c] for c in ci])
