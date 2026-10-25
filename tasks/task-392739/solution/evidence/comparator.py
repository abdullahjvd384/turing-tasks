"""Structurally independent comparator (prototype).

  * statistic 1: Hessians of the empirical second characteristic function on a deterministic shell design
    (rays from the origin, radii where |phi| crosses fixed levels), rows weighted by block-jackknife noise;
  * number of sources: eigen-gap of the weighted stack above a jackknife noise floor (no sequential test);
  * extraction: ALGEBRAIC (De Lathauwer 2006): every 2 x 2 minor of a rank-one symmetric matrix vanishes, which
    is a linear condition on Lambda = lam lam' for X = sum_k lam_k V_k; its solution space is spanned by the
    r matrices lam_i lam_i', which a generalised eigenvalue problem separates (no random starts, no iteration);
  * statistic 2 / final estimate: nonlinear least squares of the empirical log-CHF itself (values, not
    Hessians) on a ridge model  i m.u - u'Su/2 + sum_i h_i(a_i.u)  with smooth profiles h_i, by variable
    projection (Levenberg-Marquardt over the directions only).
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json

import numpy as np
from scipy.optimize import least_squares

R_MIN, R_MAX = 5, 6
LEVELS = (0.85, 0.7, 0.55, 0.42, 0.32, 0.24, 0.18, 0.13)
N_RAYS = 150
N_BLOCKS = 20
EDGE_FACTOR = 1.5
PENCILS = 40


def fib_dirs(n, d, seed=7):
    """Deterministic, well-spread unit directions in R^d (fixed-seed Gaussian, repelled a few steps)."""
    g = np.random.default_rng(seed)
    V = g.standard_normal((n, d))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    for _ in range(30):
        G = V @ V.T
        np.fill_diagonal(G, 0)
        F = (np.sign(G) * np.abs(G) ** 3) @ V
        V = V - 0.05 * F
        V /= np.linalg.norm(V, axis=1, keepdims=True)
    return V


def shell_design(Xc):
    T, d = Xc.shape
    Xs = Xc[:: max(1, T // 20000)]
    dirs = fib_dirs(N_RAYS, d)
    proj = Xs @ dirs.T
    sd = proj.std(0)
    ts = np.linspace(0.02, 8.0, 160)
    rays = []
    for k in range(N_RAYS):
        ph = np.abs(np.exp(1j * np.outer(ts / sd[k], proj[:, k])).mean(1))
        radii = []
        for lv in LEVELS:
            below = np.nonzero(ph < lv)[0]
            if below.size:
                radii.append(ts[below[0]] / sd[k])
        if len(radii) == len(LEVELS):
            rays.append(dirs[k][None, :] * np.array(radii)[:, None])
    return np.array(rays)                       # (R, L, d), radii increasing along each ray


class Sym:
    def __init__(self, d):
        self.d = d
        self.iu = np.triu_indices(d)
        self.w = np.where(self.iu[0] == self.iu[1], 1.0, np.sqrt(2.0))

    def vec(self, M):
        return M[..., self.iu[0], self.iu[1]] * self.w

    def mat(self, v):
        M = np.zeros(v.shape[:-1] + (self.d, self.d), dtype=v.dtype)
        M[..., self.iu[0], self.iu[1]] = v / self.w
        M[..., self.iu[1], self.iu[0]] = v / self.w
        return M


def moments(Xc, U, sym):
    """Per-block sums for phi, grad and Hessian of the empirical CHF at the points U (K x d)."""
    T, d = Xc.shape
    XX = sym.vec(Xc[:, :, None] * Xc[:, None, :])
    edges = np.linspace(0, T, N_BLOCKS + 1).astype(int)
    K, m = len(U), XX.shape[1]
    S0 = np.zeros((N_BLOCKS, K), complex)
    S1 = np.zeros((N_BLOCKS, d, K), complex)
    S2 = np.zeros((N_BLOCKS, m, K), complex)
    C = np.zeros((N_BLOCKS, m))
    for b in range(N_BLOCKS):
        sl = slice(edges[b], edges[b + 1])
        C[b] = XX[sl].sum(0)
        for k0 in range(0, K, 50):
            E = np.exp(1j * (Xc[sl] @ U[k0:k0 + 50].T))
            S0[b, k0:k0 + 50] = E.sum(0)
            S1[b, :, k0:k0 + 50] = Xc[sl].T @ E
            S2[b, :, k0:k0 + 50] = XX[sl].T @ E
    return np.diff(edges).astype(float), S0, S1, S2, C


def hess_diff(N, S0, S1, S2, C, sym):
    phi = S0 / N
    g1 = 1j * S1 / N
    g2 = -S2 / N
    H = g2.T / phi[:, None] - sym.vec(np.einsum("ik,jk->kij", g1, g1)) / phi[:, None] ** 2
    return H + (C / N)[None, :], phi


def jackknife(n, S0, S1, S2, C, sym):
    """Leave-one-block-out Hessian differences -> per-point noise standard deviation."""
    tot = [S0.sum(0), S1.sum(0), S2.sum(0), C.sum(0)]
    N = n.sum()
    reps = []
    for b in range(len(n)):
        Db, _ = hess_diff(N - n[b], tot[0] - S0[b], tot[1] - S1[b], tot[2] - S2[b], tot[3] - C[b], sym)
        reps.append(Db)
    reps = np.array(reps)
    B = len(n)
    var = (B - 1) / B * np.sum(np.abs(reps - reps.mean(0)) ** 2, axis=0)   # K x m
    return np.sqrt(var.mean(1)), reps


def rank_one_algebraic(Vs, sym, g):
    """De Lathauwer's rank-one detection: Vs (r, d, d) symmetric basis. Returns unit columns (d, r)."""
    r, d = Vs.shape[0], sym.d

    def phi(Y, Z):
        t = np.einsum("ij,kl->ijkl", Y, Z) + np.einsum("ij,kl->ijkl", Z, Y)
        return t - t.transpose(0, 3, 2, 1)

    pairs = [(p, q) for p in range(r) for q in range(p, r)]
    G = np.stack([phi(Vs[p], Vs[q]).ravel() * (1.0 if p == q else 2.0) for p, q in pairs], axis=1)
    _, s, Wt = np.linalg.svd(G, full_matrices=False)
    null = Wt[-r:]                                  # r smallest right singular vectors
    W = np.zeros((r, r, r))
    for k in range(r):
        for (p, q), v in zip(pairs, null[k]):
            W[k, p, q] = W[k, q, p] = v
    # simultaneous diagonalisation of the W_k = L diag(.) L': generalised eigenvectors of a random pencil.
    # With noise a pencil can be ill-conditioned, so several pencils are tried and the one whose columns are
    # closest to rank-one elements of the subspace (worst column first) is kept.
    Vflat = np.stack([sym.vec(v) for v in Vs], axis=1)            # m x r, orthonormal columns
    best = None
    for _ in range(PENCILS):
        Wa = np.tensordot(g.standard_normal(r), W, 1)
        Wb = np.tensordot(g.standard_normal(r), W, 1)
        try:
            ev, Vv = np.linalg.eig(np.linalg.solve(Wa, Wb))
            L = np.linalg.inv(Vv).T                               # columns proportional to lam_i
        except np.linalg.LinAlgError:
            continue
        A = np.zeros((d, r))
        for i in range(r):
            lam = L[:, i] * np.exp(-1j * np.angle(L[np.argmax(np.abs(L[:, i])), i]))
            X = np.tensordot(lam.real, Vs, 1)
            evs, evec = np.linalg.eigh(X)
            A[:, i] = evec[:, np.argmax(np.abs(evs))]
        fit = np.linalg.norm(sym.vec(np.einsum("ik,jk->kij", A, A)) @ Vflat, axis=1)   # 1 = exact rank one
        sep = np.max(np.abs(np.triu(A.T @ A, 1)))
        score = fit.min() - (sep > np.cos(np.radians(10.0)))     # duplicated columns disqualify a pencil
        if best is None or score > best[0]:
            best = (score, A)
    if best is None:
        raise RuntimeError("simultaneous diagonalisation failed")
    return best[1]


def psi_on_rays(phi_rays):
    """Unwrapped log of phi along each ray (radii increasing from the origin)."""
    lr = np.log(np.abs(phi_rays))
    ang = np.unwrap(np.concatenate([np.zeros((phi_rays.shape[0], 1)), np.angle(phi_rays)], 1), axis=1)[:, 1:]
    return lr, ang


class Profiles:
    """Smooth even (real part) / odd (imaginary part) profiles h(t), h(0) = 0, as Gaussian bumps."""

    def __init__(self, tmax, nb=9):
        self.c = np.linspace(tmax / nb, tmax, nb)
        self.w = self.c[0] * 1.2

    def even_odd(self, t):
        zp = (t[:, None] - self.c) / self.w
        zm = (t[:, None] + self.c) / self.w
        bp, bm = np.exp(-0.5 * zp ** 2), np.exp(-0.5 * zm ** 2)
        b0 = np.exp(-0.5 * (self.c / self.w) ** 2)
        return bp + bm - 2 * b0, bp - bm


def ridge_residual(A, P, lr, ang, w, prof):
    d = P.shape[1]
    iu = np.triu_indices(d)
    quad = -0.5 * P[:, iu[0]] * P[:, iu[1]] * np.where(iu[0] == iu[1], 1.0, 2.0)
    Re, Im = [quad], [P]
    for i in range(A.shape[1]):
        E, O = prof.even_odd(P @ A[:, i])
        Re.append(E)
        Im.append(O)
    Re, Im = np.hstack(Re), np.hstack(Im)
    cr = np.linalg.lstsq(Re * w[:, None], lr * w, rcond=None)[0]
    ci = np.linalg.lstsq(Im * w[:, None], ang * w, rcond=None)[0]
    return np.concatenate([(Re @ cr - lr) * w, (Im @ ci - ang) * w])


def identify(X, info=None):
    g = np.random.default_rng(11)
    X = np.asarray(X, dtype=np.float64)
    T, d = X.shape
    Xc = X - X.mean(0)
    sym = Sym(d)
    rays = shell_design(Xc)                                   # (R, L, d)
    R, L, _ = rays.shape
    U = rays.reshape(-1, d)
    n, S0, S1, S2, C = moments(Xc, U, sym)
    D, phi = hess_diff(n.sum(), S0.sum(0), S1.sum(0), S2.sum(0), C.sum(0), sym)
    sd, reps = jackknife(n, S0, S1, S2, C, sym)
    w = 1.0 / sd
    M = np.vstack([D.real * w[:, None], D.imag * w[:, None]])
    s = np.linalg.svd(M, compute_uv=False)
    # rows are whitened by their jackknife noise level, so pure noise would have singular values below the
    # random-matrix edge sqrt(rows) + sqrt(cols); r = number of singular values beyond EDGE_FACTOR x that edge
    floor = np.sqrt(M.shape[0]) + np.sqrt(M.shape[1])
    r = int(min(max(np.sum(s > EDGE_FACTOR * floor), R_MIN), R_MAX))
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    A0 = rank_one_algebraic(sym.mat(Vt[:r]), sym, g)
    # final estimate: ridge least squares on the empirical log-CHF values along the rays
    lr, ang = psi_on_rays(phi.reshape(R, L))
    P = U
    wv = np.abs(phi)                                          # sd of log phi ~ 1 / (|phi| sqrt T)
    prof = Profiles(np.max(np.abs(P @ A0)) * 1.05)
    f = lambda th: ridge_residual(th.reshape(d, r) / np.linalg.norm(th.reshape(d, r), axis=0), P, lr.ravel(),
                                  ang.ravel(), wv, prof)
    res = least_squares(f, A0.ravel(), method="lm", max_nfev=4000)
    A = res.x.reshape(d, r)
    A /= np.linalg.norm(A, axis=0)
    if info is not None:
        info.update(sv=[round(float(x), 3) for x in s[:10]], floor=round(float(floor), 3), r=r, A0=A0)
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    A = identify(np.load(os.path.join(a.data_dir, "snapshots.npy")))
    with open(a.output, "w") as fh:
        json.dump({"num_sources": int(A.shape[1]), "mixing_columns": [[float(v) for v in A[:, i]]
                                                                       for i in range(A.shape[1])]}, fh)


if __name__ == "__main__":
    main()
