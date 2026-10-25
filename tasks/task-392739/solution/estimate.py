"""Reference solution: underdetermined blind identification from Hessians of the empirical second
characteristic function.

For x = A s + n with independent sources and Gaussian noise, the second characteristic function
psi(u) = log E exp(i u.x) is  i u.m - u'(Sigma)u/2 + sum_i g_i(a_i.u), so its Hessian satisfies
    H(u) - H(0) = sum_i [g_i''(a_i.u) - g_i''(0)] a_i a_i'
at every u: the Gaussian noise drops out exactly, and every non-Gaussian source contributes a rank-one
term whatever its law (no cumulant needs to be nonzero, and none beyond the fourth moment need exist).
The program
  1. evaluates the empirical H(u) - H(0) at 600 points u spread over the region where the empirical
     characteristic function is not close to zero, in one pass over the data (block sums), and weights each
     point by the inverse of its own sampling-noise level;
  2. stacks real and imaginary parts into a matrix whose row space is span{a_i a_i'} (dimension r);
  3. estimates r by a projected sequential test against linearised noise replicates (random-sign
     combinations of block deviations, i.e. the sampling noise of the same statistic);
  4. finds the r rank-one matrices in that row space (power iterations from many starts:
     a <- leading eigenvector of the projection of a a');
  5. refines all columns jointly by alternating least squares on the stacked Hessian differences;
  6. adds, three times, a second design: lines orthogonal to every set of four estimated columns, along which those
     four sources are (almost) silent, so the others can be probed at larger arguments; then re-tests the
     rank, re-extracts and refines on all points.
Usage: python3 identify.py --data-dir <DIR> --output <FILE>
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json

import numpy as np

R_MIN, R_MAX = 5, 6          # number of sources stated in the instruction
N_POINTS = 600               # evaluation points of the characteristic function
N_BLOCKS = 24                # blocks for the noise replicates
N_REPS = 12                  # linearised noise replicates
RANK_RATIO = 2.0             # signal / noise ratio of the projected sequential rank test
SEED = 20261025
PROBE_ROUNDS = 3             # rounds of the second-stage design


class Sym:
    """Orthonormal coordinates of symmetric d x d matrices (off-diagonal entries scaled by sqrt 2)."""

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


def choose_points(Xc, K, g, lo=0.15, hi=0.9):
    """K points u = t * direction; along each random direction, t is set where the empirical |phi|
    of a subsample first drops below a target drawn uniformly in [lo, hi]."""
    T, d = Xc.shape
    Xs = Xc[:: max(1, T // 20000)]
    dirs = g.standard_normal((K, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    proj = Xs @ dirs.T
    sd = proj.std(0)
    ts = np.linspace(0.05, 6.0, 80)
    tgt = g.uniform(lo, hi, K)
    U = np.zeros((K, d))
    for k in range(K):
        ph = np.abs(np.exp(1j * np.outer(ts / sd[k], proj[:, k])).mean(1))
        below = np.nonzero(ph < tgt[k])[0]
        U[k] = dirs[k] * ts[below[0] if below.size else -1] / sd[k]
    return U


def block_sums(Xc, U, sym, B, batch=40):
    """Per-block sums of exp(i u.x), x exp(i u.x), svec(x x') exp(i u.x) and svec(x x')."""
    T, d = Xc.shape
    XX = sym.vec(Xc[:, :, None] * Xc[:, None, :])
    m, K = XX.shape[1], len(U)
    edges = np.linspace(0, T, B + 1).astype(int)
    S0 = np.zeros((B, K), complex)
    S1 = np.zeros((B, d, K), complex)
    S2 = np.zeros((B, m, K), complex)
    C = np.zeros((B, m))
    for b in range(B):
        sl = slice(edges[b], edges[b + 1])
        C[b] = XX[sl].sum(0)
        for k0 in range(0, K, batch):
            E = np.exp(1j * (Xc[sl] @ U[k0:k0 + batch].T))
            S0[b, k0:k0 + batch] = E.sum(0)
            S1[b, :, k0:k0 + batch] = Xc[sl].T @ E
            S2[b, :, k0:k0 + batch] = XX[sl].T @ E
    return np.diff(edges).astype(float), S0, S1, S2, C


def hessian_differences(N, S0, S1, S2, C, sym):
    """H(u) - H(0) (svec rows, complex) and |phi(u)| from summed moments over N snapshots."""
    phi = S0 / N
    g1 = 1j * S1 / N
    g2 = -S2 / N
    H = g2.T / phi[:, None] - sym.vec(np.einsum("ik,jk->kij", g1, g1)) / (phi[:, None] ** 2)
    return H + (C / N)[None, :], np.abs(phi)


def stacked(D, w):
    return np.vstack([D.real * w[:, None], D.imag * w[:, None]])


def noise_replicates(n, S0, S1, S2, C, sym, w, reps, g, step=1e-3):
    """Linearised sampling noise of the stacked statistic: the change of the statistic when the totals
    move by a random-sign combination of the block deviations (divided by the step)."""
    N = n.sum()
    tot = [S0.sum(0), S1.sum(0), S2.sum(0), C.sum(0)]
    share = n / N
    dev = [S0 - share[:, None] * tot[0], S1 - share[:, None, None] * tot[1],
           S2 - share[:, None, None] * tot[2], C - share[:, None] * tot[3]]
    base, _ = hessian_differences(N, *tot, sym)
    out = []
    for _ in range(reps):
        e = g.choice([-1.0, 1.0], len(n))
        pert = [t + step * np.tensordot(e, dv, 1) for t, dv in zip(tot, dev)]
        Dp, _ = hessian_differences(N, *pert, sym)
        out.append(stacked((Dp - base) / step, w))
    return out


def rank_test(M, noise, ratio):
    """Sequential test: the k-th direction is signal if the largest singular value of M, projected off
    the first k-1 right singular vectors of M, exceeds `ratio` times the mean of the same quantity for
    the noise replicates."""
    m = M.shape[1]
    _, _, Vt = np.linalg.svd(M, full_matrices=False)
    r, ratios = 0, []
    for k in range(m):
        P = np.eye(m) - Vt[:k].T @ Vt[:k]
        sm = np.linalg.svd(M @ P, compute_uv=False)[0]
        se = np.mean([np.linalg.svd(E @ P, compute_uv=False)[0] for E in noise])
        ratios.append(sm / se)
        if sm / se <= ratio:
            break
        r = k + 1
    return r, ratios, Vt


def rank_one_points(V, sym, g, starts=800, iters=400):
    """Unit vectors a with svec(a a') in the column space of V (orthonormal, m x r), from many starts:
    a <- leading (largest |eigenvalue|) eigenvector of mat(V V' svec(a a')). Returns (objective, a) pairs,
    objective = norm of the projection (1 for an exact rank-one element of the space)."""
    d = sym.d
    A = g.standard_normal((starts, d))
    A /= np.linalg.norm(A, axis=1, keepdims=True)
    for _ in range(iters):
        W = sym.vec(A[:, :, None] * A[:, None, :])
        P = sym.mat((W @ V) @ V.T)
        ev, evec = np.linalg.eigh(P)
        j = np.argmax(np.abs(ev), axis=1)
        An = evec[np.arange(starts), :, j]
        An *= np.sign(np.sum(An * A, axis=1))[:, None] + (np.sum(An * A, axis=1) == 0)[:, None]
        done = np.min(np.abs(np.sum(An * A, axis=1))) > 1 - 1e-13
        A = An
        if done:
            break
    obj = np.linalg.norm(sym.vec(A[:, :, None] * A[:, None, :]) @ V, axis=1)
    return obj, A


def distinct(obj, A, k, sep_deg=4.0):
    order = np.argsort(-obj)
    cols = []
    for i in order:
        if all(abs(A[i] @ c) < np.cos(np.radians(sep_deg)) for c in cols):
            cols.append(A[i])
        if len(cols) == k:
            break
    return np.array(cols).T


def refine(M, A, sym, iters=300):
    """Alternating least squares on M ~ C B, rows of B = svec(a_i a_i'): coefficients by least squares,
    then each column as the leading eigenvector of its partial-residual matrix."""
    r = A.shape[1]
    A = A.copy()
    for _ in range(iters):
        B = np.stack([sym.vec(np.outer(A[:, i], A[:, i])) for i in range(r)])
        Cf = np.linalg.lstsq(B.T, M.T, rcond=None)[0].T
        A_old = A.copy()
        for i in range(r):
            R = M - Cf @ B + np.outer(Cf[:, i], B[i])
            ev, evec = np.linalg.eigh(sym.mat(Cf[:, i] @ R))
            a = evec[:, np.argmax(np.abs(ev))]
            A[:, i] = a * (1.0 if a @ A_old[:, i] >= 0 else -1.0)
            B[i] = sym.vec(np.outer(A[:, i], A[:, i]))
        if np.max(1 - np.abs(np.sum(A * A_old, axis=0))) < 1e-13:
            break
    return A


def probe_points(Xc, A, targets=(0.8, 0.6, 0.45, 0.32, 0.22, 0.15, 0.1)):
    """Second-stage design: lines orthogonal to every set of d-1 estimated columns. Along such a line the
    d-1 sources it is orthogonal to are (almost) silent, so |phi| decays more slowly and the remaining sources
    can be excited at larger arguments. Radii where the empirical |phi| of a subsample crosses each target."""
    from itertools import combinations
    T, d = Xc.shape
    Xs = Xc[:: max(1, T // 20000)]
    ts = np.linspace(0.05, 10.0, 120)
    U = []
    for S in combinations(range(A.shape[1]), d - 1):
        _, _, Vt = np.linalg.svd(A[:, list(S)].T)
        v = Vt[-1]
        p = Xs @ v
        ph = np.abs(np.exp(1j * np.outer(ts / p.std(), p)).mean(1))
        for tg in targets:
            below = np.nonzero(ph < tg)[0]
            if below.size:
                U.append(v * ts[below[0]] / p.std())
    return np.array(U)


def stage(Xc, U, sym, g, reps=True):
    """Stacked, noise-weighted Hessian differences at the points U and their noise replicates. Each point's
    rows are divided by that point's own sampling-noise level (root mean square of its replicates)."""
    n, S0, S1, S2, C = block_sums(Xc, U, sym, N_BLOCKS)
    D, _ = hessian_differences(n.sum(), S0.sum(0), S1.sum(0), S2.sum(0), C.sum(0), sym)
    K = len(U)
    raw = noise_replicates(n, S0, S1, S2, C, sym, np.ones(K), N_REPS, g)
    sd = np.sqrt(np.mean([np.sum(E[:K] ** 2 + E[K:] ** 2, axis=1) for E in raw], axis=0) / D.shape[1])
    w = 1.0 / sd
    M = stacked(D, w)
    noise = [E * np.concatenate([w, w])[:, None] for E in raw]
    return M, noise


def extract(M, noise, sym, g):
    r, ratios, Vt = rank_test(M, noise, RANK_RATIO)
    r = int(min(max(r, R_MIN), R_MAX))
    obj, cand = rank_one_points(Vt[:r].T, sym, g)
    return refine(M, distinct(obj, cand, r), sym), ratios


def identify(X, seed=SEED, info=None, two_stage=True):
    g = np.random.default_rng(seed)
    X = np.asarray(X, dtype=np.float64)
    T, d = X.shape
    Xc = X - X.mean(0)
    sym = Sym(d)
    M1, noise1 = stage(Xc, choose_points(Xc, N_POINTS, g), sym, g)
    A, ratios1 = extract(M1, noise1, sym, g)
    ratios2 = []
    if two_stage:
        M, noise = M1, noise1
        for _ in range(PROBE_ROUNDS):
            M2, noise2 = stage(Xc, probe_points(Xc, A), sym, g)
            M = np.vstack([M, M2])
            noise = [np.vstack([a, b]) for a, b in zip(noise, noise2)]
            A2, ratios2 = extract(M, noise, sym, g)
            A = A2 if A2.shape[1] != A.shape[1] else refine(M, A, sym)
            A /= np.linalg.norm(A, axis=0)
    A /= np.linalg.norm(A, axis=0)
    if info is not None:
        info.update(ratios1=[round(float(x), 2) for x in ratios1], ratios2=[round(float(x), 2) for x in ratios2])
    return A


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    X = np.load(os.path.join(a.data_dir, "snapshots.npy"))
    A = identify(X)
    out = {"num_sources": int(A.shape[1]),
           "mixing_columns": [[float(v) for v in A[:, i]] for i in range(A.shape[1])]}
    with open(a.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
