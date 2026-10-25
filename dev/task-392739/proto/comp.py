"""Prototype comparator: ridge decomposition of the empirical second characteristic function.

psi(u) = log E exp(i u.x)  is modelled as  i mu.u - u'Su/2 + sum_i h_i(a_i.u)
with h_i(-t) = conj h_i(t) (real part even, imaginary part odd) expanded in B-spline-like bumps.
For fixed directions the model is linear (variable projection); directions are added greedily
(projection pursuit on psi) and refined jointly; the number of ridges is chosen on held-out halves.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import least_squares


def emp_psi(X, U):
    """unwrapped log of the empirical CHF along rays: U is (R, L, d) = R rays x L radii (increasing)"""
    R, L, d = U.shape
    Xc = X - X.mean(0)
    flat = U.reshape(-1, d)
    phi = np.empty(len(flat), complex)
    for b in range(0, len(flat), 200):
        phi[b:b + 200] = np.exp(1j * (Xc @ flat[b:b + 200].T)).mean(0)
    phi = phi.reshape(R, L)
    lr = np.log(np.abs(phi))
    ang = np.unwrap(np.concatenate([np.zeros((R, 1)), np.angle(phi)], 1), axis=1)[:, 1:]
    return lr, ang, np.abs(phi)


def rays(X, R, L, g, phimin=0.2):
    T, d = X.shape
    Xs = X[:: max(1, T // 40000)]
    Xs = Xs - Xs.mean(0)
    dirs = g.standard_normal((R, d))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    proj = Xs @ dirs.T
    sd = proj.std(0)
    ts = np.linspace(0.02, 8, 400)
    U = np.zeros((R, L, d))
    for k in range(R):
        ph = np.abs(np.exp(1j * np.outer(ts / sd[k], proj[:, k])).mean(1))
        j = np.argmax(ph < phimin) if np.any(ph < phimin) else len(ts) - 1
        tmax = ts[j] / sd[k]
        U[k] = dirs[k][None, :] * np.linspace(tmax / L, tmax, L)[:, None]
    return U


class Basis:
    def __init__(self, tmax, nb=10):
        self.c = np.linspace(-tmax, tmax, 2 * nb + 1)
        self.w = self.c[1] - self.c[0]

    def even_odd(self, t):
        # smooth bumps; even part from symmetric pairs, odd part from antisymmetric pairs
        z = (t[..., None] - self.c) / self.w
        B = np.exp(-0.5 * z ** 2 * 2.0)
        n = (len(self.c) - 1) // 2
        Bp, Bm = B[..., n + 1:], B[..., :n][..., ::-1]
        E = Bp + Bm - 2 * np.exp(-0.5 * ((self.c[n + 1:]) / self.w) ** 2 * 2.0)  # h(0)=0
        O = Bp - Bm
        return E, O


def design(U, A, basis):
    """columns: real part (even) and imag part (odd) blocks; quadratic & linear terms"""
    R, L, d = U.shape
    P = U.reshape(-1, d)
    iu = np.triu_indices(d)
    quad = -0.5 * (P[:, iu[0]] * P[:, iu[1]]) * np.where(iu[0] == iu[1], 1.0, 2.0)
    lin = P
    Re_cols = [quad]
    Im_cols = [lin]
    for i in range(A.shape[1]):
        E, O = basis.even_odd(P @ A[:, i])
        Re_cols.append(E)
        Im_cols.append(O)
    return np.hstack(Re_cols), np.hstack(Im_cols)


def residual(A, U, lr, ang, w, basis):
    Dr, Di = design(U, A, basis)
    yr, yi = lr.ravel(), ang.ravel()
    ww = w.ravel()
    cr = np.linalg.lstsq(Dr * ww[:, None], yr * ww, rcond=None)[0]
    ci = np.linalg.lstsq(Di * ww[:, None], yi * ww, rcond=None)[0]
    return np.concatenate([(Dr @ cr - yr) * ww, (Di @ ci - yi) * ww])


def sph(theta):
    """angles -> unit columns"""
    return theta / np.linalg.norm(theta, axis=0, keepdims=True)


def fit_dirs(A0, U, lr, ang, w, basis, iters=60):
    d, r = A0.shape
    f = lambda th: residual(sph(th.reshape(d, r)), U, lr, ang, w, basis)
    res = least_squares(f, A0.ravel(), method="lm", max_nfev=iters * (d * r + 1))
    return sph(res.x.reshape(d, r)), np.sum(res.fun ** 2)


def estimate(X, seed=0, rmax=10, R=160, L=12, verbose=False):
    g = np.random.default_rng(seed)
    T, d = X.shape
    U = rays(X, R, L, g)
    lr, ang, aphi = emp_psi(X, U)
    h = T // 2
    lr1, an1, _ = emp_psi(X[:h], U)
    lr2, an2, _ = emp_psi(X[h:], U)
    tmax = np.max(np.abs(np.einsum("rld,de->rle", U, np.eye(d)))) * np.sqrt(d)
    basis = Basis(np.max(np.linalg.norm(U, axis=2)))
    w = aphi
    A = np.zeros((d, 0))
    cv_prev = None
    best = None
    for k in range(1, rmax + 1):
        cand = g.standard_normal((d, 600))
        cand /= np.linalg.norm(cand, axis=0)
        sc = [np.sum(residual(np.hstack([A, cand[:, [j]]]), U, lr, ang, w, basis) ** 2) for j in range(cand.shape[1])]
        j = int(np.argmin(sc))
        A1, ss = fit_dirs(np.hstack([A, cand[:, [j]]]), U, lr, ang, w, basis)
        # held-out: fit coefficients on half 1, evaluate on half 2 (and vice versa)
        r12 = residual_cv(A1, U, (lr1, an1), (lr2, an2), w, basis)
        if verbose:
            print(f"  k={k} ss={ss:.4g} cv={r12:.4g}", flush=True)
        if cv_prev is not None and r12 > cv_prev * 0.98:
            break
        A, cv_prev, best = A1, r12, A1
    return best.shape[1], best


def residual_cv(A, U, h1, h2, w, basis):
    Dr, Di = design(U, A, basis)
    ww = w.ravel()
    tot = 0.0
    for (la, aa), (lb, ab) in ((h1, h2), (h2, h1)):
        cr = np.linalg.lstsq(Dr * ww[:, None], la.ravel() * ww, rcond=None)[0]
        ci = np.linalg.lstsq(Di * ww[:, None], aa.ravel() * ww, rcond=None)[0]
        tot += np.sum(((Dr @ cr - lb.ravel()) * ww) ** 2) + np.sum(((Di @ ci - ab.ravel()) * ww) ** 2)
    return tot


if __name__ == "__main__":
    import sys, time
    import gen
    from ref import angles
    d = int(sys.argv[4]) if len(sys.argv) > 4 else 5
    for seed in range(int(sys.argv[1]), int(sys.argv[2])):
        g = np.random.default_rng(1000 + seed)
        r = int(g.integers(d + 1, d + 4))
        X, A, kinds = gen.make(seed, d=d, r=r, T=int(sys.argv[3]))
        t0 = time.time()
        rhat, Ah = estimate(X.astype(np.float64), seed, verbose=True)
        a1, ci = angles(Ah, A)
        print(f"seed {seed} d {d} r {r} rhat {rhat} time {time.time()-t0:.0f}s max {a1.max():.2f}")
        print("  comp", np.round(a1, 2), [kinds[c] for c in ci], flush=True)
