"""Markov-modulated Brownian motion with drift: state-resolved first-passage laws over a distance.

X(t) = integral of v_{S(u)} du + sqrt(2 D) W(t), S a CTMC with generator Q (K states), all v_k > 0.
Psi_L(s)[i, j] = E[exp(-s T_L); S(T_L) = j | S(0) = i, X(0) = 0] with T_L the first time X reaches L.
By spatial homogeneity and the strong Markov property Psi_{a+b} = Psi_a Psi_b, and the backward equation
D u'' + V u' + (Q - s I) u = 0 (u(L) = I, bounded as x -> -inf) gives Psi_L(s) = W exp(-Theta L) W^{-1}
with (D theta^2 I + theta V + Q - s I) w = 0, the K roots theta with Re theta > 0.
Time-domain densities / CDFs by Talbot's inversion.
"""
import numpy as np

OPENBLAS = None


def quad_roots(s, v, Q, D):
    """Roots theta (Re > 0) and vectors of the quadratic eigenproblem, vectorised over s (complex array)."""
    s = np.asarray(s, dtype=complex)
    K = len(v)
    n = s.shape[0]
    # companion linearisation: [theta^2 D I + theta V + (Q - sI)] w = 0 -> theta [w; theta w]
    # z = [w, y] with y = theta w: theta w = y ; theta y = -(V y + (Q - sI) w)/D
    A = np.zeros((n, 2 * K, 2 * K), dtype=complex)
    A[:, :K, K:] = np.eye(K)
    A[:, K:, :K] = -(Q[None, :, :] - s[:, None, None] * np.eye(K)[None]) / D
    A[:, K:, K:] = -np.diag(v)[None] / D
    lam, vec = np.linalg.eig(A)
    # choose the K eigenvalues with positive real part (for Re s > 0 exactly K of them)
    order = np.argsort(-lam.real, axis=1)
    idx = order[:, :K]
    theta = np.take_along_axis(lam, idx, axis=1)
    W = np.take_along_axis(vec[:, :K, :], idx[:, None, :], axis=2)
    return theta, W


def psi(s, L, v, Q, D):
    """Psi_L(s) for an array of complex s: shape (n, K, K)."""
    theta, W = quad_roots(s, v, Q, D)
    E = np.exp(-theta * L)                        # (n, K)
    return np.einsum("nik,nk,nkj->nij", W, E, np.linalg.inv(W))


def invert(fhat, t, A=18.4, N=18, M=12):
    """Inverse Laplace transform of fhat(s) at times t (array) by the Euler algorithm (Abate & Whitt 1995):
    nodes s_k = (A + 2 pi i k) / (2 t), k = 0..N+M, all with Re s = A/(2t) > 0 (so the K roots with Re theta > 0
    of the quadratic eigenproblem are the right analytic branch at every node), alternating series accelerated by
    binomial (Euler) averaging of the partial sums S_N..S_{N+M}. Discretisation error about exp(-A) relative to the
    function's magnitude. fhat is vectorised over an array of complex s and may return extra trailing axes."""
    t = np.asarray(t, dtype=float)
    k = np.arange(N + M + 1)
    s = (A + 2j * np.pi * k[None, :]) / (2 * t[:, None])                 # (n, N+M+1)
    vals = fhat(s.ravel())
    vals = vals.reshape(s.shape + vals.shape[1:]).real
    extra = (1,) * (vals.ndim - 2)
    sign = ((-1.0) ** k).reshape((1, -1) + extra)
    terms = sign * vals
    terms[:, 0] *= 0.5
    partial = np.cumsum(terms, axis=1)                                   # S_0 .. S_{N+M}
    from math import comb
    w = np.array([comb(M, j) for j in range(M + 1)], dtype=float) / 2.0 ** M
    acc = np.einsum("j,nj...->n...", w, partial[:, N:N + M + 1])
    return (np.exp(A / 2) / t).reshape((-1,) + extra) * acc


def fpt_density_matrix(t, L, v, Q, D, **kw):
    """State-resolved FPT density matrices f_L(t)[i, j] at times t: shape (len(t), K, K)."""
    return invert(lambda s: psi(s, L, v, Q, D), t, **kw)


def fpt_cdf(t, L, v, Q, D, pi0, **kw):
    """CDF of T_L for the start distribution pi0 at times t."""
    K = len(v)

    def fhat(s):
        P = psi(s, L, v, Q, D)
        return np.einsum("i,nij->n", pi0, P).sum(axis=-1) / s if P.ndim == 3 else None
    # pi0 Psi 1 / s
    def fhat2(s):
        P = psi(s, L, v, Q, D)
        return (np.einsum("i,nij->nj", pi0, P).sum(axis=1)) / s
    return invert(fhat2, t, **kw)


def stationary(Q):
    K = Q.shape[0]
    A = np.vstack([Q.T, np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1
    return np.linalg.lstsq(A, b, rcond=None)[0]


def quantiles(levels, L, v, Q, D, pi0, tol=1e-9, **kw):
    """Quantiles of T_L by bisection on the CDF."""
    levels = np.asarray(levels, float)
    vbar = float(pi0 @ v)
    lo = np.full(levels.shape, 1e-6)
    hi = np.full(levels.shape, 50 * L / vbar + 50 * np.sqrt(D))
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        F = fpt_cdf(mid, L, v, Q, D, pi0, **kw)
        up = F < levels
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
        if np.all(hi - lo < tol * hi):
            break
    return 0.5 * (lo + hi)


def simulate(n, L_list, v, Q, D, rng, dt=1e-3):
    """Monte Carlo of first-passage times at each L in L_list for n independent particles (Euler-Maruyama
    with Brownian-bridge crossing correction for the time). Returns array (n, len(L_list))."""
    K = len(v)
    pi0 = stationary(Q)
    rates = -np.diag(Q)
    P = Q / rates[:, None]
    np.fill_diagonal(P, 0)
    out = np.full((n, len(L_list)), np.nan)
    x = np.zeros(n)
    st = rng.choice(K, size=n, p=pi0)
    next_sw = rng.exponential(1 / rates[st])
    t = 0.0
    alive = np.ones(n, bool)
    Lmax = max(L_list)
    sd = np.sqrt(2 * D * dt)
    nxt = np.zeros(n, int)                        # index of next detector per particle
    Ls = np.array(L_list)
    while alive.any():
        # switching at the end of a dwell
        sw = (next_sw <= t) & alive
        if sw.any():
            idx = np.nonzero(sw)[0]
            for i in idx:
                st[i] = rng.choice(K, p=P[st[i]])
                next_sw[i] = t + rng.exponential(1 / rates[st[i]])
        xold = x.copy()
        x = x + v[st] * dt + sd * rng.standard_normal(n)
        t += dt
        target = Ls[np.minimum(nxt, len(Ls) - 1)]
        crossed = alive & (x >= target)
        # bridge correction: probability the path crossed within the step although x < target
        not_cr = alive & ~crossed
        if not_cr.any():
            a = target[not_cr] - xold[not_cr]
            b = target[not_cr] - x[not_cr]
            pcross = np.exp(-a * b / (D * dt))
            hit = rng.random(pcross.shape) < pcross
            ids = np.nonzero(not_cr)[0][hit]
            crossed[ids] = True
        if crossed.any():
            ids = np.nonzero(crossed)[0]
            out[ids, nxt[ids]] = t
            nxt[ids] += 1
            alive[ids] = nxt[ids] < len(Ls)
    return out


if __name__ == "__main__":
    import time
    rng = np.random.default_rng(1)
    v = np.array([1.0, 0.3])
    Q = np.array([[-0.2, 0.2], [0.3, -0.3]])
    D = 0.02
    pi0 = stationary(Q)
    print("pi", pi0, "vbar", pi0 @ v)
    for L in (1.0, 4.0, 40.0):
        t0 = time.time()
        q = quantiles([0.1, 0.5, 0.9], L, v, Q, D, pi0)
        print(f"L={L}: quantiles {q} ({time.time()-t0:.2f}s)")
    t0 = time.time()
    sim = simulate(20000, [1.0, 4.0, 40.0], v, Q, D, rng, dt=2e-3)
    print(f"MC {time.time()-t0:.1f}s")
    for j, L in enumerate((1.0, 4.0, 40.0)):
        print(f"L={L}: MC quantiles {np.quantile(sim[:, j], [0.1, 0.5, 0.9])}")
