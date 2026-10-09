"""Reference forecaster for #381775 v2b with EVERY structure estimated from the history (no true
parameters). Fast staged estimation, then exact Rao-Blackwellised particle-filter forecasting.

  1. mean      : per-unit level + shared season, Poisson GLM (pooled season) on the history
  2. groups    : log residuals minus the all-unit mean, 4-week smoothed, correlation matrix;
                 number of groups = 1 + #eigenvalues above a permutation null; spectral k-means
  3. shocks    : Gaussian state-space on log residuals with states (common, group_1..G), each AR(1);
                 (rho_c, tau_c, rho_g, tau_g) by Kalman maximum likelihood
  4. regimes   : 2-state hidden Markov model on the NB likelihood given the mean x smoothed shocks,
                 parameters pooled across units (EM-free: direct ML over 4 parameters); kept if BIC prefers
  5. levels    : per-unit binary segmentation of residual means; h and sd from detected jumps; kept if found
  6. forecast  : model.rbpf with the estimated spec
"""
import numpy as np
from scipy.optimize import minimize

import model as Mo


def fit_mean(y, E):
    U, T = y.shape
    t = np.arange(T)
    S, C = np.sin(2 * np.pi * t / 52), np.cos(2 * np.pi * t / 52)

    def nll(th):
        a, s, c = th[:U], th[U], th[U + 1]
        eta = np.log(E) + a[:, None] + s * S[None, :] + c * C[None, :]
        return -(y * eta - np.exp(eta)).sum()

    def grad(th):
        a, s, c = th[:U], th[U], th[U + 1]
        eta = np.log(E) + a[:, None] + s * S[None, :] + c * C[None, :]
        r = y - np.exp(eta)
        return -np.r_[r.sum(1), (r * S[None, :]).sum(), (r * C[None, :]).sum()]
    a0 = np.log(y.mean(1) / E.mean(1))
    r = minimize(nll, np.r_[a0, 0, 0], jac=grad, method="L-BFGS-B")
    a, s, c = r.x[:U], r.x[U], r.x[U + 1]
    return a, s, c


def mean_matrix(E, a, s, c, T):
    t = np.arange(T)
    return E[:, :T] * np.exp(a[:, None] + s * np.sin(2 * np.pi * t / 52)[None, :] + c * np.cos(2 * np.pi * t / 52)[None, :])


def find_groups(R, rng, max_g=5, n_perm=20):
    U, T = R.shape
    X = R - R.mean(0, keepdims=True)
    Xs = np.apply_along_axis(lambda v: np.convolve(v, np.ones(4) / 4, mode="same"), 1, X)
    vals, vecs = np.linalg.eigh(np.corrcoef(Xs))
    null = []
    for _ in range(n_perm):                       # circular time shifts per unit destroy co-movement
        Z = np.stack([np.roll(Xs[u], rng.integers(T)) for u in range(U)])
        null.append(np.linalg.eigvalsh(np.corrcoef(Z))[-1])
    thr = np.quantile(null, 0.95)
    n_big = int((vals[::-1] > thr).sum())
    G = min(max_g, n_big + 1) if n_big >= 1 else 1
    if G == 1:
        return 1, np.zeros(U, int)
    V = vecs[:, -(G - 1):] if G > 1 else vecs[:, -1:]
    best = None
    for _ in range(60):
        cen = V[rng.choice(U, G, replace=False)]
        for _ in range(60):
            lab = np.argmin(((V[:, None, :] - cen[None]) ** 2).sum(-1), 1)
            cen = np.array([V[lab == g].mean(0) if np.any(lab == g) else cen[g] for g in range(G)])
        sse = ((V - cen[lab]) ** 2).sum()
        if best is None or sse < best[0]:
            best = (sse, lab)
    return G, best[1]


def kalman_shocks(R, noise_var, cl, G, use_groups):
    """MLE of AR(1) common + group shocks on log residuals R (U x T); returns params and smoothed shock matrix."""
    U, T = R.shape
    K = 1 + (G if use_groups else 0)
    Lam = np.zeros((U, K))
    Lam[:, 0] = 1.0
    if use_groups:
        Lam[np.arange(U), 1 + cl] = 1.0
    Rn = np.diag(noise_var)

    def run(th, smooth=False):
        rc, tc, rg, tg = np.tanh(th[0]), np.exp(th[1]), np.tanh(th[2]), np.exp(th[3])
        F = np.diag([rc] + [rg] * (K - 1))
        Q = np.diag([tc ** 2 * (1 - rc ** 2)] + [tg ** 2 * (1 - rg ** 2)] * (K - 1))
        x, P = np.zeros(K), np.diag([tc ** 2] + [tg ** 2] * (K - 1))
        ll = 0.0
        xs, Ps, xp_l, Pp_l = [], [], [], []
        for t in range(T):
            if t > 0:
                x, P = F @ x, F @ P @ F.T + Q
            xp_l.append(x); Pp_l.append(P)
            S_ = Lam @ P @ Lam.T + Rn
            v = R[:, t] - Lam @ x
            Si = np.linalg.inv(S_)
            ll -= 0.5 * (np.linalg.slogdet(S_)[1] + v @ Si @ v)
            Kg = P @ Lam.T @ Si
            x, P = x + Kg @ v, P - Kg @ Lam @ P
            xs.append(x); Ps.append(P)
        if not smooth:
            return ll
        xsm = np.array(xs)
        for t in range(T - 2, -1, -1):           # RTS smoother
            J = Ps[t] @ F.T @ np.linalg.inv(Pp_l[t + 1])
            xsm[t] = xs[t] + J @ (xsm[t + 1] - xp_l[t + 1])
        return ll, xsm
    th0 = [np.arctanh(0.8), np.log(0.05), np.arctanh(0.8), np.log(0.05)]
    bounds = [(-3, 3), (-7, 0), (-3, 3), (-7, 0)]
    r = minimize(lambda th: -run(th), th0, method="L-BFGS-B", bounds=bounds)
    ll, xsm = run(r.x, smooth=True)
    shock = xsm @ Lam.T                           # T x U
    return (np.tanh(r.x[0]), np.exp(r.x[1]), np.tanh(r.x[2]), np.exp(r.x[3])), shock.T, ll


def fit_regimes(y, mu):
    """Pooled 2-state HMM on NB(mu, k_state); returns params and BIC gain vs constant dispersion."""
    U, T = y.shape

    def hmm_ll(th):
        k0, k1 = np.exp(th[0]), np.exp(th[1])
        pcc, ptt = 1 / (1 + np.exp(-th[2])), 1 / (1 + np.exp(-th[3]))
        l0 = np.exp(Mo.nb_logpmf(y, mu, k0)); l1 = np.exp(Mo.nb_logpmf(y, mu, k1))
        pi1 = (1 - pcc) / (2 - pcc - ptt)
        a = np.column_stack([np.full(U, 1 - pi1), np.full(U, pi1)])
        ll = 0.0
        for t in range(T):
            if t > 0:
                a = np.column_stack([a[:, 0] * pcc + a[:, 1] * (1 - ptt), a[:, 0] * (1 - pcc) + a[:, 1] * ptt])
            a = a * np.column_stack([l0[:, t], l1[:, t]])
            sc = a.sum(1)
            ll += np.log(sc + 1e-300).sum()
            a = a / sc[:, None]
        return ll

    def nb_ll(lk):
        return Mo.nb_logpmf(y, mu, np.exp(lk)).sum()
    r1 = minimize(lambda lk: -nb_ll(lk[0]), [np.log(20)], method="L-BFGS-B", bounds=[(-2, 8)])
    best = None
    for st in ([np.log(50), np.log(8), 4.0, 2.5], [np.log(30), np.log(5), 3.0, 1.5]):
        r = minimize(lambda th: -hmm_ll(th), st, method="Nelder-Mead", options={"maxfev": 600, "xatol": 1e-3, "fatol": 0.05})
        if best is None or r.fun < best.fun:
            best = r
    k0, k1 = np.exp(best.x[0]), np.exp(best.x[1])
    if k1 > k0:
        k0, k1 = k1, k0
        best.x[2], best.x[3] = best.x[3], best.x[2]
    gain = (-best.fun - (-r1.fun)) - 0.5 * 3 * np.log(U * T)          # BIC gain (3 extra parameters)
    return dict(k_calm=k0, k_turb=k1, p_cc=1 / (1 + np.exp(-best.x[2])), p_tt=1 / (1 + np.exp(-best.x[3]))), gain, np.exp(r1.x[0])


def fit_levels(R, min_seg=20, z_thr=5.0):
    """Binary segmentation of each unit's residual mean. Returns (spec or None, n_jumps, step matrix)."""
    jumps = []
    U, T = R.shape
    steps = np.zeros_like(R)
    for u in range(U):
        cuts = []
        segs = [(0, T)]
        while segs:
            lo, hi = segs.pop()
            x = R[u, lo:hi]
            n = len(x)
            if n < 2 * min_seg:
                continue
            cs = np.cumsum(x)
            k = np.arange(min_seg, n - min_seg)
            m1, m2 = cs[k - 1] / k, (cs[-1] - cs[k - 1]) / (n - k)
            s = np.std(x) + 1e-9
            zstat = np.abs(m1 - m2) / (s * np.sqrt(1 / k + 1 / (n - k)))
            j = int(np.argmax(zstat))
            if zstat[j] > z_thr:
                jumps.append(m2[j] - m1[j])
                cuts.append(lo + k[j])
                segs += [(lo, lo + k[j]), (lo + k[j], hi)]
        b = [0] + sorted(cuts) + [T]
        for lo, hi in zip(b[:-1], b[1:]):
            steps[u, lo:hi] = R[u, lo:hi].mean()
        steps[u] -= steps[u, 0]                       # level path relative to the start
    n = len(jumps)
    if n == 0:
        return None, 0, np.zeros_like(R)
    return (dict(h=max(n / (U * T), 1e-4), sd=float(min(max(np.sqrt(np.mean(np.square(jumps))), 0.05), 0.3))), n, steps)


def build_spec(y_hist, E_hist, rng):
    U, T = y_hist.shape
    a, s, c = fit_mean(y_hist, E_hist)
    m0 = mean_matrix(E_hist, a, s, c, T)
    R = np.log((y_hist + 0.5) / m0)
    # abrupt level changes first: they leave persistent residual offsets that would look like co-movement
    lev, nj, steps = fit_levels(R - R.mean(0, keepdims=True))
    if lev is None or nj < 3:
        lev, steps = None, np.zeros_like(R)
    R2 = R - steps
    G, cl = find_groups(R2, rng)
    noise_var = np.var(R2 - R2.mean(0, keepdims=True), axis=1) * 0.8 + 1e-4
    (rc, tc, rg, tg), shock, ll = kalman_shocks(R2, noise_var, cl, G, G > 1)
    spec = {}
    if tc > 0.02:
        spec["common"] = dict(rho=rc, tau=tc)
    if G > 1 and tg > 0.02:
        spec["groups"] = dict(G=G, rho=rg, tau=tg)
    if lev is not None:
        spec["levels"] = lev
    mu_fit = m0 * np.exp(shock + steps)
    reg, gain, k_const = fit_regimes(y_hist, mu_fit)
    if gain > 10:
        spec["regimes"] = reg
    return spec, (a, s, c), (cl if G > 1 else np.zeros(U, int)), dict(G=G, n_jumps=nj, regime_bic_gain=round(float(gain), 1), k_const=k_const)


def forecast_lp(y_all, E_all, T_hist, rng, M=1500, seed=7):
    spec, (a, s, c), cl, info = build_spec(y_all[:, :T_hist].astype(float), E_all[:, :T_hist], rng)
    T = y_all.shape[1]
    m0 = mean_matrix(E_all, a, s, c, T)
    if "regimes" not in spec:
        info["k_const_used"] = info["k_const"]
    ks, Pr, pr0, lg, lpri, l0, h, sh, G, clv = Mo.filter_inputs(spec, cl)
    if "regimes" not in spec:
        ks = np.array([info["k_const"]])
    lp = Mo.rbpf(y_all.astype(np.float64), m0, ks, Pr, pr0, lg, lpri, l0, h, sh, G, clv.astype(np.int64), M, seed)
    return lp, spec, info
