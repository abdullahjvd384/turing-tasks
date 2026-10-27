"""Structurally independent correct method for task 392739 (threshold-rationale evidence, graded by replay).

python3 comparator.py --data-dir <DIR> --output <FILE>

Different model class, estimator and prediction from the reference (solution/estimate.py):
  * model class: a DISCRETE-TIME hidden Markov chain on a lattice of step EPS (months) with two absorbing exits
    (progression, loss to follow-up); the one-step transition matrix is the Euler matrix I + G EPS (no matrix
    exponential, no eigendecomposition); an exit observed at time tau is placed in the lattice step containing it;
  * stated class enforced by the same bounded parametrisation as the reference (rates, hazards, sd, onset-law
    floor, marker separation);
  * estimator: the EM algorithm (Baum-Welch forward-backward on the lattice, free entry law, Gaussian emissions at
    the visit steps) provides the starting point; the lattice log-likelihood plus the Poisson term of the cohort size
    (cohort size ~ Poisson(onset rate x mean incident duration of the fitted discrete chain)) is then maximised
    directly (L-BFGS-B, finite differences) with the entry law tied to the onset law by the DISCRETE length-bias
    relation beta ∝ alpha (I - P_s)^{-1} (P_s = I + (Q - Lambda) EPS, the survival-only step matrix);
    K = 2 and 3 are fitted and the higher objective kept;
  * prediction: the incident progression-time distribution of the fitted discrete chain by the exact lattice
    recursion, quantiles by linear interpolation between lattice points.
The agreement of its quantiles with the reference's on every hidden dataset (calibration_table.txt) is the evidence
that the tolerance is attainable by more than one construction; the lattice step is a source of bias of order
EPS x (largest hazard) / 2 (below 0.7 % at EPS = 0.05 and hazard 0.25).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize

EPS = 0.05
LEVELS = np.array([0.1, 0.5, 0.9])
EXIT_CODE = {"progression": 0, "dropout": 1, "censored": 2}
T0 = time.time()


def load(d):
    design = json.load(open(os.path.join(d, "design.json")))
    W, delta, rate = float(design["follow_up_window"]), float(design["visit_interval"]), float(design["onset_rate"])
    fu = np.genfromtxt(os.path.join(d, "followup.csv"), delimiter=",", skip_header=1, dtype=None, encoding="utf-8",
                       names=("patient", "exit_time", "exit_type"))
    pid = np.asarray(fu["patient"], int)
    order = np.argsort(pid)
    pid, tau = pid[order], np.asarray(fu["exit_time"], float)[order]
    kind = np.array([EXIT_CODE[str(x)] for x in np.asarray(fu["exit_type"])[order]], int)
    row = {p: i for i, p in enumerate(pid)}
    mk = np.loadtxt(os.path.join(d, "marker.csv"), delimiter=",", skiprows=1)
    ids = np.array([row[int(p)] for p in mk[:, 0]], int)
    vj = np.rint(mk[:, 1] / delta).astype(int)
    return tau, kind, ids, vj, mk[:, 2], W, delta, rate


class Lattice:
    """Per individual: exit step T_i (the step containing tau, or the last step for censoring), exit kind, and
    the marker values at the visit steps (visit j at lattice step j * delta / EPS)."""
    def __init__(self, tau, kind, ids, vj, yv, W, delta, rate):
        self.n = len(tau)
        self.rate = rate
        self.kind = kind
        self.steps_per_visit = int(round(delta / EPS))
        self.nsteps = int(round(W / EPS))
        self.T = np.minimum(np.floor(tau / EPS).astype(int), self.nsteps - 1)
        self.T[kind == 2] = self.nsteps - 1
        nvis = int(np.ceil(W / delta - 1e-9))
        self.Y = np.full((self.n, nvis), np.nan)
        self.Y[ids, vj] = yv
        self.has = ~np.isnan(self.Y)
        self.order = np.argsort(self.T)


def emissions(L, mu, sigma):
    c = 1.0 / (sigma * np.sqrt(2 * np.pi))
    E = np.ones((L.n, L.Y.shape[1], len(mu)))
    for j in range(L.Y.shape[1]):
        sel = L.has[:, j]
        E[sel, j] = c * np.exp(-0.5 * ((L.Y[sel, j][:, None] - mu[None, :]) / sigma) ** 2)
    return E


def forward(L, beta, P, e, E, keep=False):
    """Scaled forward pass on the lattice; returns the log-likelihood (and the scaled alphas if keep)."""
    n, S, K = L.n, L.nsteps, len(beta)
    A = np.zeros((S, n, K)) if keep else None
    a = beta[None, :] * E[:, 0]
    s = a.sum(axis=1)
    if np.any(s <= 0):
        return -np.inf, None
    a = a / s[:, None]
    loglik = np.log(s)
    if keep:
        A[0] = a
    cur = a
    alive_idx = np.arange(n)
    for t in range(1, S):
        alive_idx = alive_idx[L.T[alive_idx] >= t]
        if alive_idx.size == 0:
            break
        a = cur[alive_idx] @ P
        if t % L.steps_per_visit == 0:
            j = t // L.steps_per_visit
            if j < E.shape[1]:
                a = a * E[alive_idx, j]
        s = a.sum(axis=1)
        if np.any(s <= 0):
            return -np.inf, None
        a = a / s[:, None]
        loglik[alive_idx] += np.log(s)
        cur[alive_idx] = a
        if keep:
            A[t, alive_idx] = a
    exitv = np.ones((3, K))
    exitv[0] = e[:, 0]
    exitv[1] = e[:, 1]
    fin = (cur * exitv[L.kind]).sum(axis=1)
    if np.any(fin <= 0):
        return -np.inf, None
    return float((loglik + np.log(fin)).sum()), (A if keep else cur)


def em(L, K, iters=200, tol=1e-6, seed=0):
    """Baum-Welch on the lattice with a free entry law (starting point for the direct maximisation)."""
    rng = np.random.default_rng(seed)
    y = L.Y[L.has]
    mu = np.quantile(y, np.linspace(0.2, 0.8, K)) + 0.1 * rng.standard_normal(K) * y.std()
    sigma = y.std() / 2
    beta = np.full(K, 1.0 / K)
    rate = 0.05 * EPS
    P = np.full((K, K), rate / (K - 1))
    np.fill_diagonal(P, 0.0)
    ev = max((L.kind == 0).sum() / (L.T + 1).sum(), 1e-6)
    dr = max((L.kind == 1).sum() / (L.T + 1).sum(), 1e-6)
    e = np.column_stack([ev * np.linspace(0.5, 2.0, K), dr * np.linspace(2.0, 0.5, K)])
    for i in range(K):
        P[i, i] = 1.0 - P[i].sum() - e[i].sum()
    n, S = L.n, L.nsteps
    prev = -np.inf
    ll = -np.inf
    for it in range(iters):
        E = emissions(L, mu, sigma)
        ll, A = forward(L, beta, P, e, E, keep=True)
        if not np.isfinite(ll):
            break
        exitv = np.ones((3, K))
        exitv[0] = e[:, 0]
        exitv[1] = e[:, 1]
        bvec = exitv[L.kind]
        gamma_last = A[L.T, np.arange(n)] * bvec
        gamma_last /= gamma_last.sum(axis=1, keepdims=True)
        exit_sum = np.zeros((K, 2))
        for k in range(2):
            exit_sum[:, k] += gamma_last[L.kind == k].sum(axis=0)
        xi_sum = np.zeros((K, K))
        mu_num = np.zeros(K)
        mu_den = np.zeros(K)
        var_num = 0.0
        B = bvec.copy()
        g_t = gamma_last.copy()
        beta_new = None
        for t in range(S - 1, -1, -1):
            cur = L.T == t
            if cur.any():
                B[cur] = bvec[cur]
                g_t[cur] = gamma_last[cur]
            idx = np.nonzero(L.T >= t)[0]
            if idx.size == 0:
                continue
            if t % L.steps_per_visit == 0:
                j = t // L.steps_per_visit
                if j < E.shape[1]:
                    sel = idx[L.has[idx, j]]
                    g = g_t[sel]
                    mu_num += (g * L.Y[sel, j][:, None]).sum(axis=0)
                    mu_den += g.sum(axis=0)
                    var_num += (g * (L.Y[sel, j][:, None] - mu[None, :]) ** 2).sum()
            if t == 0:
                beta_new = g_t[idx].sum(axis=0)
                break
            Bt = B[idx]
            if t % L.steps_per_visit == 0:
                j = t // L.steps_per_visit
                if j < E.shape[1]:
                    Bt = Bt * E[idx, j]
            a_prev = A[t - 1, idx]
            xi = a_prev[:, :, None] * P[None, :, :] * Bt[:, None, :]
            xi /= xi.sum(axis=(1, 2))[:, None, None]
            xi_sum += xi.sum(axis=0)
            b_prev = Bt @ P.T
            b_prev /= b_prev.sum(axis=1, keepdims=True)
            B[idx] = b_prev
            g_prev = a_prev * b_prev
            g_prev /= g_prev.sum(axis=1, keepdims=True)
            g_t[idx] = g_prev
        occ = xi_sum.sum(axis=1) + exit_sum.sum(axis=1)
        P = xi_sum / occ[:, None]
        e = exit_sum / occ[:, None]
        beta = beta_new / beta_new.sum()
        mu = mu_num / mu_den
        sigma = float(np.sqrt(var_num / mu_den.sum()))
        if it > 5 and abs(ll - prev) < tol * abs(ll):
            break
        prev = ll
    print(f"  EM K={K} seed={seed}: loglik {ll:.3f} after {it + 1} iterations ({time.time() - T0:.0f} s)",
          file=sys.stderr, flush=True)
    return ll, beta, P, e, mu, sigma


# ---------------------------------------------------------------- direct maximisation with the tied entry law
# ---------------------------------------------------------------- stated class (instruction.md), enforced by the parametrisation
A_FLOOR = 0.02            # every onset-law component at least 0.02
RATE_LO, RATE_HI = 0.004, 0.2     # direct transition rates per month
H_LO, H_HI = 0.002, 0.3           # progression hazards per month
D_LO, D_HI = 0.002, 0.1           # loss-to-follow-up hazards per month
S_LO, S_HI = 0.3, 1.5             # marker sd
SEP = 1.5                         # marker means of distinct states at least SEP * sigma apart


def _bounded(t, lo, hi):
    return lo + (hi - lo) / (1.0 + np.exp(-np.asarray(t, float)))


def _unbounded(x, lo, hi):
    p = np.clip((np.asarray(x, float) - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def unpack_cont(theta, K):
    """theta = [alpha logits (K-1)] [rate logits K(K-1)] [h logits K] [d logits K] [sigma logit] [mu_1] [log gaps (K-1)]
    -> alpha, Q, h, d, mu, sigma inside the stated class (states ordered by increasing marker mean)."""
    p = 0
    a = np.concatenate([[0.0], theta[p:p + K - 1]])
    p += K - 1
    a = np.exp(a - a.max())
    a /= a.sum()
    alpha = A_FLOOR + (1.0 - K * A_FLOOR) * a
    rates = _bounded(theta[p:p + K * (K - 1)], RATE_LO, RATE_HI)
    p += K * (K - 1)
    Q = np.zeros((K, K))
    c = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[c]
                c += 1
        Q[i, i] = -Q[i].sum()
    h = _bounded(theta[p:p + K], H_LO, H_HI)
    p += K
    d = _bounded(theta[p:p + K], D_LO, D_HI)
    p += K
    sigma = float(_bounded(theta[p], S_LO, S_HI))
    p += 1
    mu = np.empty(K)
    mu[0] = theta[p]
    p += 1
    for k in range(1, K):
        mu[k] = mu[k - 1] + SEP * sigma + np.exp(theta[p + k - 1])
    return alpha, Q, h, d, mu, sigma


def pack(alpha, Q, h, d, mu, sigma):
    """Inverse of unpack (states relabelled by increasing marker mean; values clipped into the stated class)."""
    alpha, Q, h, d, mu = map(lambda x: np.asarray(x, float), (alpha, Q, h, d, mu))
    K = len(h)
    o = np.argsort(mu)
    alpha, Q, h, d, mu = alpha[o], Q[np.ix_(o, o)], h[o], d[o], mu[o]
    a = np.clip((alpha - A_FLOOR) / (1.0 - K * A_FLOOR), 1e-6, None)
    out = [np.log(a[1:] / a[0]), _unbounded([Q[i, j] for i in range(K) for j in range(K) if i != j], RATE_LO, RATE_HI),
           _unbounded(h, H_LO, H_HI), _unbounded(d, D_LO, D_HI), [float(_unbounded(sigma, S_LO, S_HI))], [mu[0]],
           np.log(np.maximum(np.diff(mu) - SEP * float(np.clip(sigma, S_LO, S_HI)), 1e-3))]
    return np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in out])


def unpack(theta, K):
    """Continuous-time parameters inside the stated class -> alpha, Euler step matrix P (transient block), exit
    probabilities e (K, 2), mu, sigma, and the survival-only step matrix P_s."""
    alpha, Q, h, d, mu, sigma = unpack_cont(theta, K)
    P = Q * EPS
    e = np.column_stack([h * EPS, d * EPS])
    Ps = P.copy()
    for i in range(K):
        P[i, i] = 1.0 - (P[i].sum() - P[i, i]) - e[i].sum()
        Ps[i, i] = 1.0 - (Ps[i].sum() - Ps[i, i]) - e[i, 0]
    return alpha, P, e, mu, sigma, Ps


def objective(theta, L, K, Ecache):
    if not np.all(np.isfinite(theta)) or np.any(np.abs(theta) > 12.0):
        return 1e30
    a, P, e, mu, sigma, Ps = unpack(theta, K)
    if np.any(np.diag(P) <= 0) or np.any(np.diag(Ps) <= 0):
        return 1e30
    M = np.eye(K) - Ps
    try:
        occ = np.linalg.solve(M.T, a)                 # alpha (I - P_s)^{-1}: expected occupation steps per state
    except np.linalg.LinAlgError:
        return 1e30
    if np.any(occ <= 0):
        return 1e30
    m_steps = occ.sum()
    beta = occ / m_steps
    key = (tuple(np.round(mu, 12)), round(sigma, 12))
    if Ecache.get("key") != key:
        Ecache["key"], Ecache["E"] = key, emissions(L, mu, sigma)
    ll, _ = forward(L, beta, P, e, Ecache["E"])
    if not np.isfinite(ll):
        return 1e30
    m = m_steps * EPS                                   # mean incident progression time (months)
    poisson = L.n * np.log(L.rate * m) - L.rate * m
    return -(ll + poisson)


def theta_from_em(beta, P, e, mu, sigma, K):
    """Start for the direct maximisation: EM's rates/hazards/emissions (clipped into the stated class by pack) and the
    onset law obtained by inverting the discrete length-bias relation on EM's free entry law."""
    Ps = P.copy()
    np.fill_diagonal(Ps, np.diag(P) + e[:, 1])
    alpha = beta @ (np.eye(K) - Ps)
    alpha = np.maximum(alpha, 0.02)
    alpha /= alpha.sum()
    Q = P / EPS
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return pack(alpha, Q, e[:, 0] / EPS, e[:, 1] / EPS, mu, sigma)


def incident_quantiles(alpha, Ps, e, levels):
    """Exact lattice recursion of the incident progression-time law (survival-only chain, no dropout)."""
    a = alpha.copy()
    cdf = [0.0]
    while cdf[-1] < 0.995 and len(cdf) < 400_000:
        cdf.append(cdf[-1] + float(a @ e[:, 0]))
        a = a @ Ps
    cdf = np.array(cdf)
    t = np.arange(len(cdf)) * EPS
    out = []
    for p in levels:
        i = int(np.searchsorted(cdf, p))
        out.append(np.interp(p, cdf[i - 1:i + 1], t[i - 1:i + 1]))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    L = Lattice(*load(args.data_dir))
    best = None
    for K in (2, 3):
        cands = []
        for seed in range(2 if K == 2 else 3):
            cands.append(em(L, K, seed=seed))
        ll, beta, P, e, mu, sigma = max(cands, key=lambda r: r[0])
        x0 = theta_from_em(beta, P, e, mu, sigma, K)
        cache = {}
        res = minimize(objective, x0, args=(L, K, cache), method="L-BFGS-B",
                       options={"maxiter": 120, "maxfun": 4000, "ftol": 1e-11, "gtol": 1e-6})
        print(f"  direct K={K}: objective {res.fun:.3f} after {res.nfev} evaluations ({time.time() - T0:.0f} s)",
              file=sys.stderr, flush=True)
        if best is None or res.fun < best[0]:
            best = (res.fun, res.x, K)
    fun, x, K = best
    alpha, P, e, mu, sigma, Ps = unpack(x, K)
    q = incident_quantiles(alpha, Ps, e, LEVELS)
    print(json.dumps({"K": K, "objective": fun, "alpha": alpha.tolist(), "mu": mu.tolist(), "sigma": sigma,
                      "h": (e[:, 0] / EPS).tolist(), "d": (e[:, 1] / EPS).tolist(), "quantiles": q.tolist(),
                      "seconds": round(time.time() - T0)}), file=sys.stderr)
    with open(args.output, "w") as fh:
        json.dump({"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}, fh)


if __name__ == "__main__":
    main()
