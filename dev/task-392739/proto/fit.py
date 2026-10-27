"""Likelihood, reference fit and shortcut fits for the prototype (task 392739)."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import time
import numpy as np
from scipy.optimize import minimize
from core import stationary, entry_law, quantiles_inc


class Data:
    """exit times tau (n,), exit kind (0 event, 1 dropout, 2 censored), visits: (index array, visit index, y)."""
    def __init__(self, tau, kind, ids_visits, W, delta):
        self.tau = np.asarray(tau, float); self.kind = np.asarray(kind, int); self.n = len(tau)
        self.W, self.delta = float(W), float(delta)
        self.m = np.floor(self.tau / delta - 1e-12).astype(int) + 1     # visits at 0..(m-1) delta < tau
        self.m = np.minimum(self.m, int(np.ceil(W / delta)))
        self.Y = np.full((self.n, self.m.max()), np.nan)
        ids, vj, yv = ids_visits
        self.Y[ids, vj] = yv
        self.has = ~np.isnan(self.Y)
        self.last = self.tau - (self.m - 1) * delta                  # time from the last visit to exit


def unpack(theta, K, mode):
    """theta layout: [alpha logits (K-1)] [log Q offdiag K(K-1)] [log h K] [log d K] [mu K] [log sigma]
    mode 'free': the first K-1 entries are the free entry-law logits instead of alpha's."""
    p = 0
    a = np.concatenate([[0.0], theta[p:p + K - 1]]); p += K - 1
    a = np.exp(a - a.max()); a /= a.sum()
    rates = np.exp(theta[p:p + K * (K - 1)]); p += K * (K - 1)
    Q = np.zeros((K, K)); c = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[c]; c += 1
        Q[i, i] = -Q[i].sum()
    h = np.exp(theta[p:p + K]); p += K
    d = np.exp(theta[p:p + K]); p += K
    mu = theta[p:p + K]; p += K
    sigma = float(np.exp(theta[p]))
    return a, Q, h, d, mu, sigma


def negloglik(theta, D, K, mode="reference", static=False, ignore_dropout=False, no_marker=False):
    a, Q, h, d, mu, sigma = unpack(theta, K, mode)
    if static:
        Q = np.zeros((K, K))
    if ignore_dropout:
        d = np.zeros(K)
    if np.any(np.abs(theta) > 12):
        return 1e30
    if mode == "reference":
        try:
            beta = entry_law(a, Q, h) if not static else a
        except Exception:
            return 1e30
        if np.any(beta < 0):
            return 1e30
    else:                      # free entry law
        beta = a
    G = Q - np.diag(h + d)
    lam, V = np.linalg.eig(G)
    try:
        Vi = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        return 1e30
    Ed = ((V * np.exp(lam * D.delta)) @ Vi).real
    n = D.n
    if no_marker:
        A = np.tile(beta, (n, 1))
        logscale = np.zeros(n)
        for j in range(1, D.m.max()):
            sel = D.m > j
            A[sel] = A[sel] @ Ed
            s = A[sel].sum(axis=1); logscale[sel] += np.log(np.maximum(s, 1e-300)); A[sel] /= np.maximum(s, 1e-300)[:, None]
    else:
        phi0 = np.exp(-0.5 * ((D.Y[:, [0]] - mu[None, :]) / sigma) ** 2) / sigma / np.sqrt(2 * np.pi)
        A = beta[None, :] * phi0
        s = A.sum(axis=1); logscale = np.log(np.maximum(s, 1e-300)); A = A / np.maximum(s, 1e-300)[:, None]
        for j in range(1, D.m.max()):
            sel = D.has[:, j]
            phi = np.exp(-0.5 * ((D.Y[sel, j][:, None] - mu[None, :]) / sigma) ** 2) / sigma / np.sqrt(2 * np.pi)
            A[sel] = (A[sel] @ Ed) * phi
            s = A[sel].sum(axis=1); logscale[sel] += np.log(np.maximum(s, 1e-300)); A[sel] /= np.maximum(s, 1e-300)[:, None]
    v = np.ones((3, K)); v[0] = h; v[1] = d if not ignore_dropout else np.ones(K)
    AV = A @ V
    Es = np.exp(np.outer(D.last, lam))
    B = ((AV * Es) @ Vi).real
    like = np.einsum("nk,nk->n", B, v[D.kind])
    if np.any(like <= 0) or not np.all(np.isfinite(like)):
        return 1e30
    return -(np.log(like) + logscale).sum()


def lbfgs(fun, x0):
    return minimize(fun, x0, method="L-BFGS-B", options={"maxiter": 2000, "maxfun": 40000, "ftol": 1e-13, "gtol": 1e-7})


def starts(D, K, mode):
    """Moment-based starts: marker means from quantiles of all marker values, rates from the event/dropout counts."""
    y = D.Y[D.has]
    qs = np.quantile(y, np.linspace(0.2, 0.8, K))
    expo = D.tau.sum()
    h0 = max((D.kind == 0).sum() / expo, 1e-3); d0 = max((D.kind == 1).sum() / expo, 1e-3)
    out = []
    for spread in (0.5, 2.0, 1.0):
        for rate in (0.05, 0.2):
            th = np.concatenate([np.zeros(K - 1), np.full(K * (K - 1), np.log(rate)),
                                 np.log(h0 * np.linspace(spread, 1 / spread, K)), np.log(d0 * np.linspace(1 / spread, spread, K)),
                                 qs, [np.log(y.std() / 2)]])
            out.append(th)
    return out


def fit(D, K, mode="reference", polish=True, nstart=None, label="", **kw):
    best = None
    S = starts(D, K, mode)
    if nstart:
        S = S[:nstart]
    for x0 in S:
        t0 = time.time()
        res = lbfgs(lambda th: negloglik(th, D, K, mode, **kw), x0)
        if best is None or res.fun < best.fun:
            best = res
        print(f"  [{label} K={K} {mode}] start nll={res.fun:.2f} nfev={res.nfev} {time.time()-t0:.0f}s", flush=True)
    if polish:
        pol = minimize(lambda th: negloglik(th, D, K, mode, **kw), best.x, method="Powell",
                       options={"maxfev": 4000, "xtol": 1e-6, "ftol": 1e-10})
        if pol.fun < best.fun:
            best = pol
    return best


def predict(theta, K, mode, which, levels=(0.1, 0.5, 0.9), static=False):
    a, Q, h, d, mu, sigma = unpack(theta, K, mode)
    if static:
        Q = np.zeros((K, K))
    if which in ("alpha", "entry"):
        start = a
    else:
        start = stationary(Q)
    return quantiles_inc(levels, start, Q, h)
