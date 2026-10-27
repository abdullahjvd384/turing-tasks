"""Science controls of task 392739, computed once outside the verifier (their outputs are stored in answers.json by
make_answers.py and replayed in the verifier image by controls.py; docs/EVIDENCE_BUDGET.md rule 2).

python3 science_controls.py <method> --data-dir <DIR> --output <FILE>

Every method is a natural but incomplete treatment of the cohort; each omits one element of the crux (the
length-biased state mix at enrolment that ties the cohort to the onset law, the state dynamics, the state-dependent
loss to follow-up, or the marker information). Each method that has a start law of its own uses the cohort-size
benchmark consistently with its own reading of the cohort (the Poisson term with the mean progression time of that
start law); free_entry_stationary, marker_free and residual_weibull have no consistent way to use it and do not:
  stationary_entry        hidden Markov model with the entry law tied to the chain's stationary law (the cohort is
                          treated as a representative sample of the disease population); incident quantiles from the
                          stationary law
  free_entry_prevalent    hidden Markov model with a free entry law (standard HMM practice); the cohort's own entry
                          law is used as the onset law (the cohort is treated as incident)
  free_entry_stationary   free entry law for the fit; the chain's stationary law is used as the onset law
  static_classes          latent classes without switching (a static mixture: each individual keeps one state), free
                          class weights, class-specific hazards; incident quantiles from the fitted weights
  ignore_dropout          the reference model with loss to follow-up treated as non-informative censoring
  marker_free             the exit data alone (a phase-type law with a free entry law, no marker); incident
                          quantiles from the stationary law
  prevalent_ignore_dropout   two mistakes combined: free entry law used as the onset law, dropout treated as
                          non-informative censoring
  residual_weibull        a Weibull law fitted to the exit times (dropout treated as censoring), its quantiles taken
                          as the incident quantiles
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.linalg import expm, solve
from scipy.optimize import brentq, minimize

LEVELS = np.array([0.1, 0.5, 0.9])
EXIT_CODE = {"progression": 0, "dropout": 1, "censored": 2}


def stationary(Q):
    K = Q.shape[0]
    A = np.vstack([Q.T, np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def entry_law(alpha, Q, h):
    beta = solve((np.diag(h) - Q).T, alpha)
    return beta / beta.sum()


def mean_inc(alpha, Q, h):
    return float(alpha @ solve(np.diag(h) - Q, np.ones(len(h))))


def quantiles_inc(levels, alpha, Q, h):
    G = Q - np.diag(h)
    one = np.ones(len(h))
    out = []
    for p in levels:
        f = lambda t: (1.0 - float(alpha @ expm(G * t) @ one)) - p
        hi = 1.0
        while f(hi) < 0:
            hi *= 2.0
        out.append(brentq(f, 1e-9, hi, xtol=1e-13, rtol=1e-14, maxiter=1000))
    return np.array(out)


class Data:
    def __init__(self, tau, kind, ids, vj, yv, W, delta, rate):
        self.rate = float(rate)
        self.tau = np.asarray(tau, float)
        self.kind = np.asarray(kind, int)
        self.n = len(self.tau)
        self.W, self.delta = float(W), float(delta)
        nvis = int(np.ceil(self.W / self.delta - 1e-9))
        self.Y = np.full((self.n, nvis), np.nan)
        self.Y[ids, vj] = yv
        self.has = ~np.isnan(self.Y)
        self.m = self.has.sum(axis=1)
        self.last = self.tau - (self.m - 1) * self.delta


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
    return Data(tau, kind, ids, vj, mk[:, 2], W, delta, rate)


def unpack(theta, K):
    p = 0
    a = np.concatenate([[0.0], theta[p:p + K - 1]])
    p += K - 1
    a = np.exp(a - a.max())
    a /= a.sum()
    rates = np.exp(theta[p:p + K * (K - 1)])
    p += K * (K - 1)
    Q = np.zeros((K, K))
    c = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[c]
                c += 1
        Q[i, i] = -Q[i].sum()
    h = np.exp(theta[p:p + K])
    p += K
    d = np.exp(theta[p:p + K])
    p += K
    mu = theta[p:p + K]
    p += K
    sigma = float(np.exp(theta[p]))
    return a, Q, h, d, mu, sigma


def negloglik(theta, D, K, entry="tied", static=False, ignore_dropout=False, no_marker=False, benchmark=None):
    """entry: 'tied' (beta from alpha by the length-bias relation), 'free' (beta = the first K-1 logits),
    'stationary' (beta = stationary law of Q). benchmark: None (the cohort size is not used), or the start law whose
    mean progression time the method equates with (cohort size / onset rate): 'alpha' (the tied onset law), 'entry'
    (the free entry law), 'stationary'; the Poisson log-likelihood of the cohort size is then added."""
    if not np.all(np.isfinite(theta)) or np.any(np.abs(theta) > 12.0):
        return 1e30
    a, Q, h, d, mu, sigma = unpack(theta, K)
    if static:
        Q = np.zeros((K, K))
    if ignore_dropout:
        d = np.zeros(K)
    if entry == "tied":
        try:
            beta = entry_law(a, Q, h)
        except (np.linalg.LinAlgError, ValueError):
            return 1e30
        if np.any(beta < 0) or not np.all(np.isfinite(beta)):
            return 1e30
    elif entry == "stationary":
        beta = stationary(Q)
        if np.any(beta < 0):
            return 1e30
    else:
        beta = a
    G = Q - np.diag(h + d)
    try:
        lam, V = np.linalg.eig(G)
        Vi = np.linalg.inv(V)
    except np.linalg.LinAlgError:
        return 1e30
    Ed = ((V * np.exp(lam * D.delta)) @ Vi).real
    if np.max(np.abs(Ed - expm(G * D.delta))) > 1e-9:
        return 1e30
    if no_marker:
        A = np.tile(beta, (D.n, 1))
        logscale = np.zeros(D.n)
        for j in range(1, D.Y.shape[1]):
            sel = D.m > j
            if not sel.any():
                break
            A[sel] = A[sel] @ Ed
            s = A[sel].sum(axis=1)
            if np.any(s <= 0):
                return 1e30
            logscale[sel] += np.log(s)
            A[sel] /= s[:, None]
    else:
        c = 1.0 / (sigma * np.sqrt(2.0 * np.pi))
        phi = c * np.exp(-0.5 * ((D.Y[:, [0]] - mu[None, :]) / sigma) ** 2)
        A = beta[None, :] * phi
        s = A.sum(axis=1)
        if np.any(s <= 0):
            return 1e30
        logscale = np.log(s)
        A = A / s[:, None]
        for j in range(1, D.Y.shape[1]):
            sel = D.has[:, j]
            if not sel.any():
                break
            phi = c * np.exp(-0.5 * ((D.Y[sel, j][:, None] - mu[None, :]) / sigma) ** 2)
            A[sel] = (A[sel] @ Ed) * phi
            s = A[sel].sum(axis=1)
            if np.any(s <= 0):
                return 1e30
            logscale[sel] += np.log(s)
            A[sel] /= s[:, None]
    v = np.ones((3, K))
    v[0] = h
    v[1] = d if not ignore_dropout else np.ones(K)
    B = (((A @ V) * np.exp(np.outer(D.last, lam))) @ Vi).real
    like = np.einsum("nk,nk->n", B, v[D.kind])
    if np.any(like <= 0) or not np.all(np.isfinite(like)):
        return 1e30
    nll = -(np.log(like) + logscale).sum()
    if benchmark is not None:
        start = {"alpha": a, "entry": beta, "stationary": stationary(Q) if not static else beta}[benchmark]
        m = mean_inc(start, Q, h)
        if not np.isfinite(m) or m <= 0:
            return 1e30
        nll -= D.n * np.log(D.rate * m) - D.rate * m
    return nll


def starts(D, K):
    y = D.Y[D.has]
    qs = np.quantile(y, np.linspace(0.2, 0.8, K))
    expo = D.tau.sum()
    h0 = max((D.kind == 0).sum() / expo, 1e-3)
    d0 = max((D.kind == 1).sum() / expo, 1e-3)
    out = []
    for spread in (0.5, 2.0, 1.0):
        for rate in (0.05, 0.2):
            out.append(np.concatenate([np.zeros(K - 1), np.full(K * (K - 1), np.log(rate)),
                                       np.log(h0 * np.linspace(spread, 1 / spread, K)),
                                       np.log(d0 * np.linspace(1 / spread, spread, K)),
                                       qs, [np.log(max(y.std() / 2, 1e-3))]]))
    return out


def fit(D, K, **kw):
    """Two-start L-BFGS-B per K; K = 2 and 3 are fitted and the higher likelihood kept (the reference uses more
    starts and a Powell polish; a control only needs a good optimum of its own, wrong, model)."""
    best = None
    for x0 in starts(D, K)[::3]:                 # two moment-based starts per K (a control, not the reference)
        res = minimize(lambda th: negloglik(th, D, K, **kw), x0, method="L-BFGS-B",
                       options={"maxiter": 3000, "maxfun": 60000, "ftol": 1e-11, "gtol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    print(f"  fit K={K} {kw}: nll {best.fun:.3f}", file=sys.stderr, flush=True)
    return best


def fit_both(D, **kw):
    r2, r3 = fit(D, 2, **kw), fit(D, 3, **kw)
    return (r3, 3) if r3.fun <= r2.fun else (r2, 2)


def m_stationary_entry(d):
    D = load(d)
    r, K = fit_both(D, entry="stationary", benchmark="stationary")
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, stationary(Q), Q, h), {"K": K, "nll": r.fun}


def m_free_entry_prevalent(d):
    D = load(d)
    r, K = fit_both(D, entry="free", benchmark="entry")
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, a, Q, h), {"K": K, "nll": r.fun, "entry": a.tolist()}


def m_free_entry_stationary(d):
    D = load(d)
    r, K = fit_both(D, entry="free")
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, stationary(Q), Q, h), {"K": K, "nll": r.fun}


def m_static_classes(d):
    D = load(d)
    r, K = fit_both(D, entry="free", static=True, benchmark="entry")
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, a, np.zeros((K, K)), h), {"K": K, "nll": r.fun, "weights": a.tolist()}


def m_ignore_dropout(d):
    D = load(d)
    r, K = fit_both(D, entry="tied", ignore_dropout=True, benchmark="alpha")
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, a, Q, h), {"K": K, "nll": r.fun}


def m_marker_free(d):
    D = load(d)
    r, K = fit_both(D, entry="free", no_marker=True)
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, stationary(Q), Q, h), {"K": K, "nll": r.fun}


def m_prevalent_ignore_dropout(d):
    D = load(d)
    r, K = fit_both(D, entry="free", ignore_dropout=True, benchmark="entry")
    a, Q, h, dd, mu, s = unpack(r.x, K)
    return quantiles_inc(LEVELS, a, Q, h), {"K": K, "nll": r.fun}


def m_residual_weibull(d):
    D = load(d)
    ev = (D.kind == 0).astype(float)
    tau = np.maximum(D.tau, 1e-6)

    def nll(p):
        k, lam = np.exp(p)
        return -(ev * (np.log(k / lam) + (k - 1) * np.log(tau / lam)) - (tau / lam) ** k).sum()
    r = minimize(nll, [0.0, np.log(D.tau.mean() * 2)], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-9})
    k, lam = np.exp(r.x)
    return lam * (-np.log(1 - LEVELS)) ** (1 / k), {"shape": k, "scale": lam}


METHODS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("m_")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    q, info = METHODS[a.method](a.data_dir)
    q = np.maximum.accumulate(np.maximum(np.asarray(q, float), 1e-9))   # keep the output contract (increasing)
    if not (q[0] < q[1] < q[2]):
        q = np.array([q[0], q[0] * 1.000001, q[0] * 1.000002])
    print(json.dumps({"method": a.method, "quantiles": q.tolist(), "info": info}), file=sys.stderr)
    with open(a.output, "w") as fh:
        json.dump({"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}, fh)


if __name__ == "__main__":
    main()
