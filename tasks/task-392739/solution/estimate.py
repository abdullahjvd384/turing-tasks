"""Reference solution of task 392739: incident progression-time quantiles from a prevalent cohort.

python3 predict.py --data-dir <DIR> --output <FILE>

Model (instruction.md): an unrecorded disease state follows a continuous-time Markov chain (generator Q, at most
three states); while the state is k the progression hazard is h_k. Onsets form a stationary Poisson stream; the
state at onset has a fixed law alpha that is not given. The cohort was enrolled on one screening date among the
progression-free individuals (onset dates unknown), so the state at enrolment is length-biased: its law is
    beta = alpha (Lambda - Q)^{-1} / normalisation,   Lambda = diag(h)
(expected state-resolved occupation time from onset), and the cohort size is Poisson with mean (onset rate) x (mean incident
progression time), the prevalence = incidence x duration relation. After enrolment: progression hazard h_k, loss to follow-up
hazard d_k (state dependent), administrative censoring at the window W; the marker at the visits 0, delta, ... is
Gaussian around a state-specific mean mu_k with a common standard deviation sigma.

Method: exact maximum likelihood of the joint law of each individual's marker series and exit (time and type) with
the entry law tied to the onset law through the length-bias relation, so that alpha is a parameter of the
likelihood. Per individual the likelihood is
    beta D(y_0) E(delta) D(y_1) ... E(delta) D(y_{m-1}) E(tau - (m-1) delta) v,
with E(s) = exp((Q - diag(h + d)) s) (eigendecomposition, checked against scipy's expm on every evaluation),
D(y) = diag of the marker densities and v = h (progression), d (loss to follow-up) or 1 (censored at W); the Poisson
log-likelihood of the cohort size given the onset rate and alpha (Lambda - Q)^{-1} 1 is added.
The parametrisation keeps every fit inside the stated class (rates, hazards and noise sd in their
intervals, onset-law components above the floor, marker means at least 1.5 sigma apart): without it a three-state fit
of a two-state truth splits a state into two with nearly equal marker means and an out-of-range hazard and moves the
0.1 quantile by 6-10 %. Two-state and three-state chains are fitted (a two-state chain is approximated inside the
three-state class by a third state at the floors, so the higher likelihood is kept without model selection) by L-BFGS-B with finite-difference gradients to tight stopping
tolerances (at most 400 iterations per start: on a two-state truth the three-state likelihood is flat along the
unidentified third state and would otherwise run for hours without changing the fit) from four moment-based starts
(two states) and two moment-based plus three two-state-derived starts (three states), two starts at a time on the
two CPUs; the best candidate of each stage is polished by Powell's method. The scored quantiles are
those of S_inc(t) = alpha exp((Q - Lambda) t) 1 (matrix exponential, root finding) at the fitted parameters.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse            # noqa: E402
import json                # noqa: E402
import time                # noqa: E402

import numpy as np         # noqa: E402
from scipy.linalg import expm, solve   # noqa: E402
from scipy.optimize import brentq, minimize   # noqa: E402

T0 = time.time()
EXIT_CODE = {"progression": 0, "dropout": 1, "censored": 2}


# ---------------------------------------------------------------- exact laws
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


def surv_inc(t, alpha, Q, h):
    return float(alpha @ expm((Q - np.diag(h)) * t) @ np.ones(len(h)))


def quantiles_inc(levels, alpha, Q, h):
    out = []
    for p in levels:
        f = lambda t: (1.0 - surv_inc(t, alpha, Q, h)) - p
        hi = 1.0
        while f(hi) < 0:
            hi *= 2.0
        out.append(brentq(f, 1e-9, hi, xtol=1e-13, rtol=1e-14, maxiter=1000))
    return np.array(out)


# ---------------------------------------------------------------- data
class Data:
    def __init__(self, tau, kind, ids, vj, yv, W, delta, rate):
        self.rate = float(rate)                                        # onset rate (per month)
        self.tau = np.asarray(tau, float)
        self.kind = np.asarray(kind, int)
        self.n = len(self.tau)
        self.W, self.delta = float(W), float(delta)
        nvis = int(np.ceil(self.W / self.delta - 1e-9))
        self.Y = np.full((self.n, nvis), np.nan)
        self.Y[ids, vj] = yv
        self.has = ~np.isnan(self.Y)
        self.m = self.has.sum(axis=1)                                  # visits per individual
        self.last = self.tau - (self.m - 1) * self.delta               # last visit -> exit


def load(d):
    design = json.load(open(os.path.join(d, "design.json")))
    W, delta, levels = float(design["follow_up_window"]), float(design["visit_interval"]), design["levels"]
    rate = float(design["onset_rate"])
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
    return Data(tau, kind, ids, vj, mk[:, 2], W, delta, rate), np.array(levels, float)


# ---------------------------------------------------------------- likelihood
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


def unpack(theta, K):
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


class Likelihood:
    def __init__(self, D, K):
        self.D, self.K = D, K

    def negloglik(self, theta):
        D, K = self.D, self.K
        if not np.all(np.isfinite(theta)) or np.any(np.abs(theta) > 12.0):
            return 1e30
        alpha, Q, h, d, mu, sigma = unpack(theta, K)           # inside the stated class by construction
        try:
            beta = entry_law(alpha, Q, h)
        except (np.linalg.LinAlgError, ValueError):
            return 1e30
        if np.any(beta < 0) or not np.all(np.isfinite(beta)):
            return 1e30
        G = Q - np.diag(h + d)
        try:
            lam, V = np.linalg.eig(G)
            Vi = np.linalg.inv(V)
        except np.linalg.LinAlgError:
            return 1e30
        Ed = ((V * np.exp(lam * D.delta)) @ Vi).real
        # numerical sanity of the eigendecomposition: it must reproduce the matrix exponential
        if np.max(np.abs(Ed - expm(G * D.delta))) > 1e-9 or np.any(Ed < -1e-12):
            return 1e30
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
        v[1] = d
        B = (((A @ V) * np.exp(np.outer(D.last, lam))) @ Vi).real      # A E(last)
        like = np.einsum("nk,nk->n", B, v[D.kind])
        if np.any(like <= 0) or not np.all(np.isfinite(like)):
            return 1e30
        # the cohort size is Poisson with mean (onset rate) x (mean incident progression time): the
        # prevalence = incidence x duration relation of a stationary onset stream
        m = mean_inc(alpha, Q, h)
        if not np.isfinite(m) or m <= 0:
            return 1e30
        poisson = D.n * np.log(D.rate * m) - D.rate * m
        return -(np.log(like) + logscale).sum() - poisson


# ---------------------------------------------------------------- optimisation
def starts(D, K):
    """Moment-based starts: marker means at quantiles of all marker values (spread to the stated separation),
    hazards from the exit counts with two spreads, two switching rates."""
    y = D.Y[D.has]
    qs = np.quantile(y, np.linspace(0.2, 0.8, K))
    expo = D.tau.sum()
    h0 = max((D.kind == 0).sum() / expo, 1e-3)
    d0 = max((D.kind == 1).sum() / expo, 1e-3)
    sigma0 = max(y.std() / 2, 0.35)
    out = []
    for spread in (2.0, 1.0):
        for rate in (0.03, 0.1):
            Q = np.full((K, K), rate)
            np.fill_diagonal(Q, -rate * (K - 1))
            out.append(pack(np.full(K, 1.0 / K), Q, h0 * np.linspace(spread, 1 / spread, K),
                            d0 * np.linspace(1 / spread, spread, K), qs, sigma0))
    return out


def extend_to_three(theta2, where):
    """Three-state start from a two-state optimum: the third state's marker mean below, between or above the two
    (at least the stated separation away), with moderate rates in and out and intermediate hazards."""
    alpha, Q, h, d, mu, sigma = unpack(theta2, 2)
    lo, hi = mu
    third = {"below": lo - 2.0 * sigma, "between": 0.5 * (lo + hi), "above": hi + 2.0 * sigma}[where]
    r = [Q[0, 1], Q[1, 0]]
    small = max(0.3 * float(np.mean(r)), 0.01)
    Q3 = np.array([[0.0, r[0], small], [r[1], 0.0, small], [small, small, 0.0]])
    np.fill_diagonal(Q3, -Q3.sum(axis=1))
    a3 = np.array([alpha[0], alpha[1], 0.1])
    a3 /= a3.sum()
    return pack(a3, Q3, [h[0], h[1], np.sqrt(h[0] * h[1])], [d[0], d[1], np.sqrt(d[0] * d[1])], [mu[0], mu[1], third], sigma)


def _run_start(args):
    D, K, x0, polish = args
    lik = Likelihood(D, K)
    res = minimize(lik.negloglik, x0, method="L-BFGS-B",
                   options={"maxiter": 400, "maxfun": 12000, "ftol": 1e-12, "gtol": 1e-7})
    nfev = int(res.nfev)
    if polish:
        pol = minimize(lik.negloglik, res.x, method="Powell", options={"maxfev": 6000, "xtol": 1e-7, "ftol": 1e-11})
        nfev += int(pol.nfev)
        if pol.fun < res.fun:
            res = pol
    return float(res.fun), res.x, nfev


def _best_of(D, K, S, label, polish=False):
    import multiprocessing
    jobs = [(D, K, x0, polish) for x0 in S]
    ctx = multiprocessing.get_context("fork") if hasattr(os, "fork") else multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        results = pool.map(_run_start, jobs)
    for nll, x, nfev in results:
        print(f"[fit] {label}: nll {nll:.3f} after {nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    return min(results, key=lambda r: r[0])


def fit(D):
    nll2, x2, _ = _best_of(D, 2, starts(D, 2)[:4], "two-state start")
    S3 = starts(D, 3)[:2] + [extend_to_three(x2, w) for w in ("below", "between", "above")]
    nll3, x3, _ = _best_of(D, 3, S3, "three-state start")
    nll2, x2, _ = _best_of(D, 2, [x2], "two-state polish", polish=True)
    nll3, x3, _ = _best_of(D, 3, [x3], "three-state polish", polish=True)
    if nll3 <= nll2:
        return unpack(x3, 3), nll3, 3
    return unpack(x2, 2), nll2, 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    D, levels = load(args.data_dir)
    (alpha, Q, h, d, mu, sigma), nll, K = fit(D)
    q = quantiles_inc(levels, alpha, Q, h)
    print(f"[fit] K={K} alpha={alpha.round(4).tolist()} h={h.round(5).tolist()} d={d.round(5).tolist()} "
          f"mu={mu.round(3).tolist()} sigma={sigma:.4f} rates={(-np.diag(Q)).round(4).tolist()} nll={nll:.2f}; "
          f"quantiles {q.round(4).tolist()} ({time.time() - T0:.0f} s)", flush=True)
    out = {"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}
    with open(args.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
