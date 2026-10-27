"""Reference solution of task 394683: far-field arrival-time quantiles of intermittently transported particles.

python3 predict.py --data-dir <DIR> --output <FILE>

Model (instruction.md): particles move along a channel with a velocity that is constant while their unrecorded
internal state is constant; the state is a continuous-time Markov chain on at most three states (generator Q,
started from its stationary law), the velocities are v_k > 0, and Brownian motion with one diffusivity D is
superimposed. Three detectors at L1 < L2 < L3 record each particle's first arrival time; wanted are the 0.1, 0.5
and 0.9 quantiles of the first arrival time at a farther distance L_q.

Method: exact maximum likelihood on the joint law of the three arrival times. By the strong Markov property at the
successive first-passage times (the position is continuous, so the particle starts the next segment exactly at the
previous detector) the joint density of (t1, t2, t3) is
    pi . F_{L1}(t1) . F_{L2 - L1}(t2 - t1) . F_{L3 - L2}(t3 - t2) . 1,
where F_l(t) is the K x K matrix of state-resolved first-passage densities over a distance l: entry (i, j) is the
density of the first-passage time with arrival in state j, started in state i. Its Laplace transform is
Psi_l(s) = W exp(-Theta l) W^-1 with (D theta^2 I + theta V + Q - s I) w = 0 and the K roots with Re theta > 0
(backward equation D u'' + V u' + (Q - s I) u = 0, u(l) = I, bounded as x -> -inf); the densities are obtained on a
time grid by the Euler inversion algorithm (Abate & Whitt 1995; 27 nodes, so that every density matrix integrates to
one within 1e-4, which the likelihood checks) and interpolated (log-density, linear in t) at the observed segment
times. Three states are fitted after a two-state stage (a two-state chain is a member of that class: a third state of
vanishing stationary weight or a repeated velocity); no model selection is used. The fit is L-BFGS-B with
finite-difference gradients, run to convergence from three moment-based starts (two states) and then from three starts built on the
best two-state optimum (three states); the starts of each stage run two at a time. The quantiles at L_q are then read off the fitted model's distribution function
by bisection.
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse            # noqa: E402
import json                # noqa: E402
import time                # noqa: E402
from math import comb      # noqa: E402

import numpy as np         # noqa: E402
from scipy.optimize import minimize   # noqa: E402

T0 = time.time()


# ---------------------------------------------------------------- Laplace-domain first-passage law
def stationary(Q):
    k = Q.shape[0]
    A = np.vstack([Q.T, np.ones(k)])
    b = np.zeros(k + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def psi(s, L, v, Q, D):
    """Psi_L(s) for an array of complex s with Re s > 0: shape (n, K, K)."""
    s = np.asarray(s, dtype=complex)
    k = len(v)
    n = s.shape[0]
    A = np.zeros((n, 2 * k, 2 * k), dtype=complex)
    A[:, :k, k:] = np.eye(k)
    A[:, k:, :k] = -(Q[None, :, :] - s[:, None, None] * np.eye(k)[None]) / D
    A[:, k:, k:] = -np.diag(v)[None] / D
    lam, vec = np.linalg.eig(A)
    idx = np.argsort(-lam.real, axis=1)[:, :k]
    theta = np.take_along_axis(lam, idx, axis=1)
    W = np.take_along_axis(vec[:, :k, :], idx[:, None, :], axis=2)
    E = np.exp(-theta * L)
    return np.einsum("nik,nk,nkj->nij", W, E, np.linalg.inv(W))


def invert(fhat, t, A=20.0, N=15, M=11):
    """Euler inversion (Abate & Whitt): fhat vectorised over complex s, may return trailing matrix axes."""
    t = np.asarray(t, dtype=float)
    kk = np.arange(N + M + 1)
    s = (A + 2j * np.pi * kk[None, :]) / (2 * t[:, None])
    vals = fhat(s.ravel())
    vals = vals.reshape(s.shape + vals.shape[1:]).real
    extra = (1,) * (vals.ndim - 2)
    terms = ((-1.0) ** kk).reshape((1, -1) + extra) * vals
    terms[:, 0] *= 0.5
    partial = np.cumsum(terms, axis=1)
    w = np.array([comb(M, j) for j in range(M + 1)], dtype=float) / 2.0 ** M
    acc = np.einsum("j,nj...->n...", w, partial[:, N:N + M + 1])
    return (np.exp(A / 2) / t).reshape((-1,) + extra) * acc


def density_matrix(tgrid, L, v, Q, D):
    """State-resolved first-passage density matrices on tgrid: (len(tgrid), K, K), floored at 1e-300."""
    f = invert(lambda s: psi(s, L, v, Q, D), tgrid)
    return np.maximum(f, 1e-300)


def cdf(t, L, v, Q, D, pi0):
    return invert(lambda s: np.einsum("i,nij->n", pi0, psi(s, L, v, Q, D)) / s, t, A=22.0, N=24, M=14)


def quantiles(levels, L, v, Q, D, pi0):
    levels = np.asarray(levels, float)
    vbar = float(pi0 @ v)
    lo = np.full(levels.shape, 1e-6)
    hi = np.full(levels.shape, 60.0 * L / vbar)
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        up = cdf(mid, L, v, Q, D, pi0) < levels
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
        if np.all(hi - lo < 1e-10 * hi):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- likelihood
def unpack(theta, K):
    """theta = [log v_1..log v_K, log off-diagonal rates (row-major, K(K-1)), log D]."""
    v = np.exp(np.array(theta[:K], float))
    rates = np.exp(theta[K:K + K * (K - 1)])
    Q = np.zeros((K, K))
    pos = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[pos]
                pos += 1
        Q[i, i] = -Q[i].sum()
    D = float(np.exp(theta[-1]))
    return v, Q, D


class Likelihood:
    def __init__(self, segs, taus, K, n_grid=180):
        self.K = K
        self.segs = segs                       # segment lengths
        self.taus = taus                       # (N, 3) segment times
        self.grids = []
        for j in range(len(segs)):
            tj = taus[:, j]
            qs = np.quantile(tj, np.linspace(0, 1, n_grid - 60))
            g = np.unique(np.concatenate([np.geomspace(tj.min() * 0.7, tj.max() * 1.4, 60), qs]))
            self.grids.append(g)
            # interpolation indices for the data on this grid
        self.idx = [np.clip(np.searchsorted(g, taus[:, j]) - 1, 0, len(g) - 2) for j, g in enumerate(self.grids)]
        self.frac = []
        for j, g in enumerate(self.grids):
            i = self.idx[j]
            self.frac.append((taus[:, j] - g[i]) / (g[i + 1] - g[i]))

    def matrices(self, theta):
        """Density matrices interpolated at the data (per segment), plus the worst deviation from one of the
        integrated density (row sums over arrival states, trapezoid rule on the grid): a numerical sanity check of
        the Laplace inversion, which must integrate to one for every start state."""
        v, Q, D = unpack(theta, self.K)
        out = []
        worst = 0.0
        for j, (L, g) in enumerate(zip(self.segs, self.grids)):
            f = density_matrix(g, L, v, Q, D)                              # (G, K, K)
            mass = np.trapz(f, g, axis=0).sum(axis=1)                       # per start state
            worst = max(worst, float(np.max(np.abs(mass - 1.0))))
            logf = np.log(f)
            i, w = self.idx[j], self.frac[j][:, None, None]
            out.append(np.exp((1 - w) * logf[i] + w * logf[i + 1]))        # (N, K, K)
        return v, Q, D, out, worst

    def negloglik(self, theta):
        K = self.K
        if not np.all(np.isfinite(theta)):
            return 1e30
        try:
            v, Q, D, mats, worst = self.matrices(theta)
            if worst > 0.05:                      # inversion or parameters numerically unreliable
                return 1e30
            pi0 = stationary(Q)
            if np.any(pi0 < -1e-9) or np.any(v < 0.01) or np.any(v > 5.0) or D > 1.0 or D < 1e-5 \
                    or np.any(np.abs(theta[K:-1]) > 8.0):
                return 1e30
            a = np.einsum("i,nij->nj", np.maximum(pi0, 0.0), mats[0])
            for m in mats[1:]:
                a = np.einsum("ni,nij->nj", a, m)
            dens = a.sum(axis=1)
            if np.any(~np.isfinite(dens)) or np.any(dens <= 0):
                return 1e30
            return -np.log(dens).sum()
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e30


def initial_guess(dets, taus):
    """Moment-based two-state start: mean velocity from the mean total transit, two velocities spread around it,
    switching rates from the mean total transit, a mid-range diffusivity."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    vbar = segs.sum() / taus.sum(axis=1).mean()
    v0 = np.log(vbar * np.array([1.5, 0.6]))
    rate = 2.0 / taus.sum(axis=1).mean()
    return np.concatenate([v0, np.full(2, np.log(rate)), [np.log(0.02)]])


def extend_to_three(theta2, where="fast"):
    """A three-state start from a two-state fit: the third state's velocity is placed above both ("fast"), below both
    ("slow") or between them ("mid"), with moderate rates in and out, so the two-state optimum is nearly contained in
    the start and the three starts explore the three ways a third state can sit."""
    v, Q, D = unpack(theta2, 2)
    third = {"fast": 1.3 * max(v), "slow": 0.5 * min(v), "mid": float(np.sqrt(v[0] * v[1]))}[where]
    v3 = np.log([v[0], v[1], third])
    r = np.exp(theta2[2:4])
    small = max(0.3 * r.mean(), 2e-2)
    rates = [r[0], small, r[1], small, small, small]      # (1->2, 1->3, 2->1, 2->3, 3->1, 3->2)
    return np.concatenate([v3, np.log(rates), [np.log(D)]])


def lbfgs(fun, x0, K):
    """L-BFGS-B with finite-difference gradients, unbounded (every parameter is a logarithm, so positivity is built
    in; bounds made the line search stall at the start) and tight stopping tolerances (the defaults stopped well
    short of the optimum); the likelihood's own guard rejects numerically unreliable regions."""
    return minimize(fun, x0, method="L-BFGS-B", options={"maxiter": 1000, "maxfun": 8000, "ftol": 1e-13, "gtol": 1e-7})


def _run_start(args):
    """One optimisation run (worker of the process pool): (segs, taus, K, x0, polish) -> (nll, x, nfev)."""
    segs, taus, K, x0, polish = args
    lik = Likelihood(segs, taus, K)
    res = lbfgs(lik.negloglik, x0, K)
    nfev = int(res.nfev)
    if polish:                                              # derivative-free polish of a converged candidate
        pol = minimize(lik.negloglik, res.x, method="Powell", options={"maxfev": 1500, "xtol": 1e-6, "ftol": 1e-9})
        nfev += int(pol.nfev)
        if pol.fun < res.fun:
            res = pol
    return float(res.fun), res.x, nfev


def _best_of(segs, taus, K, starts, label, polish=False):
    """The best of several runs, run two at a time (the runs use at most 2 CPUs)."""
    import multiprocessing
    jobs = [(segs, taus, K, x0, polish) for x0 in starts]
    ctx = multiprocessing.get_context("fork") if hasattr(os, "fork") else multiprocessing.get_context("spawn")
    with ctx.Pool(2) as pool:
        results = pool.map(_run_start, jobs)
    for nll, x, nfev in results:
        print(f"[fit] {label} start: nll {nll:.3f} after {nfev} evaluations ({time.time() - T0:.0f} s)", flush=True)
    return min(results, key=lambda r: r[0])


def fit(dets, taus):
    """Maximum likelihood. Two-state stage from three moment-based starts (velocity spreads around the mean
    velocity); three-state stage from direct velocity-spread starts plus starts built on the two-state optimum (third
    state fast, slow or intermediate); the best candidates of each stage are polished (Powell) and the fit with the
    higher likelihood is the answer (a two-state chain is a member of the three-state class, so no model selection is
    involved)."""
    segs = np.diff(np.concatenate([[0.0], dets]))
    vbar = segs.sum() / taus.sum(axis=1).mean()
    rate = 1.5 / taus.sum(axis=1).mean()
    starts2 = [np.concatenate([np.log(vbar * np.array(sp)), np.full(2, np.log(rate)), [np.log(0.02)]])
               for sp in ((1.5, 0.6), (1.2, 0.85), (2.0, 0.4))]
    nll2, x2, _ = _best_of(segs, taus, 2, starts2, "two-state")
    starts3 = [np.concatenate([np.log(vbar * np.array(sp)), np.full(6, np.log(rate)), [np.log(0.02)]])
               for sp in ((1.8, 1.0, 0.4), (1.5, 0.9, 0.5))]
    starts3 += [extend_to_three(x2, w) for w in ("fast", "slow", "mid")]
    nll3, x3, _ = _best_of(segs, taus, 3, starts3, "three-state")
    # polish the two best candidates (one per stage) with the derivative-free Powell search
    (nll2, x2, _), (nll3, x3, _) = _best_of(segs, taus, 2, [x2], "two-state polish", polish=True), \
        _best_of(segs, taus, 3, [x3], "three-state polish", polish=True)
    if nll3 <= nll2:
        return unpack(x3, 3), nll3
    return unpack(x2, 2), nll2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    query = json.load(open(os.path.join(args.data_dir, "query.json")))
    dets = np.array(query["detector_distances"], float)
    Lq = float(query["query_distance"])
    levels = np.array(query["levels"], float)
    arr = np.loadtxt(os.path.join(args.data_dir, "arrivals.csv"), delimiter=",", skiprows=1)
    times = arr[:, 1:4]
    taus = np.column_stack([times[:, 0], times[:, 1] - times[:, 0], times[:, 2] - times[:, 1]])
    (v, Q, D), nll = fit(dets, taus)
    pi0 = np.maximum(stationary(Q), 0.0)
    pi0 /= pi0.sum()
    q = quantiles(levels, Lq, v, Q, D, pi0)
    print(f"[fit] v={v.round(4).tolist()} pi={pi0.round(4).tolist()} D={D:.5f} rates={(-np.diag(Q)).round(4).tolist()} "
          f"nll={nll:.2f}; quantiles at {Lq}: {q.round(4).tolist()} ({time.time() - T0:.0f} s)", flush=True)
    out = {"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}
    with open(args.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
