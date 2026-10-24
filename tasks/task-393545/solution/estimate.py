"""Reference estimator: long-run replacement-rate changes of permanent tyre trade-in schemes from a fleet log.

Model (as stated in the instruction): monthly keep/replace decisions of forward-looking operators with logit shocks,
a common unknown keep cost c (non-decreasing in wear, zero at 8.0 mm), van-specific replacement costs R_i of
unspecified distribution on [300, 1500] EUR, unknown shock scale sigma and discount factor beta in [0.90, 0.995],
and one announced temporary trade-in programme.

Method (full-solution maximum likelihood, exact gradients):
  1. wear law g: maximum likelihood from the observed monthly tread losses (a loss reaching 1.6 mm is censored);
  2. the replacement costs: a fixed grid of 32 values on [300, 1500] (log-spaced, 5 % apart) with free weights (a discrete
     NPMLE of the mixing law), keep cost: monotone piecewise-linear in wear (16 slopes), sigma, beta;
  3. per grid value the stationary dynamic programme is solved by Newton iterations; the announced months by
     backward induction from the post-programme stationary values; the first month's tread enters through the
     stationary distribution of the no-bonus policy of each grid value (the fleet is in steady state at month 1);
  4. the likelihood of every van (mixture over the grid) is maximised by L-BFGS with the exact gradient
     (derivatives of the Newton fixed point, of the backward recursion and of the stationary distributions);
     two starts run in parallel processes (2 CPUs), the better optimum is kept;
  5. for each permanent scheme: per grid value the stationary programme with the scheme's bonus, the stationary
     distribution and long-run replacement rate; the fleet rate is the average over the dataset's vans of their
     posterior-expected rate.
"""
import argparse
import json
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")          # one BLAS thread per process: the two starts run in parallel
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor      # noqa: E402

import numpy as np                                      # noqa: E402
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

X = 33                                   # tread 8.0, 7.8, ..., 1.6 mm
TREAD = 8.0 - 0.2 * np.arange(X)
J = 6                                    # monthly loss 0.0 .. 1.0 mm in 0.2 mm steps
BLO, BHI = 0.90, 0.995
RGRID = np.exp(np.linspace(np.log(300.0), np.log(1500.0), 32))


def read(data_dir):
    raw = np.loadtxt(os.path.join(data_dir, "log.csv"), delimiter=",", skiprows=1)
    van = raw[:, 0].astype(int)
    month = raw[:, 1].astype(int)
    vans = np.unique(van)
    N, T = len(vans), month.max()
    pos = np.searchsorted(vans, van)
    x = np.full((N, T), -1, np.int64)
    d = np.full((N, T), -1, np.int64)
    x[pos, month - 1] = np.rint((8.0 - raw[:, 2]) / 0.2).astype(int)
    d[pos, month - 1] = raw[:, 3].astype(int)
    assert (x >= 0).all() and (d >= 0).all(), "every van must have a record in every month"
    with open(os.path.join(data_dir, "programme.json")) as fh:
        prog = json.load(fh)
    with open(os.path.join(data_dir, "schemes.json")) as fh:
        schemes = json.load(fh)
    return x, d, prog, schemes


def wear_law(x, d):
    """MLE of the monthly loss law; a month ending at 1.6 mm only says loss >= (floor - start)"""
    base = np.where(d[:, :-1] == 1, 0, x[:, :-1]).ravel()
    nxt = x[:, 1:].ravel()
    inc = nxt - base
    cens = nxt == X - 1
    exact = np.bincount(inc[~cens], minlength=J)[:J].astype(float)
    lo = np.bincount(np.minimum(inc[cens], J - 1), minlength=J)[:J].astype(float)   # loss >= lo
    g = np.full(J, 1.0 / J)
    for _ in range(500):
        tail = np.cumsum(g[::-1])[::-1]                      # P(loss >= m)
        alloc = np.zeros(J)
        for m in range(J):
            if lo[m] > 0:
                alloc[m:] += lo[m] * g[m:] / tail[m]
        g_new = (exact + alloc) / (exact.sum() + lo.sum())
        if np.abs(g_new - g).max() < 1e-12:
            g = g_new
            break
        g = g_new
    return g


def keep_trans(g):
    F = np.zeros((X, X))
    for x in range(X):
        for j, pj in enumerate(g):
            F[x, min(x + j, X - 1)] += pj
    return F


def bonus_vec(amount, max_tread):
    return float(amount) * (TREAD <= max_tread + 1e-9)


class Model:
    """parameters th = [beta logit, log sigma, log slopes (16), weight logits (31)]"""

    def __init__(self, F):
        self.F = F
        self.B = np.tile(F[0], (X, 1))
        knots = np.r_[np.arange(0, X - 1, 2), X - 2]
        self.J = len(knots) - 1
        self.M = np.array([[np.clip(min(x, X - 2) - knots[j], 0, knots[j + 1] - knots[j]) for j in range(self.J)]
                           for x in range(X)], float)
        self.R = RGRID
        self.K = len(RGRID)
        self.nstruct = 2 + self.J
        self.ntheta = self.nstruct + self.K - 1
        self.isig, self.ic = 1, slice(2, 2 + self.J)

    def unpack(self, th):
        s = expit(th[0])
        beta, dbeta = BLO + (BHI - BLO) * s, (BHI - BLO) * s * (1 - s)
        sig = np.exp(th[1])
        slopes = np.exp(th[self.ic])
        a = np.r_[0.0, th[self.nstruct:]]
        return beta, dbeta, sig, slopes, self.M @ slopes, np.exp(a - logsumexp(a))

    def flows(self, sig, slopes, c, bvec):
        u0 = -c / sig
        u1 = -(self.R[:, None] - bvec[None, :]) / sig
        du0 = np.zeros((X, self.nstruct))
        du1 = np.zeros((self.K, X, self.nstruct))
        du0[:, 1] = -u0
        du1[:, :, 1] = -u1
        du0[:, self.ic] = -self.M * slopes[None, :] / sig
        return u0, u1, du0, du1

    def step(self, V, dV, u0, u1, du0, du1, beta, dbeta):
        """one Bellman step with derivatives (V, dV: next month's values)"""
        EV = V @ self.F.T
        dEV = np.matmul(self.F, dV)
        v0 = u0[None, :] + beta * EV
        v1 = u1 + beta * EV[:, :1]
        v0[:, -1] = -np.inf
        m = np.maximum(v0, v1)
        Vt = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
        p = np.exp(v1 - Vt)
        dv0 = du0[None] + beta * dEV
        dv1 = du1 + beta * dEV[:, :1, :]
        dv0[:, :, 0] += dbeta * EV
        dv1[:, :, 0] += dbeta * EV[:, :1]
        dv0[:, -1, :] = 0.0
        return Vt, (1 - p)[:, :, None] * dv0 + p[:, :, None] * dv1, p, (p * (1 - p))[:, :, None] * (dv1 - dv0)

    def stationary(self, th, bvec=None, V=None, grad=True):
        beta, dbeta, sig, slopes, c, w = self.unpack(th)
        bvec = np.zeros(X) if bvec is None else bvec
        u0, u1, du0, du1 = self.flows(sig, slopes, c, bvec)
        V = np.zeros((self.K, X)) if V is None else V.copy()
        F, B, I = self.F, self.B, np.eye(X)
        for _ in range(100):
            EV = V @ F.T
            v0 = u0[None, :] + beta * EV
            v1 = u1 + beta * EV[:, :1]
            v0[:, -1] = -np.inf
            m = np.maximum(v0, v1)
            TV = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
            p = np.exp(v1 - TV)
            if np.abs(TV - V).max() < 1e-11 * (1.0 + np.abs(TV).max()):
                V = TV
                break
            Pm = F[None] + p[:, :, None] * (B - F)[None]
            V = V - np.linalg.solve(I[None] - beta * Pm, (V - TV)[:, :, None])[:, :, 0]
        EV = V @ F.T
        v0 = u0[None, :] + beta * EV
        v1 = u1 + beta * EV[:, :1]
        v0[:, -1] = -np.inf
        m = np.maximum(v0, v1)
        V = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
        p = np.exp(v1 - V)
        Pm = F[None] + p[:, :, None] * (B - F)[None]
        if not grad:
            return V, p, Pm, None, None
        rhs = (1 - p)[:, :, None] * du0[None] + p[:, :, None] * du1
        rhs[:, :, 0] += dbeta * np.einsum("kxy,ky->kx", Pm, V)
        dV = np.linalg.solve(I[None] - beta * Pm, rhs)
        dEV = np.matmul(F, dV)
        dv0 = du0[None] + beta * dEV
        dv1 = du1 + beta * dEV[:, :1, :]
        dv0[:, :, 0] += dbeta * EV
        dv1[:, :, 0] += dbeta * EV[:, :1]
        dv0[:, -1, :] = 0.0
        return V, p, Pm, dV, (p * (1 - p))[:, :, None] * (dv1 - dv0)

    def stat_dist(self, Pm, dp=None):
        """stationary distributions pi (K, X) of the chains Pm (K, X, X), batched over the grid, and their
        derivatives dpi' = pi' dP Z with Z = (I - P + 1 pi')^-1 (K, X, P)"""
        I = np.eye(X)[None]
        A = I - np.transpose(Pm, (0, 2, 1)) + 1.0                 # (I - P' + 1 1') pi = 1
        pis = np.linalg.solve(A, np.ones((self.K, X, 1)))[:, :, 0]
        pis = np.clip(pis, 1e-300, None)
        pis /= pis.sum(1, keepdims=True)
        if dp is None:
            return pis, None
        Z = np.linalg.inv(I - Pm + pis[:, None, :])
        BF = self.B - self.F
        dpis = np.einsum("kyp,kyz->kzp", np.einsum("kx,kxp,xy->kyp", pis, dp, BF), Z)
        return pis, dpis


class Likelihood:
    def __init__(self, model, x, d, prog):
        self.m = model
        N, T = x.shape
        self.N = N
        A, S, E = prog["announced_month"], prog["first_month"], prog["last_month"]
        assert 1 <= A <= S <= E <= T
        out = np.ones(T, bool)
        out[A - 1:E] = False                               # months with the stationary no-bonus policy
        idx = np.repeat(np.arange(N), out.sum())
        xs, ds = x[:, out].ravel(), d[:, out].ravel()
        self.n1 = np.zeros((N, X))
        self.n0 = np.zeros((N, X))
        np.add.at(self.n1, (idx, xs), ds)
        np.add.at(self.n0, (idx, xs), 1 - ds)
        self.xw, self.dw = x[:, A - 1:E], d[:, A - 1:E]
        self.x0 = x[:, 0]
        # announced months as one-hot count matrices (N, X): replacements OH1 and keeps OH0 of each month, so that
        # every month enters the likelihood and its gradient through matrix products, like the stationary months
        eye = np.eye(X)
        self.OH1 = [eye[self.xw[:, j]] * self.dw[:, j][:, None] for j in range(self.xw.shape[1])]
        self.OH0 = [eye[self.xw[:, j]] * (1 - self.dw[:, j])[:, None] for j in range(self.xw.shape[1])]
        self.OHx0 = eye[self.x0]
        b = bonus_vec(prog["bonus_eur"], prog["max_tread_mm"])
        self.bonuses = [b if t >= S else np.zeros(X) for t in range(A, E + 1)]
        self._V = None

    def __call__(self, th):
        m = self.m
        V0, p0, Pm, dV0, dp0 = m.stationary(th, V=self._V)
        self._V = V0
        beta, dbeta, sig, slopes, c, w = m.unpack(th)
        V, dV, wp = V0, dV0, []
        for b in self.bonuses[::-1]:                       # announced months, backward
            u0, u1, du0, du1 = m.flows(sig, slopes, c, b)
            V, dV, p, dp = m.step(V, dV, u0, u1, du0, du1, beta, dbeta)
            wp.append((p, dp))
        wp = wp[::-1]
        tiny = 1e-300
        lp1, lp0 = np.log(np.maximum(p0, tiny)), np.log(np.maximum(1 - p0, tiny))
        LL = self.n1 @ lp1.T + self.n0 @ lp0.T
        for j, (pj, _) in enumerate(wp):
            LL += self.OH1[j] @ np.log(np.maximum(pj, tiny)).T + self.OH0[j] @ np.log(np.maximum(1 - pj, tiny)).T
        pis, dpis = m.stat_dist(Pm, dp0)
        LL += self.OHx0 @ np.log(pis).T
        Lt = LL + np.log(w)[None, :]
        lse = logsumexp(Lt, axis=1)
        q = np.exp(Lt - lse[:, None])
        S1, S0 = q.T @ self.n1, q.T @ self.n0
        coef = S1 / np.maximum(p0, tiny) - S0 / np.maximum(1 - p0, tiny)
        coef[:, -1] = 0.0
        g = np.einsum("kx,kxp->p", coef, dp0)
        for j, (pj, dpj) in enumerate(wp):
            cj = (q.T @ self.OH1[j]) / np.maximum(pj, tiny) - (q.T @ self.OH0[j]) / np.maximum(1 - pj, tiny)
            cj[:, -1] = 0.0
            g += np.einsum("kx,kxp->p", cj, dpj)
        g += np.einsum("kx,kxp->p", (q.T @ self.OHx0) / pis, dpis)
        grad = np.r_[g, (q.sum(0) - self.N * w)[1:]]
        self.post = q
        return -lse.sum(), -grad


STARTS = ((0.93, 40.0), (0.985, 60.0))                  # (discount factor, sigma) of the two starts


def _start(args):
    """one L-BFGS run of the full likelihood from one start (run in its own process)"""
    x, d, prog, beta0, sig0 = args
    model = Model(keep_trans(wear_law(x, d)))
    lik = Likelihood(model, x, d, prog)
    th0 = np.zeros(model.ntheta)
    s0 = (beta0 - BLO) / (BHI - BLO)
    th0[0] = np.log(s0 / (1 - s0))
    th0[1] = np.log(sig0)
    th0[model.ic] = np.log(2.0)
    r = minimize(lik, th0, jac=True, method="L-BFGS-B",
                 options={"maxiter": 3000, "maxfun": 6000, "ftol": 1e-11, "gtol": 1e-6})
    return r.fun, r.x


def fit(x, d, prog):
    """maximum likelihood from two starts, run in two processes (2 CPUs); the better optimum is kept"""
    jobs = [(x, d, prog, b0, s0) for b0, s0 in STARTS]
    try:
        with ProcessPoolExecutor(max_workers=2) as ex:
            results = list(ex.map(_start, jobs))
    except (OSError, RuntimeError):                    # no process pool available: run the starts in turn
        results = [_start(j) for j in jobs]
    th = min(results, key=lambda r: r[0])[1]
    model = Model(keep_trans(wear_law(x, d)))
    lik = Likelihood(model, x, d, prog)
    lik(th)
    return model, th, lik.post


def predict(model, th, post, schemes):
    def fleet(b):
        V, p, Pm, _, _ = model.stationary(th, bvec=b, grad=False)
        pis, _ = model.stat_dist(Pm)
        return (post @ (pis * p).sum(1)).mean()
    base = fleet(None)
    return {f"change_{i}": float(fleet(bonus_vec(s["bonus_eur"], s["max_tread_mm"])) / base - 1.0)
            for i, s in enumerate(schemes, 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    x, d, prog, schemes = read(a.data_dir)
    model, th, post = fit(x, d, prog)
    out = predict(model, th, post, schemes)
    with open(a.output, "w") as fh:
        json.dump(out, fh)


if __name__ == "__main__":
    main()
