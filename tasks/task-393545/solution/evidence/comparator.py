"""Structurally independent correct method (comparator) for fleet-tyre-replacement-counterfactual-schemes.

Same stated model as the reference, different model class and code:
  * replacement costs: CONTINUOUS mixing law, R = 300 + 1200 * expit(y) with y a three-component normal mixture
    (8 free parameters), integrated by Gauss-Hermite quadrature (9 nodes per component), instead of the reference's
    fixed 16-point grid with free weights;
  * keep cost: smooth monotone curve c(x) = sum_{y < x} exp(s(y)), s a natural cubic spline in the state with 7
    knots, instead of 16 free piecewise-linear slopes;
  * dynamic programme in EUR units (values not divided by sigma), solved by policy iteration (Howard) on the
    soft Bellman operator, derivatives by the implicit-function theorem written independently;
  * wear law: per-month loss frequencies with the censored months allocated by EM (same likelihood, own code).
Maximum likelihood by L-BFGS with exact gradients; the counterfactual fleet rate averages the posterior-expected
long-run rate of every van over the quadrature nodes.
Usage: python3 comparator.py --data-dir <DIR> --output <FILE>
"""
import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

NS = 33
TR = 8.0 - 0.2 * np.arange(NS)
NJ = 6
B_LO, B_HI = 0.90, 0.995
GH_Z, GH_W = np.polynomial.hermite_e.hermegauss(9)
GH_W = GH_W / GH_W.sum()
NC = 3                                         # mixture components (a k-point law needs k components)
KNOTS = np.linspace(0.0, 1.0, 7)              # in units of the state range (x / 31)


def load(data_dir):
    rows = np.genfromtxt(os.path.join(data_dir, "log.csv"), delimiter=",", names=True)
    vans = np.unique(rows["van"]).astype(int)
    N, T = len(vans), int(rows["month"].max())
    i = np.searchsorted(vans, rows["van"].astype(int))
    t = rows["month"].astype(int) - 1
    s = np.zeros((N, T), int)
    r = np.zeros((N, T), int)
    s[i, t] = np.rint((8.0 - rows["tread_mm"]) * 5).astype(int)
    r[i, t] = rows["replaced"].astype(int)
    prog = json.load(open(os.path.join(data_dir, "programme.json")))
    schemes = json.load(open(os.path.join(data_dir, "schemes.json")))
    return s, r, prog, schemes


def loss_law(s, r):
    start = np.where(r[:, :-1] == 1, 0, s[:, :-1])
    end = s[:, 1:]
    k = (end - start).ravel()
    floor = (end == NS - 1).ravel()
    q = np.ones(NJ) / NJ
    for _ in range(1000):
        cnt = np.bincount(k[~floor], minlength=NJ)[:NJ].astype(float)
        for lo in np.unique(k[floor]):
            n_lo = (k[floor] == lo).sum()
            tail = q[lo:] / q[lo:].sum()
            cnt[lo:] += n_lo * tail
        q_new = cnt / cnt.sum()
        if np.max(np.abs(q_new - q)) < 1e-13:
            return q_new
        q = q_new
    return q


def natural_spline_basis(x, knots):
    """natural cubic spline basis (truncated power form, Hastie et al. 5.2.1)"""
    K = len(knots)
    def dk(k):
        return (np.maximum(x - knots[k], 0) ** 3 - np.maximum(x - knots[K - 1], 0) ** 3) / (knots[K - 1] - knots[k])
    cols = [np.ones_like(x), x] + [dk(k) - dk(K - 2) for k in range(K - 2)]
    return np.stack(cols, 1)


class Comparator:
    def __init__(self, q):
        self.F = np.zeros((NS, NS))
        for a in range(NS):
            for j in range(NJ):
                self.F[a, min(a + j, NS - 1)] += q[j]
        self.G = np.tile(self.F[0], (NS, 1)) - self.F           # replacement minus keep transition
        xs = np.arange(NS - 1, dtype=float) / (NS - 2)
        self.Bs = natural_spline_basis(xs, KNOTS)                # (NS-1, nb): log increment of c
        self.nb = self.Bs.shape[1]
        self.L = np.tril(np.ones((NS, NS - 1)), -1)              # c(x) = sum_{y<x} inc(y)
        self.L[-1] = self.L[-2]                                  # c at 1.6 mm never paid
        self.nodes = len(GH_Z) * NC
        # parameters: beta logit, log sigma, spline coefficients (nb), mixture (m_c, log s_c for each component,
        # then NC - 1 weight logits, the first component's logit fixed at 0)
        nm = 3 * NC - 1
        self.ip = dict(beta=0, sig=1, c=slice(2, 2 + self.nb), mix=slice(2 + self.nb, 2 + self.nb + nm))
        self.n = 2 + self.nb + nm

    def parts(self, th):
        e = expit(th[0])
        beta, dbeta = B_LO + (B_HI - B_LO) * e, (B_HI - B_LO) * e * (1 - e)
        sig = np.exp(th[1])
        inc = np.exp(np.clip(self.Bs @ th[self.ip["c"]], -30.0, 30.0))
        c = self.L @ inc
        dc = self.L @ (inc[:, None] * self.Bs)                   # (NS, nb)
        mix = th[self.ip["mix"]]
        m, ls = mix[0:2 * NC:2], mix[1:2 * NC:2]
        a = np.r_[0.0, mix[2 * NC:]]
        pi = np.exp(a - logsumexp(a))
        y = np.concatenate([m[k] + np.exp(ls[k]) * GH_Z for k in range(NC)])
        wts = np.concatenate([pi[k] * GH_W for k in range(NC)])
        R = 300.0 + 1200.0 * expit(y)
        dR_dy = 1200.0 * expit(y) * (1 - expit(y))
        return beta, dbeta, sig, c, dc, R, dR_dy, y, wts, pi

    # dynamic programme in EUR: V = sigma * log(exp(v0/sigma) + exp(v1/sigma))
    def bellman(self, V, c, R, b, beta, sig):
        EV = V @ self.F.T
        v0 = -c[None, :] + beta * EV
        v1 = -(R[:, None] - b[None, :]) + beta * EV[:, :1]
        v0[:, -1] = -np.inf
        mx = np.maximum(v0, v1)
        TV = mx + sig * np.log(np.exp((v0 - mx) / sig) + np.exp((v1 - mx) / sig))
        return TV, np.exp((v1 - TV) / sig), EV, v0, v1

    def solve(self, c, R, b, beta, sig, V=None):
        K = len(R)
        V = np.zeros((K, NS)) if V is None else V
        for _ in range(200):                                     # Howard policy iteration on the soft operator
            TV, p, *_ = self.bellman(V, c, R, b, beta, sig)
            if np.abs(TV - V).max() < 1e-10 * (1 + np.abs(TV).max()):
                V = TV
                break
            P = self.F[None] + p[:, :, None] * self.G[None]
            V = V + np.linalg.solve(np.eye(NS)[None] - beta * P, (TV - V)[:, :, None])[:, :, 0]
        return V

    def derivs(self, V, c, dc, R, b, beta, dbeta, sig):
        """value derivatives wrt (beta logit, log sigma, spline coefs, log-R per node): dV (K, NS, 2+nb+1)"""
        TV, p, EV, v0, v1 = self.bellman(V, c, R, b, beta, sig)
        K = len(R)
        P = self.F[None] + p[:, :, None] * self.G[None]
        npar = 2 + self.nb + 1
        rhs = np.zeros((K, NS, npar))
        rhs[:, :, 0] = dbeta * np.einsum("kxy,ky->kx", P, V)
        lse = np.where(np.isfinite(v0), 0, 0)                    # placeholder for shape
        # d/d log sigma of sigma*logsumexp(v/sigma) at fixed v: TV - (p v1 + (1-p) v0)
        v0f = np.where(np.isfinite(v0), v0, 0.0)
        rhs[:, :, 1] = TV - (p * v1 + (1 - p) * v0f)
        rhs[:, :, 2:2 + self.nb] = -(1 - p)[:, :, None] * dc[None]
        rhs[:, :, -1] = -p * R[:, None]                          # d/d log R_k (own node only)
        dV = np.linalg.solve(np.eye(NS)[None] - beta * P, rhs)
        return dV, p, P, EV, v0f, v1, TV

    def ccp_derivs(self, dV, p, EV, v0f, v1, TV, dc, R, beta, dbeta, sig):
        dEV = np.einsum("xy,kyp->kxp", self.F, dV)
        dv0 = beta * dEV
        dv1 = beta * dEV[:, :1, :].repeat(NS, 1)
        dv0[:, :, 0] += dbeta * EV
        dv1[:, :, 0] += dbeta * EV[:, :1]
        dv0[:, :, 2:2 + self.nb] -= dc[None]
        dv1[:, :, -1] -= R[:, None]
        # p = expit((v1 - v0)/sigma)
        z = (v1 - v0f) / sig
        dz = (dv1 - dv0) / sig
        dz[:, :, 1] -= z
        dp = (p * (1 - p))[:, :, None] * dz
        dp[:, -1, :] = 0.0
        return dp


def neg_loglik(th, M, data, keep=False):
    """negative log-likelihood and gradient; a trial point where the model breaks down numerically (overflow,
    singular chain) returns a large finite value so that the line search backtracks"""
    try:
        with np.errstate(over="raise", invalid="raise", divide="ignore"):
            return _neg_loglik(th, M, data, keep)
    except (FloatingPointError, np.linalg.LinAlgError):
        if keep:
            raise
        data.pop("V0", None)
        return 1e20, np.zeros(M.n)


def _neg_loglik(th, M, data, keep=False):
    s, r, prog = data["s"], data["r"], data["prog"]
    beta, dbeta, sig, c, dc, R, dR_dy, y, wts, pi = M.parts(th)
    K = len(R)
    zero = np.zeros(NS)
    V0 = M.solve(c, R, zero, beta, sig, data.get("V0"))
    data["V0"] = V0
    dV0, p0, P0, EV0, v00, v10, TV0 = M.derivs(V0, c, dc, R, zero, beta, dbeta, sig)
    dp0 = M.ccp_derivs(dV0, p0, EV0, v00, v10, TV0, dc, R, beta, dbeta, sig)
    A, S, E = prog["announced_month"], prog["first_month"], prog["last_month"]
    bon = float(prog["bonus_eur"]) * (TR <= prog["max_tread_mm"] + 1e-9)
    V, dV = V0, dV0
    win = []
    for t in range(E, A - 1, -1):
        b = bon if t >= S else zero
        TV, p, EV, v0, v1 = M.bellman(V, c, R, b, beta, sig)
        v0f = np.where(np.isfinite(v0), v0, 0.0)
        dEV = np.einsum("xy,kyp->kxp", M.F, dV)
        dv0 = beta * dEV
        dv1 = beta * dEV[:, :1, :].repeat(NS, 1)
        dv0[:, :, 0] += dbeta * EV
        dv1[:, :, 0] += dbeta * EV[:, :1]
        dv0[:, :, 2:2 + M.nb] -= dc[None]
        dv1[:, :, -1] -= R[:, None]
        z = (v1 - v0f) / sig
        dz = (dv1 - dv0) / sig
        dz[:, :, 1] -= z
        dp = (p * (1 - p))[:, :, None] * dz
        dp[:, -1, :] = 0.0
        dTV = (1 - p)[:, :, None] * dv0 + p[:, :, None] * dv1
        dTV[:, :, 1] += TV - (p * v1 + (1 - p) * v0f)
        dTV[:, -1, :] = dv1[:, -1, :]
        win.append((t, p, dp))
        V, dV = TV, dTV
    win = win[::-1]
    tiny = 1e-300
    LL = data["n1"] @ np.log(np.maximum(p0, tiny)).T + data["n0"] @ np.log(np.maximum(1 - p0, tiny)).T
    for (t, p, dp) in win:
        st, dd = s[:, t - 1], r[:, t - 1]
        pr = p[:, st]
        LL += np.where(dd[None, :] == 1, np.log(np.maximum(pr, tiny)), np.log(np.maximum(1 - pr, tiny))).T
    # month-1 tread: stationary distribution of each node's no-bonus chain
    pis = np.empty((K, NS)); dpis = np.empty((K, NS, dp0.shape[2]))
    for k in range(K):
        Mk = np.vstack([P0[k].T - np.eye(NS), np.ones(NS)])
        rhs = np.zeros(NS + 1); rhs[-1] = 1
        pk = np.clip(np.linalg.lstsq(Mk, rhs, rcond=None)[0], 1e-300, None); pk /= pk.sum()
        pis[k] = pk
        Z = np.linalg.inv(np.eye(NS) - P0[k] + np.outer(np.ones(NS), pk))
        dpis[k] = (np.einsum("x,xp,xy->yp", pk, dp0[k], M.G).T @ Z).T
    x0 = s[:, 0]
    LL += np.log(pis[:, x0]).T
    Lt = LL + np.log(wts)[None, :]
    lse = logsumexp(Lt, axis=1)
    q = np.exp(Lt - lse[:, None])
    if keep:
        return q, (beta, sig, c, R)
    # gradient wrt (beta, sigma, spline, per-node log R)
    co = (q.T @ data["n1"]) / np.maximum(p0, tiny) - (q.T @ data["n0"]) / np.maximum(1 - p0, tiny)
    co[:, -1] = 0
    gk = np.einsum("kx,kxp->kp", co, dp0)                         # per node
    for (t, p, dp) in win:
        st, dd = s[:, t - 1], r[:, t - 1]
        pr = p[:, st]
        cj = np.where(dd[None, :] == 1, 1 / np.maximum(pr, tiny), -1 / np.maximum(1 - pr, tiny)) * q.T
        cj[:, st == NS - 1] = 0
        Aj = np.stack([np.bincount(st, weights=cj[k], minlength=NS) for k in range(K)])
        gk += np.einsum("kx,kxp->kp", Aj, dp)
    C0 = np.stack([np.bincount(x0, weights=q[:, k], minlength=NS) for k in range(K)])
    gk += np.einsum("kx,kxp->kp", C0 / pis, dpis)
    grad = np.zeros(M.n)
    grad[:2 + M.nb] = gk[:, :2 + M.nb].sum(0)
    dlogR = gk[:, -1]                                             # d LL / d log R_k
    dLL_dy = dlogR * dR_dy / R
    n9 = len(GH_Z)
    mix = th[M.ip["mix"]]
    ls = mix[1:2 * NC:2]
    gm = np.zeros(3 * NC - 1)
    Q = q.sum(0).reshape(NC, n9).sum(1)                           # posterior mass of each component
    for k in range(NC):
        blk = slice(k * n9, (k + 1) * n9)
        gm[2 * k] = dLL_dy[blk].sum()
        gm[2 * k + 1] = (dLL_dy[blk] * np.exp(ls[k]) * GH_Z).sum()
    gm[2 * NC:] = Q[1:] - pi[1:] * Q.sum()                        # d/d weight logits of sum log w
    grad[M.ip["mix"]] = gm
    return -lse.sum(), -grad


def estimate(data_dir):
    s, r, prog, schemes = load(data_dir)
    M = Comparator(loss_law(s, r))
    N, T = s.shape
    out = np.ones(T, bool); out[prog["announced_month"] - 1:prog["last_month"]] = False
    n1 = np.zeros((N, NS)); n0 = np.zeros((N, NS))
    idx = np.repeat(np.arange(N), out.sum())
    np.add.at(n1, (idx, s[:, out].ravel()), r[:, out].ravel())
    np.add.at(n0, (idx, s[:, out].ravel()), 1 - r[:, out].ravel())
    data = dict(s=s, r=r, prog=prog, n1=n1, n0=n0)
    best = None
    for b0, mix0 in ((0.95, (-2.0, -1.0, -1.0, -1.0, 0.0, -1.0, 0.0, 0.0)),
                     (0.98, (-1.5, -1.5, -0.5, -1.5, 0.5, -1.5, 0.0, 0.0))):
        th0 = np.zeros(M.n)
        e0 = (b0 - B_LO) / (B_HI - B_LO)
        th0[0] = np.log(e0 / (1 - e0))
        th0[1] = np.log(45.0)
        th0[M.ip["c"]] = 0.0
        th0[M.ip["c"].start] = np.log(2.0)
        th0[M.ip["mix"]] = mix0
        data.pop("V0", None)
        res = minimize(neg_loglik, th0, args=(M, data), jac=True, method="L-BFGS-B",
                       options={"maxiter": 3000, "maxfun": 6000, "ftol": 1e-11, "gtol": 1e-6})
        if best is None or res.fun < best.fun:
            best = res
    data.pop("V0", None)
    q, (beta, sig, c, R) = neg_loglik(best.x, M, data, keep=True)

    def fleet(b):
        V = M.solve(c, R, b, beta, sig)
        _, p, *_ = M.bellman(V, c, R, b, beta, sig)
        P = M.F[None] + p[:, :, None] * M.G[None]
        rate = np.empty(len(R))
        for k in range(len(R)):
            Mk = np.vstack([P[k].T - np.eye(NS), np.ones(NS)])
            rhs = np.zeros(NS + 1); rhs[-1] = 1
            pk = np.clip(np.linalg.lstsq(Mk, rhs, rcond=None)[0], 0, None)
            rate[k] = (pk / pk.sum()) @ p[k]
        return (q @ rate).mean()
    base = fleet(np.zeros(NS))
    return {f"change_{i}": float(fleet(float(sc["bonus_eur"]) * (TR <= sc["max_tread_mm"] + 1e-9)) / base - 1)
            for i, sc in enumerate(schemes, 1)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    json.dump(estimate(a.data_dir), open(a.output, "w"))
