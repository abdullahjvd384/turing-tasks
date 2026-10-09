"""Forecaster for weekly count panels.

Model (log scale): log mu[u,t] = log E[u,t] + a_u + s(t) + l_u,t + c_t + g_{k(u),t} + d_u,t
  s(t)   annual Fourier seasonality (static, common to all units)
  l_u,t  unit level: random walk with occasional jumps (adaptive process noise)
  c_t    common AR(1) shock
  g_k,t  AR(1) shocks shared by detected groups of units
  d_u,t  idiosyncratic AR(1) shock
  y ~ NegBin(mu, r_regime), regime per unit is a 2-state Markov chain (normal / high variance)
Filtering: iterated-EKF (Laplace) Gaussian update of the latent state, HMM forward step for
regimes, Gauss-Hermite quadrature for predictive distributions. Hyperparameters fitted by
maximising the one-step-ahead predictive log-likelihood on the history.
"""
import math
import time
import numpy as np
from numba import njit
import pandas as pd
from scipy.special import gammaln, expit
from scipy.optimize import minimize
from scipy.ndimage import uniform_filter1d
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform

PERIOD = 365.25 / 7.0
NMAX = 600
GH_X, GH_W = np.polynomial.hermite_e.hermegauss(15)
GH_W = GH_W / GH_W.sum()


def _nb_logpmf(y, mu, r):
    return (gammaln(y + r) - gammaln(r) - gammaln(y + 1)
            + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))


def _season(t, K=2):
    t = np.asarray(t, float)
    cols = []
    for k in range(1, K + 1):
        cols += [np.sin(2 * np.pi * k * t / PERIOD), np.cos(2 * np.pi * k * t / PERIOD)]
    return np.stack(cols, -1)


class Forecaster:
    def __init__(self, history_csv):
        d = pd.read_csv(history_csv)
        Y = d.pivot(index="unit", columns="week", values="count").values.astype(float)
        E = d.pivot(index="unit", columns="week", values="exposure").values.astype(float)
        self.U, T = Y.shape
        self.weeks = np.sort(d["week"].unique())
        self._fit_static(Y, E)
        self._find_groups(Y, E)
        self._build_structure()
        self.theta = self._fit_hyper(Y, E)
        self._set_params(self.theta)
        # run filter through history to get current state
        self._init_state()
        Bt = np.stack([self._base(t) for t in self.weeks])
        _, self.m, self.P, self.pi = _run_filter(
            np.ascontiguousarray(Y.T), np.ascontiguousarray(np.log(E).T), Bt, self.H,
            self.phi, self.q, self.r, self.A, self.pj, self.sj2, self.m, self.P, self.pi, 0)

    # ------------------------------------------------------------ static part
    def _fit_static(self, Y, E):
        F = _season(self.weeks)
        a = np.log(Y.sum(1) / E.sum(1))
        b = np.zeros(F.shape[1])
        for _ in range(40):
            mu = E * np.exp(a[:, None] + F @ b)
            a = a + np.log(Y.sum(1) / mu.sum(1))
            mu = E * np.exp(a[:, None] + F @ b)
            b = b + np.linalg.solve((F.T * mu.sum(0)) @ F + 1e-9 * np.eye(len(b)),
                                    F.T @ (Y - mu).sum(0))
        self.a, self.b = a, b

    def _base(self, t):
        return self.a + float(_season([t]) @ self.b)

    def _find_groups(self, Y, E):
        mu = E * np.exp(self.a[:, None] + _season(self.weeks) @ self.b)
        r = np.log((Y + 0.5) / mu)
        r = r - r.mean(0)
        r = r - uniform_filter1d(r, 39, axis=1, mode="nearest")
        sm = uniform_filter1d(r, 6, axis=1, mode="nearest")
        C = np.corrcoef(sm)
        D = 1 - C
        np.fill_diagonal(D, 0)
        L = linkage(squareform(D, checks=False), "average")
        lab = fcluster(L, 0.72, "distance")
        groups = []
        for k in np.unique(lab):
            g = np.where(lab == k)[0]
            if len(g) >= 2:
                groups.append(g)
        self.groups = groups

    def _build_structure(self):
        U, G = self.U, len(self.groups)
        # state: [levels U | common 1 | groups G | idio U]
        self.n = 2 * U + 1 + G
        H = np.zeros((U, self.n))
        H[np.arange(U), np.arange(U)] = 1
        H[:, U] = 1
        for k, g in enumerate(self.groups):
            H[g, U + 1 + k] = 1
        H[np.arange(U), U + 1 + G + np.arange(U)] = 1
        self.H = H
        self.i_lev = np.arange(U)
        self.i_com = np.array([U])
        self.i_grp = U + 1 + np.arange(G)
        self.i_idio = U + 1 + G + np.arange(U)

    # ------------------------------------------------------------ parameters
    def _set_params(self, th):
        (lr1, lr2, lp01, lp10, lphc, lsc, lphg, lsg, lphi, lsi, lq0, lpj, lsj) = th
        self.r = np.array([np.exp(lr1), np.exp(lr1 + lr2)])
        p01, p10 = expit(lp01), expit(lp10)
        self.A = np.array([[1 - p01, p01], [p10, 1 - p10]])
        self.phi = np.ones(self.n)
        self.q = np.zeros(self.n)
        self.phi[self.i_com] = expit(lphc)
        self.q[self.i_com] = np.exp(2 * lsc)
        self.phi[self.i_grp] = expit(lphg)
        self.q[self.i_grp] = np.exp(2 * lsg)
        self.phi[self.i_idio] = expit(lphi)
        self.q[self.i_idio] = np.exp(2 * lsi)
        self.q[self.i_lev] = np.exp(2 * lq0)
        self.pj = expit(lpj)
        self.sj2 = np.exp(2 * lsj)

    def _init_state(self):
        self.m = np.zeros(self.n)
        v = np.zeros(self.n)
        v[self.i_lev] = 0.05
        for idx in (self.i_com, self.i_grp, self.i_idio):
            if len(idx):
                v[idx] = self.q[idx] / np.maximum(1 - self.phi[idx] ** 2, 1e-3)
        self.P = np.diag(v)
        self.pi = np.tile([0.9, 0.1], (self.U, 1))

    # ------------------------------------------------------------ filter
    def _predict_moments(self, t):
        m_ = self.phi * self.m
        P_ = self.P * np.outer(self.phi, self.phi)
        P_[np.diag_indices(self.n)] += self.q
        pi_ = self.pi @ self.A
        eta = self._base(t) + self.H @ m_
        v = ((self.H @ P_) * self.H).sum(1)
        return m_, P_, pi_, eta, v

    def _step(self, t, expo, y, need_ll=True):
        ll, self.m, self.P, self.pi = _run_filter(
            np.asarray(y, float)[None, :], np.log(np.asarray(expo, float))[None, :],
            self._base(t)[None, :], self.H, self.phi, self.q, self.r, self.A, self.pj,
            self.sj2, self.m, self.P, self.pi, 0)
        return ll

    def _fit_hyper(self, Y, E):
        th0 = np.array([np.log(15.0), np.log(0.25), -4.0, -2.5, 1.5, np.log(0.05),
                        1.5, np.log(0.05), 1.0, np.log(0.05), np.log(0.005), -4.5,
                        np.log(0.3)])
        burn = 20
        Yt = np.ascontiguousarray(Y.T)
        LEt = np.ascontiguousarray(np.log(E).T)
        Bt = np.stack([self._base(t) for t in self.weeks])

        best = [np.inf, th0.copy()]
        t_start = time.time()

        class _Stop(Exception):
            pass

        def nll(th):
            if time.time() - t_start > 330:
                raise _Stop()
            th = np.clip(th, -12, 12)
            self._set_params(th)
            self._init_state()
            tot = _run_filter(Yt, LEt, Bt, self.H, self.phi, self.q, self.r, self.A,
                              self.pj, self.sj2, self.m, self.P, self.pi, burn)[0]
            if not np.isfinite(tot):
                return 1e12
            if -tot < best[0]:
                best[0], best[1] = -tot, th.copy()
            return -tot

        try:
            minimize(nll, th0, method="Nelder-Mead",
                     options=dict(maxfev=900, xatol=1e-3, fatol=0.05, adaptive=True))
        except _Stop:
            pass
        self.fit_nll = best[0]
        return best[1]

    # ------------------------------------------------------------ API
    def predict(self, week, exposure):
        self._last_expo = np.asarray(exposure, float)
        m_, P_, pi_, eta, v = self._predict_moments(week)
        le = np.log(self._last_expo)
        ys = np.arange(NMAX + 1, dtype=float)
        out = np.zeros((self.U, NMAX + 1))
        for j, (vj, wjp) in enumerate(((v, 1 - self.pj), (v + self.sj2, self.pj))):
            mu = np.exp(le[:, None] + eta[:, None] + np.sqrt(vj)[:, None] * GH_X[None, :])
            for k in range(2):
                lp = _nb_logpmf(ys[None, None, :], mu[:, :, None], self.r[k])
                pk = np.einsum("ung,n->ug", np.exp(lp), GH_W)
                out += (pi_[:, k] * wjp)[:, None] * pk
        out = np.maximum(out, 1e-300)
        return out / out.sum(1, keepdims=True)

    def update(self, week, counts):
        y = np.asarray(counts, float)
        self._step(week, self._last_expo, y, need_ll=False)



@njit(cache=False)
def _nb_lp(y, mu, r):
    return (math.lgamma(y + r) - math.lgamma(r) - math.lgamma(y + 1.0)
            + r * math.log(r / (r + mu)) + y * math.log(mu / (r + mu)))


@njit(cache=False)
def _run_filter(Y, LE, B, H, phi, q, r, A, pj, sj2, m0, P0, pi0, burn):
    T, U = Y.shape
    n = m0.shape[0]
    m = m0.copy()
    P = P0.copy()
    pi = pi0.copy()
    HT = np.ascontiguousarray(H.T)
    ng = GH_X.shape[0]
    total = 0.0
    lik = np.empty((2, 2))
    for t in range(T):
        # predict
        m_ = phi * m
        P_ = np.empty((n, n))
        for i in range(n):
            for j in range(n):
                P_[i, j] = P[i, j] * phi[i] * phi[j]
            P_[i, i] += q[i]
        pi_ = pi @ A
        Hm = H @ m_
        HP = H @ P_
        ll_t = 0.0
        for u in range(U):
            v = 0.0
            for j in range(n):
                v += HP[u, j] * H[u, j]
            eta = LE[t, u] + B[t, u] + Hm[u]
            y = Y[t, u]
            for jj in range(2):
                sd = math.sqrt(v + jj * sj2)
                for k in range(2):
                    rk = r[k]
                    c0 = math.lgamma(y + rk) - math.lgamma(rk) - math.lgamma(y + 1.0)
                    acc = 0.0
                    for g in range(ng):
                        e = eta + sd * GH_X[g]
                        lrm = math.log(rk + math.exp(e))
                        acc += GH_W[g] * math.exp(c0 + rk * (math.log(rk) - lrm)
                                                  + y * (e - lrm))
                    lik[k, jj] = max(acc, 1e-300)
            tot = 0.0
            for k in range(2):
                tot += pi_[u, k] * ((1 - pj) * lik[k, 0] + pj * lik[k, 1])
            ll_t += math.log(tot)
            wj = 0.0
            s_ = 0.0
            for k in range(2):
                pk = pi_[u, k] * ((1 - pj) * lik[k, 0] + pj * lik[k, 1]) / tot
                wj += pi_[u, k] * pj * lik[k, 1] / tot
                pk = max(pk, 1e-6)
                pi[u, k] = pk
                s_ += pk
            for k in range(2):
                pi[u, k] /= s_
            P_[u, u] += wj * sj2  # level states are the first U entries
        if t >= burn:
            total += ll_t
        reff = np.empty(U)
        for u in range(U):
            reff[u] = 1.0 / (pi[u, 0] / r[0] + pi[u, 1] / r[1])
        HP = np.ascontiguousarray(H @ P_)
        S0 = HP @ HT
        Hm = H @ m_
        z = m_.copy()
        X = np.zeros((U, n))
        for it in range(4):
            Hz = H @ z
            S = S0.copy()
            innov = np.empty(U)
            for u in range(U):
                mu = math.exp(LE[t, u] + B[t, u] + Hz[u])
                y = Y[t, u]
                sc = y - (y + reff[u]) * mu / (reff[u] + mu)
                w = max((y + reff[u]) * reff[u] * mu / (reff[u] + mu) ** 2, 1e-8)
                S[u, u] += 1.0 / w
                innov[u] = Hz[u] + sc / w - Hm[u]
            X = np.linalg.solve(S, HP)
            z = m_ + innov @ X
        m = z
        P = P_ - X.T @ HP
        P = 0.5 * (P + P.T)
    return total, m, P, pi
