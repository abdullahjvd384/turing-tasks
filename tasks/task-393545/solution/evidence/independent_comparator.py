"""Structurally independent comparator for collar-records-behavioural-bout-lengths (v4: heterogeneous animals).

A different model class from the reference (solution/estimate.py), fitted by its own code:
  * tempo law: a three-component mixture of log-normal shapes discretised on 9 log-spaced nodes in [0.5, 2]
    (8 parameters); the reference uses free weights on a 9-point grid;
  * base laws X_s: smooth piecewise-linear densities with 20 log-spaced knots on the stated supports [3, 60] and [3, 20]
    (positive heights, exp-parametrised); the reference uses 0.25-wide histograms; bout pmf of node k by exact
    rounding, p(d | theta_k) = F_s((d + 0.5) / theta_k) - F_s((d - 0.5) / theta_k), F_s from the density on a
    fine grid;
  * step length: log(step) - delta_a from a 3-component normal mixture per state; angle: 2-component von Mises
    mixture per state; state-dependent loss probability; delta_a per animal (as the v3 comparator);
  * likelihood by the expanded-state (bout-age counter) chain run under every tempo node (hazards from the node's
    pmf; stationary start P(s, k) = P(D_s >= k | theta) / (mu_E(theta) + mu_T(theta))); the reference sums over bout
    end points.
EM: per-animal node posteriors; the base-density knots and the tempo parameters are updated by maximising the
expected complete-data log-likelihood (L-BFGS / Nelder-Mead).
Usage: python3 independent_comparator.py --data-dir DIR --output FILE
"""
import argparse
import json
import math

import numpy as np
import numba as nb
import pandas as pd
from scipy.optimize import minimize
from scipy.special import i0e, expit

DMIN, DMAX = 2, 120
SUPPORT = (120, 40)   # largest bout length of state 0 (encamped, short steps) and state 1 (travelling)
NODES = np.exp(np.linspace(math.log(0.5), math.log(2.0), 9))   # tempo nodes
XB = ((3.0, 60.0), (3.0, 20.0))                                  # stated base supports
NKNOT = 20
FINE = [np.linspace(lo, hi, 4001) for lo, hi in XB]
NM, NV = 3, 2
KK = np.arange(DMAX + 1, dtype=float)


def load(d):
    df = pd.read_csv(f"{d}/records.csv").sort_values(["animal", "hour"])
    z, ang, miss, lens = [], [], [], []
    for _, g in df.groupby("animal", sort=True):
        st, an = g["step"].to_numpy(float), g["angle"].to_numpy(float)
        m = np.isnan(st) | np.isnan(an)
        z.append(np.where(m, 0.0, np.log(np.where(m, 1.0, np.maximum(st, 1e-3)))))
        ang.append(np.where(m, 0.0, an))
        miss.append(m)
        lens.append(len(g))
    off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    return np.concatenate(z), np.concatenate(ang), np.concatenate(miss), off


def survival(h):
    """S[s, k] = P(D >= k), k = 0..DMAX+1, and the pmf."""
    S = np.ones((2, DMAX + 2))
    for k in range(1, DMAX + 1):
        S[:, k + 1] = S[:, k] * (1.0 - h[:, k])
    p = S[:, :DMAX + 1] * h
    return S, p


@nb.njit(parallel=True, cache=True)
def fb(E, off, h, init):
    """Scaled forward-backward on the expanded chain. E[t, s] = emission probability (scaled per hour).
    Returns log-likelihood (up to the per-hour emission scaling the caller adds back), expected bout-end
    counts ev[s, k], at-risk counts ar[s, k], first-hour age posteriors g1[s, k] and occupancies occ[t, s]."""
    n = off.shape[0] - 1
    TT = off[n]
    occ = np.zeros((TT, 2))
    ev_a = np.zeros((n, 2, DMAX + 1))
    ar_a = np.zeros((n, 2, DMAX + 1))
    g1_a = np.zeros((n, 2, DMAX + 1))
    ll_a = np.zeros(n)
    for a in nb.prange(n):
        t0, t1 = off[a], off[a + 1]
        T = t1 - t0
        al = np.zeros((T, 2, DMAX + 1))
        c = np.zeros(T)
        tot = 0.0
        for s in range(2):
            for k in range(1, DMAX + 1):
                v = init[s, k] * E[t0, s]
                al[0, s, k] = v
                tot += v
        c[0] = tot
        for s in range(2):
            for k in range(1, DMAX + 1):
                al[0, s, k] /= tot
        for t in range(1, T):
            tot = 0.0
            for s in range(2):
                o = 1 - s
                enter = 0.0
                for k in range(1, DMAX + 1):
                    enter += al[t - 1, o, k] * h[o, k]
                al[t, s, 1] = enter * E[t0 + t, s]
                tot += al[t, s, 1]
                for k in range(2, DMAX + 1):
                    v = al[t - 1, s, k - 1] * (1.0 - h[s, k - 1]) * E[t0 + t, s]
                    al[t, s, k] = v
                    tot += v
            c[t] = tot
            for s in range(2):
                for k in range(1, DMAX + 1):
                    al[t, s, k] /= tot
        be = np.ones((2, DMAX + 1))
        nb_ = np.zeros((2, DMAX + 1))     # beta of the previous hour; copied into be (no rebinding:
        ll = 0.0                          # numba's parfor pass hoists allocations out of the loop)
        for t in range(T):
            ll += math.log(c[t])
        ll_a[a] = ll
        # backward pass, accumulating posteriors
        for t in range(T - 1, -1, -1):
            for s in range(2):
                acc = 0.0
                for k in range(1, DMAX + 1):
                    acc += al[t, s, k] * be[s, k]
                occ[t0 + t, s] = acc
            if t == 0:
                for s in range(2):
                    for k in range(1, DMAX + 1):
                        g1_a[a, s, k] = al[0, s, k] * be[s, k]
                break
            for s in range(2):
                o = 1 - s
                b_enter = E[t0 + t, o] * be[o, 1] / c[t]
                for k in range(1, DMAX + 1):
                    b_cont = (E[t0 + t, s] * be[s, k + 1] / c[t]) if k < DMAX else 0.0
                    hk = h[s, k]
                    nb_[s, k] = hk * b_enter + (1.0 - hk) * b_cont
                    w_end = al[t - 1, s, k] * hk * b_enter
                    w_cont = al[t - 1, s, k] * (1.0 - hk) * b_cont
                    ev_a[a, s, k] += w_end
                    ar_a[a, s, k] += w_end + w_cont
            for s in range(2):
                for k in range(DMAX + 1):
                    be[s, k] = nb_[s, k]
    return ll_a, ev_a, ar_a, g1_a, occ


class Model:
    def __init__(self, z, ang, miss, off):
        self.z, self.ang, self.miss, self.off = z, ang, miss, off
        self.animal = np.repeat(np.arange(len(off) - 1), np.diff(off))
        o = ~miss
        thr = np.median(z[o])
        lo, hi = np.median(z[o & (z < thr)]), np.median(z[o & (z >= thr)])
        self.delta = np.zeros(len(off) - 1)
        self.mw = np.full((2, NM), 1.0 / NM)
        self.mm = np.array([[lo - 0.7, lo, lo + 0.7], [hi - 0.5, hi, hi + 0.5]])
        self.ms = np.full((2, NM), 0.6)
        self.vw = np.full((2, NV), 1.0 / NV)
        self.vm = np.array([[math.pi, 0.0], [0.0, math.pi]])
        self.vk = np.array([[0.5, 0.1], [2.0, 0.1]])
        self.loss = np.full(2, miss.mean())
        self.eta = [np.zeros(NKNOT), np.zeros(NKNOT)]                 # base-density log-heights
        self.phi = np.array([-0.45, math.log(0.25), 0.0, math.log(0.25), 0.45, math.log(0.25), 0.0, 0.0])  # tempo mixture

    def comp_dens(self):
        zc = self.z - self.delta[self.animal]
        st = np.empty((len(self.z), 2, NM))
        an = np.empty((len(self.z), 2, NV))
        for s in range(2):
            for j in range(NM):
                st[:, s, j] = self.mw[s, j] * np.exp(-0.5 * ((zc - self.mm[s, j]) / self.ms[s, j]) ** 2) / (
                    self.ms[s, j] * math.sqrt(2 * math.pi))
            for j in range(NV):
                an[:, s, j] = self.vw[s, j] * np.exp(self.vk[s, j] * (np.cos(self.ang - self.vm[s, j]) - 1.0)) / (
                    2 * math.pi * i0e(self.vk[s, j]))
        return st, an

    def emissions(self, st, an):
        E = np.empty((len(self.z), 2))
        for s in range(2):
            E[:, s] = np.where(self.miss, self.loss[s],
                               (1 - self.loss[s]) * st[:, s].sum(axis=1) * an[:, s].sum(axis=1))
        scale = E.max(axis=1)
        return E / scale[:, None], float(np.log(scale).sum())

    def m_emis(self, occ, st, an):
        o = ~self.miss
        for s in range(2):
            g = occ[:, s]
            self.loss[s] = min(max(np.sum(g * self.miss) / max(g.sum(), 1e-12), 1e-6), 1 - 1e-6)
        zc = (self.z - self.delta[self.animal])[o]
        resp_all = np.zeros((o.sum(), 2, NM))
        for s in range(2):
            g = occ[o, s]
            r = st[o, s] / np.maximum(st[o, s].sum(axis=1, keepdims=True), 1e-300)
            w = g[:, None] * r
            resp_all[:, s] = w
            tot = w.sum(axis=0) + 1e-9
            self.mw[s] = tot / tot.sum()
            self.mm[s] = (w * zc[:, None]).sum(axis=0) / tot
            self.ms[s] = np.sqrt(np.maximum((w * (zc[:, None] - self.mm[s]) ** 2).sum(axis=0) / tot, 0.05 ** 2))
            ra = an[o, s] / np.maximum(an[o, s].sum(axis=1, keepdims=True), 1e-300)
            wa = g[:, None] * ra
            tota = wa.sum(axis=0) + 1e-9
            self.vw[s] = tota / tota.sum()
            for j in range(NV):
                C = np.sum(wa[:, j] * np.cos(self.ang[o])); S_ = np.sum(wa[:, j] * np.sin(self.ang[o]))
                self.vm[s, j] = math.atan2(S_, C)
                R = min(math.hypot(C, S_) / tota[j], 0.995)
                self.vk[s, j] = R * (2 - R * R) / (1 - R * R)
        # animal shifts: weighted least squares given the component responsibilities
        zo = self.z[o]
        an_o = self.animal[o]
        prec = resp_all / (self.ms[None, :, :] ** 2)
        num = np.bincount(an_o, weights=np.sum(prec * (zo[:, None, None] - self.mm[None, :, :]), axis=(1, 2)),
                          minlength=len(self.delta))
        den = np.bincount(an_o, weights=np.sum(prec, axis=(1, 2)), minlength=len(self.delta))
        self.delta = num / np.maximum(den, 1e-12)
        self.delta -= self.delta.mean()


def base_cdf(eta, s):
    """CDF of the piecewise-linear base density with knot log-heights eta on the state's support (fine grid)."""
    lo, hi = XB[s]
    knots = np.exp(np.linspace(np.log(lo), np.log(hi), NKNOT))       # log-spaced: dense where bouts are short
    dens = np.interp(FINE[s], knots, np.exp(eta))
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(FINE[s]))])
    return cdf / cdf[-1]


def node_pmfs(eta):
    """p[k, s, d] for every tempo node: P(round(theta_k X_s) = d), halves rounded up."""
    d = np.arange(DMAX + 1, dtype=float)
    p = np.zeros((len(NODES), 2, DMAX + 1))
    for s in range(2):
        F = base_cdf(eta[s], s)
        for k, th in enumerate(NODES):
            up = np.interp((d + 0.5) / th, FINE[s], F, left=0.0, right=1.0)
            dn = np.interp((d - 0.5) / th, FINE[s], F, left=0.0, right=1.0)
            q = np.maximum(up - dn, 0.0)
            q[:DMIN] = 0.0
            p[k, s] = q / q.sum()
    return p


def hazard_of(pk):
    """Discrete hazard h[s, d] = p(d) / P(D >= d) (1 where the survival is 0) and survival S[s, d], d = 0..DMAX+1."""
    S = np.zeros((2, DMAX + 2))
    S[:, :DMAX + 1] = np.cumsum(pk[:, ::-1], axis=1)[:, ::-1]
    h = np.where(S[:, :DMAX + 1] > 1e-300, pk / np.maximum(S[:, :DMAX + 1], 1e-300), 1.0)
    h[:, :DMIN] = 0.0
    return np.clip(h, 0.0, 1.0), S


def tempo_weights(phi):
    """Weights on NODES of a three-component mixture of normal shapes in log theta, phi = (m1, ls1, m2, ls2, m3, ls3,
    a1, a2) with component weights softmax(a1, a2, 0). Parameters are clipped to a box (centres in [-3, 3],
    log-widths in [-5, 3], logits in [-30, 30]) so the optimiser cannot overflow."""
    x = np.log(NODES)
    a = np.array([min(max(phi[6], -30.0), 30.0), min(max(phi[7], -30.0), 30.0), 0.0])
    pis = np.exp(a - a.max())
    pis /= pis.sum()
    w = np.zeros_like(x)
    for j in range(3):
        mj = min(max(phi[2 * j], -3.0), 3.0)
        sj = math.exp(min(max(phi[2 * j + 1], -5.0), 3.0))
        w += pis[j] * np.exp(-0.5 * ((x - mj) / sj) ** 2) / sj
    w = np.maximum(w, 1e-300)
    return w / w.sum()


def _neg_base_q(x, EV, AR, G1, Ak):
    eta = [x[:NKNOT], x[NKNOT:]]
    p = node_pmfs(eta)
    q = 0.0
    for k in range(len(NODES)):
        h, S = hazard_of(p[k])
        hk = np.clip(h[:, 1:], 1e-12, 1 - 1e-12)
        q += np.sum(EV[k][:, 1:] * np.log(hk) + (AR[k][:, 1:] - EV[k][:, 1:]) * np.log1p(-hk))
        q += np.sum(G1[k][:, 1:] * np.log(np.maximum(S[:, 1:DMAX + 1], 1e-300)))
        q -= Ak[k] * math.log(float(np.sum(S[:, 1:DMAX + 1])))           # stationary start: 1 / (mu_E + mu_T)
    return -q


def fit(z, ang, miss, off, max_iter=300, verbose=False):
    m = Model(z, ang, miss, off)
    n = len(off) - 1
    K = len(NODES)
    old, hist = -np.inf, []
    for it in range(max_iter):
        p = node_pmfs(m.eta)
        w = tempo_weights(m.phi)
        st, an = m.comp_dens()
        E, lscale = m.emissions(st, an)
        lmat = np.empty((n, K))
        res = []
        for k in range(K):
            h, S = hazard_of(p[k])
            M = float(np.sum(S[:, 1:DMAX + 1]))
            init = S[:, :DMAX + 1] / M
            init[:, 0] = 0.0
            ll_a, ev_a, ar_a, g1_a, occ_k = fb(E, off, h, init)
            lmat[:, k] = ll_a
            res.append((ev_a, ar_a, g1_a, occ_k))
        lp = lmat + np.log(w)
        mx = lp.max(axis=1, keepdims=True)
        r = np.exp(lp - mx)
        tot = r.sum(axis=1, keepdims=True)
        ll = float((mx[:, 0] + np.log(tot[:, 0])).sum()) + lscale
        r /= tot
        occ = np.zeros((len(z), 2))
        EV, AR, G1 = [], [], []
        for k, (ev_a, ar_a, g1_a, occ_k) in enumerate(res):
            occ += r[m.animal, k][:, None] * occ_k
            EV.append(np.einsum("a,asd->sd", r[:, k], ev_a))
            AR.append(np.einsum("a,asd->sd", r[:, k], ar_a))
            G1.append(np.einsum("a,asd->sd", r[:, k], g1_a))
        Ak = r.sum(axis=0)
        x0 = np.concatenate(m.eta)
        sol = minimize(_neg_base_q, x0, args=(EV, AR, G1, Ak), method="L-BFGS-B",
                       bounds=[(-8, 8)] * len(x0), options={"maxiter": 60})
        m.eta = [sol.x[:NKNOT], sol.x[NKNOT:]]
        tq = lambda ph: -float(np.sum(Ak * np.log(tempo_weights(ph))))
        m.phi = minimize(tq, m.phi, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-7, "maxiter": 400}).x
        m.m_emis(occ, st, an)
        q = _values(m)
        hist.append(q)
        if verbose and it % 10 == 0:
            print(it, round(ll, 3), np.round(q, 3), flush=True)
        if it >= 20 and abs(ll - old) < 1e-6 * abs(ll) and np.max(np.abs(hist[-1] / hist[-11] - 1)) < 1e-4:
            break
        old = ll
    return m


def _values(m):
    p = node_pmfs(m.eta)
    w = tempo_weights(m.phi)
    muE = p[:, 0] @ KK
    muT = p[:, 1] @ KK
    mE, mT = w @ muE, w @ muT
    return np.array([mE, mT, math.sqrt(max(w @ muE ** 2 - mE ** 2, 0.0))])


def summarise(m):
    centre = (m.mw * m.mm).sum(axis=1)
    if int(np.argmin(centre)) != 0:
        raise RuntimeError("label switch: internal state 0 is not the short-step state")
    mE, mT, sdE = _values(m)
    return {"mean_encamped": float(mE), "mean_travelling": float(mT), "sd_encamped": float(sdE)}


def estimate(d, verbose=False):
    return summarise(fit(*load(d), verbose=verbose))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(estimate(a.data_dir), fh, indent=2)


if __name__ == "__main__":
    main()
