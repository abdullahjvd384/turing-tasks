"""Structurally independent comparator for collar-records-behavioural-bout-lengths.

A different model class from the reference (solution/estimate.py), fitted by its own code:
  * bout lengths through their discrete hazard h_s(k) = P(D_s = k | D_s >= k), with logit h_s piecewise
    linear in log k between 12 knots per state (h_s(1) = 0; h(120) = 1 for encamped bouts, h(40) = 1 for
    travelling ones, the stated supports); the reference uses free probabilities;
  * step length: log(step) - delta_a from a 3-component normal mixture per state (the reference: a fixed
    48-kernel grid with free weights); angle: 2-component von Mises mixture per state (the reference: a
    36-bin histogram); state-dependent loss probability; delta_a per animal;
  * likelihood computed by the expanded-state (bout-age counter) hidden Markov chain: state (s, k) =
    behaviour s in the k-th hour of its bout; (s, k) -> (s, k + 1) with probability 1 - h_s(k) and
    -> (other state, 1) with probability h_s(k). Stationary start: P(s, k) at the first hour =
    P(D_s >= k) / (mu_E + mu_T). The end of a track needs no special term (the chain simply stops).
    The reference instead sums over bout end points (segment recursion).
EM: scaled forward-backward on the expanded chain; the hazard knots are updated by maximising the
expected complete-data log-likelihood (including the stationary-start term) with L-BFGS.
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
KNOTS = (np.log(np.array([2, 3, 4, 6, 8, 11, 15, 21, 30, 45, 70, 119], float)),
         np.log(np.array([2, 3, 4, 5, 6, 8, 10, 13, 17, 22, 29, 39], float)))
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


def hazards(theta):
    """theta: (2, 12) logit values at the knots -> h[s, k], k = 0..DMAX."""
    h = np.zeros((2, DMAX + 1))
    for s in range(2):
        top = SUPPORT[s]
        lk = np.log(KK[DMIN:top])
        h[s, DMIN:top] = expit(np.interp(lk, KNOTS[s], theta[s]))
        h[s, top:] = 1.0
    return h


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
    return ll_a.sum(), ev_a.sum(axis=0), ar_a.sum(axis=0), g1_a.sum(axis=0), occ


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
        self.theta = np.vstack([np.full(len(KNOTS[0]), -2.3), np.full(len(KNOTS[1]), -1.5)])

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

    def m_hazard(self, ev, ar, g1, n_tracks):
        def negq(x):
            th = x.reshape(2, -1)
            h = hazards(th)
            S, p = survival(h)
            hk = np.clip(h[:, 1:DMAX + 1], 1e-12, 1 - 1e-12)
            q = np.sum(ev[:, 1:] * np.log(hk) + (ar[:, 1:] - ev[:, 1:]) * np.log1p(-hk))
            q += np.sum(g1[:, 1:] * np.log(np.maximum(S[:, 1:DMAX + 1], 1e-300)))
            M = float(np.sum(S[:, 1:DMAX + 1]))                     # mu_E + mu_T = sum_k P(D >= k)
            q -= n_tracks * math.log(M)
            return -q
        res = minimize(negq, self.theta.ravel(), method="L-BFGS-B", bounds=[(-12, 12)] * self.theta.size,
                       options={"maxiter": 200})
        self.theta = res.x.reshape(2, -1)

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


def fit(z, ang, miss, off, max_iter=400, verbose=False):
    m = Model(z, ang, miss, off)
    n_tracks = len(off) - 1
    old, hist = -np.inf, []
    for it in range(max_iter):
        h = hazards(m.theta)
        S, p = survival(h)
        M = float(np.sum(S[:, 1:DMAX + 1]))
        init = S[:, :DMAX + 1] / M
        init[:, 0] = 0.0
        st, an = m.comp_dens()
        E, lscale = m.emissions(st, an)
        ll, ev, ar, g1, occ = fb(E, off, h, init)
        ll += lscale
        m.m_hazard(ev, ar, g1, n_tracks)
        m.m_emis(occ, st, an)
        mu = (p * KK).sum(axis=1)
        q = np.concatenate([mu, (p * KK * KK).sum(axis=1) / mu])
        hist.append(q)
        if verbose and it % 10 == 0:
            print(it, round(ll, 3), np.round(q, 3), flush=True)
        if it >= 20 and abs(ll - old) < 1e-6 * abs(ll) and np.max(np.abs(hist[-1] / hist[-11] - 1)) < 1e-4:
            break
        old = ll
    return m


def summarise(m):
    S, p = survival(hazards(m.theta))
    centre = (m.mw * m.mm).sum(axis=1)
    enc = int(np.argmin(centre))
    out = {}
    for s, name in ((enc, "encamped"), (1 - enc, "travelling")):
        mu = float((p[s] * KK).sum())
        out[f"mean_{name}"] = mu
        out[f"tw_mean_{name}"] = float((p[s] * KK * KK).sum() / mu)
    return out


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
