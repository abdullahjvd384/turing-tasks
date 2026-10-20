"""Structurally independent latent-period estimator (comparator for task #392871 v3).

Model (stay-conditional likelihood, everything estimated jointly by penalised maximum likelihood):
  * latency F: histogram density on 0.25-day bins over (0, 21] (piecewise-linear CDF), bin probabilities
    softmax(theta), roughness penalty on the second differences of theta (log bin heights);
  * network intensity lam: one free log value per day 0..T_B, second-difference penalty;
  * relative risk kappa: 6 check-in and 6 check-out log factors (index 6+ fixed to 1), small ridge;
  * claim delays: network pmf p_N and eight owner pmfs (lag 1..7, 8+) on 0..14 days, softmax-parametrised,
    estimated inside the likelihood (log p(K) in the numerator, window probabilities in the normaliser).
Exposure on stay day d happens at d + c, c = middle of the daily service window. Every F evaluation is then
F(j - c) for an integer j, so the likelihood depends on F only through G_j = F(j - c) (a linear map of the
bin probabilities). Analytic gradients; L-BFGS-B.

    python independent.py --data-dir DIR --output FILE [--prefix hidden_]
"""
import argparse
import json
import os

import numpy as np
from scipy import optimize

BIN = 0.25
TOP = 21.0
NB = int(round(TOP / BIN))      # 84 latency bins
MAXK = 14                       # claim delays 0..14
NK = MAXK + 1
NLAG = 8                        # owner pmfs: lag 1..7, 8+
NF = 6                          # exposure factors per side (index 6 and beyond = 1)
MAXSTAY = 21

PEN_F = 20.0                    # second-difference penalty on log bin heights
PEN_LAM = 10.0                  # second-difference penalty on log lam
RIDGE_KAP = 0.5                 # ridge on log exposure factors
RIDGE_DELAY = 1e-3              # tiny ridge on delay logits (fixes unidentified bins)
RIDGE_SMALL = 1e-6


def _load(data_dir, prefix):
    raw = np.loadtxt(os.path.join(data_dir, f"{prefix}claims.csv"), delimiter=",", skiprows=1, dtype=np.int64,
                     ndmin=2)
    with open(os.path.join(data_dir, f"{prefix}portal.json"), encoding="utf-8") as fh:
        portal = json.load(fh)
    with open(os.path.join(data_dir, f"{prefix}network.json"), encoding="utf-8") as fh:
        net = json.load(fh)
    return raw[:, 1:5], portal, net


class Model:
    def __init__(self, rows, portal, net):
        self.SN = int(portal["network_portal_start_day"])
        self.SO = int(portal["owner_portal_start_day"])
        self.T = int(portal["export_day"])
        self.TB = int(portal["last_checkout_day"])
        self.c = 0.5 * (float(net["service_start_hour"]) + float(net["service_end_hour"])) / 24.0
        T, TB = self.T, self.TB
        uniq, cnt = np.unique(rows, axis=0, return_counts=True)
        a, b, r, k = (uniq[:, i] for i in range(4))
        self.n = cnt.astype(float)
        self.ntot = self.n.sum()
        self.b = b
        G = len(a)
        own = r > b
        self.own = own
        L = r - b
        K = k - r
        # ---- G vector: G_j = F(j - c), j = 0..J-1 (ones beyond 21 days); q_j = G_{j+1} - G_j
        J = T + 3
        self.J = J
        jj = np.arange(J)[:, None] - self.c
        ii = np.arange(NB)[None, :] * BIN
        self.M = np.clip((jj - ii) / BIN, 0.0, 1.0)                  # (J, NB)
        # ---- per-group day layout: k = b - d (days before check-out), k = 0..MAXSTAY-1
        kk = np.arange(MAXSTAY)[None, :]
        self.mask = kk <= (b - a)[:, None]
        d = np.clip(b[:, None] - kk, 0, TB)
        self.iphi = d
        self.iin = np.minimum(np.clip(d - a[:, None], 0, None), NF)
        self.iout = np.minimum(kk.repeat(G, 0), NF)
        # numerator value index into Z = concat(G, q): network -> G[k+1], owner -> q[L+k]
        idx_net = kk + 1
        idx_own = J + np.minimum(L[:, None] + kk, J - 2)
        self.iV = np.where(own[:, None], idx_own, idx_net)
        self.iH = b[:, None] * MAXSTAY + kk                           # into H table (TB+1, MAXSTAY)
        # ---- delay counts
        self.cN = np.bincount(K[~own], weights=self.n[~own], minlength=NK)
        grp = np.minimum(L, NLAG) - 1
        self.cO = np.zeros((NLAG, NK))
        np.add.at(self.cO, (grp[own], K[own]), self.n[own])
        # ---- window indicator tables
        bb = np.arange(TB + 1)
        Kr = np.arange(NK)
        self.WN = ((bb[:, None] + Kr[None, :] >= self.SN) & (bb[:, None] + Kr[None, :] <= T)).astype(float)
        self.MM = MAXSTAY + 1                                         # owner lags m = 1..MM considered
        m = np.arange(1, self.MM + 1)
        O = bb[:, None] + m[None, :]                                  # (TB+1, MM)
        Oc = O[:, :, None] + Kr[None, None, :]
        self.WO = ((O[:, :, None] <= T) & (Oc >= self.SO) & (Oc <= T)).astype(float)   # (TB+1, MM, NK)
        self.mgrp = np.minimum(m, NLAG) - 1
        kq = np.arange(MAXSTAY)[:, None] + m[None, :]                 # q index k+m, (MAXSTAY, MM)
        self.kq = np.minimum(kq, J - 2)
        # ---- parameter layout
        self.sizes = [NB, TB + 1, NF, NF, NK, NLAG * NK]
        self.offs = np.concatenate([[0], np.cumsum(self.sizes)])
        D2 = np.diff(np.eye(NB), 2, axis=0)
        self.PF = D2.T @ D2
        D2l = np.diff(np.eye(TB + 1), 2, axis=0)
        self.PL = D2l.T @ D2l

    def split(self, x):
        return [x[self.offs[i]:self.offs[i + 1]] for i in range(len(self.sizes))]

    @staticmethod
    def _softmax(z, axis=-1):
        z = z - z.max(axis=axis, keepdims=True)
        e = np.exp(z)
        return e / e.sum(axis=axis, keepdims=True)

    def lam_kappa_pi(self, x):
        th, phi, al, be, eN, eO = self.split(x)
        return self._softmax(th), phi, al, be

    def fun(self, x):
        th, phi, al, be, eN, eO = self.split(x)
        eO = eO.reshape(NLAG, NK)
        pi = self._softmax(th)
        pN = self._softmax(eN)
        pO = self._softmax(eO, axis=1)
        Gv = self.M @ pi                                              # (J,)
        q = np.diff(Gv)                                               # (J-1,)
        Z = np.concatenate([Gv, q])
        # window probabilities
        PN = self.WN @ pN                                             # (TB+1,)
        pOm = pO[self.mgrp]                                           # (MM, NK)
        POt = np.einsum("bmk,mk->bm", self.WO, pOm)                   # (TB+1, MM)
        qmat = q[self.kq]                                             # (MAXSTAY, MM)
        G1 = Gv[1:MAXSTAY + 1]
        H = G1[None, :] * PN[:, None] + POt @ qmat.T                  # (TB+1, MAXSTAY)
        # per-group weights
        alx = np.concatenate([al, [0.0]])
        bex = np.concatenate([be, [0.0]])
        lw = phi[self.iphi] + alx[self.iin] + bex[self.iout]
        w = np.where(self.mask, np.exp(lw), 0.0)
        V = Z[self.iV]
        Hg = H.ravel()[self.iH]
        A = (w * V).sum(1)
        D = (w * Hg).sum(1)
        A = np.maximum(A, 1e-300)
        ll = (self.n * (np.log(A) - np.log(D))).sum()
        ll += (self.cN * np.log(pN)).sum() + (self.cO * np.log(pO)).sum()
        # ---- gradient
        nA = self.n / A
        nD = self.n / D
        glw = w * (V * nA[:, None] - Hg * nD[:, None])                 # d ll / d log w
        gphi = np.bincount(self.iphi.ravel(), weights=glw.ravel(), minlength=self.TB + 1)
        gal = np.bincount(self.iin.ravel(), weights=glw.ravel(), minlength=NF + 1)[:NF]
        gbe = np.bincount(self.iout.ravel(), weights=glw.ravel(), minlength=NF + 1)[:NF]
        Zbar = np.bincount(self.iV.ravel(), weights=(w * nA[:, None]).ravel(), minlength=len(Z))
        Hbar = -np.bincount(self.iH.ravel(), weights=(w * nD[:, None]).ravel(),
                            minlength=(self.TB + 1) * MAXSTAY).reshape(self.TB + 1, MAXSTAY)
        Gbar = Zbar[:self.J].copy()
        qbar = Zbar[self.J:].copy()
        Gbar[1:MAXSTAY + 1] += Hbar.T @ PN
        PNbar = Hbar @ G1
        PObar = Hbar @ qmat                                           # (TB+1, MM)
        qmatbar = Hbar.T @ POt                                        # (MAXSTAY, MM)
        np.add.at(qbar, self.kq.ravel(), qmatbar.ravel())
        Gbar[1:] += qbar
        Gbar[:-1] -= qbar
        pibar = self.M.T @ Gbar
        gth = pi * (pibar - pibar @ pi)
        pNbar = self.WN.T @ PNbar + self.cN / pN
        pOmbar = np.einsum("bmk,bm->mk", self.WO, PObar)
        pObar = np.zeros((NLAG, NK))
        np.add.at(pObar, self.mgrp, pOmbar)
        pObar += self.cO / pO
        geN = pN * (pNbar - pNbar @ pN)
        geO = pO * (pObar - (pObar * pO).sum(1, keepdims=True))
        # ---- objective = -ll + penalties
        f = -ll
        g = -np.concatenate([gth, gphi, gal, gbe, geN, geO.ravel()])
        pth = self.PF @ th
        f += PEN_F * th @ pth + RIDGE_SMALL * th @ th
        g[self.offs[0]:self.offs[1]] += 2 * PEN_F * pth + 2 * RIDGE_SMALL * th
        pph = self.PL @ phi
        f += PEN_LAM * phi @ pph + RIDGE_SMALL * phi @ phi
        g[self.offs[1]:self.offs[2]] += 2 * PEN_LAM * pph + 2 * RIDGE_SMALL * phi
        f += RIDGE_KAP * (al @ al + be @ be)
        g[self.offs[2]:self.offs[3]] += 2 * RIDGE_KAP * al
        g[self.offs[3]:self.offs[4]] += 2 * RIDGE_KAP * be
        f += RIDGE_DELAY * (eN @ eN + (eO * eO).sum())
        g[self.offs[4]:self.offs[5]] += 2 * RIDGE_DELAY * eN
        g[self.offs[5]:self.offs[6]] += 2 * RIDGE_DELAY * eO.ravel()
        s = 1.0 / self.ntot
        return f * s, g * s

    def x0(self):
        mid = (np.arange(NB) + 0.5) * BIN
        th = -np.log(mid) - (np.log(mid / 5.0)) ** 2 / (2 * 0.45 ** 2)
        th -= th.max()
        return np.concatenate([th, np.zeros(self.TB + 1), np.zeros(2 * NF), np.zeros(NK), np.zeros(NLAG * NK)])


def quantiles(pi, probs=(0.5, 0.95)):
    cdf = np.concatenate([[0.0], np.cumsum(pi)])
    cdf /= cdf[-1]
    edges = np.arange(NB + 1) * BIN
    return [float(np.interp(p, cdf, edges)) for p in probs]


def fit(rows, portal, net, maxiter=5000):
    m = Model(rows, portal, net)
    res = optimize.minimize(m.fun, m.x0(), jac=True, method="L-BFGS-B",
                            options=dict(maxiter=maxiter, maxfun=2 * maxiter, ftol=1e-13, gtol=1e-9, maxcor=30))
    pi = m.lam_kappa_pi(res.x)[0]
    return m, res, pi


def estimate(data_dir, prefix=""):
    rows, portal, net = _load(data_dir, prefix)
    _, _, pi = fit(rows, portal, net)
    med, q95 = quantiles(pi)
    return med, q95


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--prefix", default="")
    args = ap.parse_args()
    med, q95 = estimate(args.data_dir, args.prefix)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump({"median": med, "q95": q95}, fh)


if __name__ == "__main__":
    main()
