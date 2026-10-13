#!/usr/bin/env python3
"""Mean true effect of a literature under publication selection on t = y / s.

Model (as stated in the task): theta_i ~ G independent of s_i, y_i ~ N(theta_i, s_i^2), a study
is published with probability p(y_i / s_i).  Conditional on s, a published y has density

    p(y/s) * m(y; s) / Z(s),   m(y; s) = int N(y; theta, s^2) dG(theta),
                               Z(s)    = int p(y/s) m(y; s) dy.

Estimator: maximum conditional likelihood with
  * G a free distribution on a fine grid of theta (non-parametric),
  * p a step function of t whose break points are chosen from the data by binary
    segmentation (a break is kept only if it raises the log-likelihood by more than GAIN),
  * the stated constraint min p >= max p / 10 imposed as box bounds on log p.
The semiparametric likelihood is nearly flat in directions that trade a slow drift of p at
large |t| against a reweighting of G, so the simplest p the data support is used.
The reported value is the mean of the fitted G.

Solver: projected Newton with exact Hessian on the free set and Levenberg damping.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.linalg import LinAlgError, cho_factor, cho_solve
from scipy.special import ndtr

LOG10 = float(np.log(10.0))
BIN_WIDTH = 0.1      # width of the t bins on which p is a step function
DTHETA = 0.05        # spacing of the support grid of G
NCELL = 120          # cells in 1/s for the normalising constants
GAIN = 6.0           # log-likelihood gain required to keep a break of p
MAX_BREAKS = 24
TIME_BUDGET = 420.0  # seconds; the selection stops early when this is reached


def make_edges(t, width=BIN_WIDTH, q=0.0005):
    lo = np.floor(np.quantile(t, q) / width) * width
    hi = np.ceil(np.quantile(t, 1 - q) / width) * width
    core = np.round(np.arange(lo, hi + width / 2, width), 10)
    return np.concatenate([[-np.inf], core, [np.inf]])


class Model:
    def __init__(self, y, s, dtheta=DTHETA, ncell=NCELL, width=BIN_WIDTH, pad=0.05):
        self.y = y = np.asarray(y, float)
        self.s = s = np.asarray(s, float)
        self.n = len(y)
        t = y / s
        self.edges = edges = make_edges(t, width)
        self.J = J = len(edges) - 1
        self.jidx = np.clip(np.searchsorted(edges, t, side="right") - 1, 0, J - 1)
        self.Nj = np.bincount(self.jidx, minlength=J).astype(float)
        self.theta = theta = np.arange(y.min() - pad, y.max() + pad + dtheta, dtheta)
        self.K = len(theta)
        z = (y[:, None] - theta[None, :]) / s[:, None]
        self.A = np.exp(-0.5 * z * z) / s[:, None]
        r = 1.0 / s
        rg = np.linspace(r.min(), r.max(), ncell)
        step = rg[1] - rg[0] if ncell > 1 and rg[-1] > rg[0] else 1.0
        ridx = np.clip(np.rint((r - rg[0]) / step).astype(int), 0, ncell - 1)
        nm = np.bincount(ridx, minlength=ncell).astype(float)
        keep = nm > 0
        self.rg = np.bincount(ridx, weights=r, minlength=ncell)[keep] / nm[keep]
        self.nm = nm[keep]
        mu = self.rg[:, None] * theta[None, :]
        self.C = np.diff(ndtr(edges[None, None, :] - mu[:, :, None]), axis=2)   # cells x K x J
        self.set_breaks([])

    # ---- p as a step function with given breaks (bin indices where a new level starts) ----
    def set_breaks(self, breaks):
        J = self.J
        self.breaks = sorted(int(b) for b in breaks)
        lev = np.zeros(J, int)
        if self.breaks:
            lev[self.breaks] = 1
        self.lev = lev = np.cumsum(lev)
        self.L = L = int(lev[-1]) + 1
        B = np.zeros((J, L))
        B[np.arange(J), lev] = 1.0
        self.CB = self.C @ B                 # cells x K x L
        self.NB = self.Nj @ B

    def eval(self, w, beta):
        n = self.n
        p = np.exp(beta)
        sw = w.sum()
        Aw = self.A @ w
        Cp = self.CB @ p
        Z = Cp @ w
        a = self.nm / Z
        ll = self.NB @ beta + np.log(Aw).sum() - self.nm @ np.log(Z)
        gw = (1.0 / Aw) @ self.A - a @ Cp
        T = np.tensordot(a, self.CB, axes=(0, 0))      # K x L
        wT = w @ T
        gb = self.NB - p * wT
        f = -ll + 0.5 * n * (sw - 1.0) ** 2
        g = np.concatenate([-gw + n * (sw - 1.0), -gb])
        self._c = (w, p, Aw, Cp, Z, T, wT)
        self._ll = ll
        return f, g

    def hess(self, free):
        n, K = self.n, self.K
        w, p, Aw, Cp, Z, T, wT = self._c
        fw = np.flatnonzero(free[:K])
        fb = np.flatnonzero(free[K:])
        Aq = self.A[:, fw] / Aw[:, None]
        sq = np.sqrt(self.nm) / Z
        CpZ = Cp[:, fw] * sq[:, None]
        Hww = Aq.T @ Aq - CpZ.T @ CpZ + n
        DZ = ((w @ self.CB) * p)[:, fb] * sq[:, None]
        Hwb = (T[fw] * p)[:, fb] - CpZ.T @ DZ
        Hbb = np.diag((p * wT)[fb]) - DZ.T @ DZ
        return np.block([[Hww, Hwb], [Hwb.T, Hbb]])

    def fit(self, beta0=None, w0=None, maxit=150, tol=1e-3):
        K, L = self.K, self.L
        w = np.full(K, 1.0 / K) if w0 is None else np.maximum(w0, 0) + 1e-7 / K
        beta = np.full(L, -0.5 * LOG10) if beta0 is None else np.array(beta0, float)
        lob = np.concatenate([np.zeros(K), np.full(L, -LOG10)])
        hib = np.concatenate([np.full(K, np.inf), np.zeros(L)])
        x = np.clip(np.concatenate([w, beta]), lob, hib)
        f, g = self.eval(x[:K], x[K:])
        lam = 1e-3
        small = 0
        for _ in range(maxit):
            act = ((x <= lob + 1e-12) & (g > 0)) | ((x >= hib - 1e-12) & (g < 0))
            free = ~act
            gF = g[free]
            HF = self.hess(free)
            dH = np.abs(np.diag(HF)) + 1e-8
            cache, llc = self._c, self._ll
            accepted = False
            for _ in range(40):
                try:
                    c = cho_factor(HF + lam * np.diag(dH), check_finite=False)
                except LinAlgError:
                    lam = max(lam * 10, 1e-6)
                    continue
                d = np.zeros_like(x)
                d[free] = -cho_solve(c, gF, check_finite=False)
                xn = np.clip(x + d, lob, hib)
                st = (xn - x)[free]
                pred = -(gF @ st + 0.5 * st @ (HF @ st))
                fn, gn = self.eval(xn[:K], xn[K:])
                if np.isfinite(fn) and fn < f and pred > 0 and (f - fn) >= 0.1 * pred:
                    accepted = True
                    if (f - fn) >= 0.7 * pred:
                        lam = max(lam / 5, 1e-9)
                    break
                if np.isfinite(fn) and fn < f - 1e-12:
                    accepted = True
                    lam = min(lam * 4, 1e12)
                    break
                lam = min(lam * 6, 1e14)
                if lam >= 1e14:
                    break
            if not accepted:
                self._c, self._ll = cache, llc
                break
            df = f - fn
            x, f, g = xn, fn, gn
            small = small + 1 if df < tol else 0
            if small >= 2:
                break
        w = x[:K]
        res = dict(breaks=list(self.breaks), wraw=w.copy(), beta=x[K:].copy(), ll=float(self._ll),
                   mean=float(w @ self.theta / w.sum()))
        # expected published counts per fine bin under the fit (for the split scores)
        _, p, _, _, Z, _, _ = self._c
        a = self.nm / Z
        res["E"] = p[self.lev] * (w @ np.tensordot(a, self.C, axes=(0, 0)))
        return res

    def split_candidates(self, res, min_sep=4, ntop=3):
        """Rank possible new breaks by a CUSUM score of observed minus expected counts."""
        resid = self.Nj - res["E"]
        E = np.maximum(res["E"], 1e-9)
        score = np.zeros(self.J)
        for lv in range(self.L):
            idx = np.flatnonzero(self.lev == lv)
            if len(idx) < 2:
                continue
            S = np.cumsum(resid[idx])[:-1]
            S = S - resid[idx].sum() * np.cumsum(E[idx])[:-1] / E[idx].sum()
            EL = np.cumsum(E[idx])[:-1]
            ER = E[idx].sum() - EL
            score[idx[1:]] = S * S * (1.0 / EL + 1.0 / ER)
        order = np.argsort(-score)
        out = []
        for j in order:
            if score[j] <= 0:
                break
            if all(abs(j - o) >= min_sep for o in out):
                out.append(int(j))
            if len(out) >= ntop:
                break
        return out, score

    def fit_breaks(self, breaks, warm=None):
        """Fit with the given breaks, warm-started from a fit with a sub/superset of breaks."""
        self.set_breaks(breaks)
        if warm is None:
            return self.fit()
        # level values of the warm fit carried to the new partition (count-weighted means)
        old = np.zeros(self.J, int)
        if warm["breaks"]:
            old[warm["breaks"]] = 1
        lp_bins = warm["beta"][np.cumsum(old)]
        wt = np.maximum(self.Nj, 1e-3)
        num = np.bincount(self.lev, weights=lp_bins * wt, minlength=self.L)
        den = np.bincount(self.lev, weights=wt, minlength=self.L)
        return self.fit(beta0=num / den, w0=warm["wraw"])


def select(model, gain=GAIN, deadline=None, log=None):
    def say(*a):
        if log is not None:
            print(*a, file=log, flush=True)

    cur = model.fit_breaks([])
    say("start: ll %.2f mean %.4f" % (cur["ll"], cur["mean"]))
    # forward: binary segmentation
    while len(cur["breaks"]) < MAX_BREAKS:
        if deadline is not None and time.time() > deadline:
            say("time budget reached in forward pass")
            return cur
        model.set_breaks(cur["breaks"])
        cands, _ = model.split_candidates(cur)
        best = None
        for j in cands:
            r = model.fit_breaks(cur["breaks"] + [j], warm=cur)
            say("  try break at t=%.2f: gain %.2f mean %.4f" % (model.edges[j], r["ll"] - cur["ll"], r["mean"]))
            if best is None or r["ll"] > best["ll"]:
                best = r
            if r["ll"] - cur["ll"] >= 4 * gain:
                break
        if best is None or best["ll"] - cur["ll"] < gain:
            break
        cur = best
        say("accept: breaks at t=%s ll %.2f mean %.4f" % (np.round(model.edges[sorted(cur["breaks"])], 2), cur["ll"], cur["mean"]))
    # backward: drop breaks that are no longer needed
    while cur["breaks"]:
        if deadline is not None and time.time() > deadline:
            say("time budget reached in backward pass")
            return cur
        best = None
        for j in cur["breaks"]:
            r = model.fit_breaks([b for b in cur["breaks"] if b != j], warm=cur)
            if best is None or r["ll"] > best["ll"]:
                best = r
        if cur["ll"] - best["ll"] >= gain:
            break
        say("drop: breaks now at t=%s ll %.2f mean %.4f" % (np.round(model.edges[sorted(best["breaks"])], 2), best["ll"], best["mean"]))
        cur = best
    return cur


def estimate(y, s, log=None, budget=TIME_BUDGET):
    t0 = time.time()
    model = Model(y, s)
    res = select(model, deadline=t0 + budget, log=log)
    if log is not None:
        lv = np.exp(res["beta"] - res["beta"].max())
        print("final: breaks at t=%s levels %s ll %.2f mean %.4f  (%.1fs)" % (
            np.round(model.edges[sorted(res["breaks"])], 2), np.round(lv, 3), res["ll"], res["mean"], time.time() - t0),
            file=log, flush=True)
    return res["mean"], res, model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    d = pd.read_csv(os.path.join(a.data_dir, "studies.csv"))
    y = d["estimate"].to_numpy(float)
    s = d["std_error"].to_numpy(float)
    ok = np.isfinite(y) & np.isfinite(s) & (s > 0)
    y, s = y[ok], s[ok]
    try:
        mean, _, _ = estimate(y, s, log=sys.stderr if a.verbose else None)
        if not np.isfinite(mean):
            raise ValueError("non-finite estimate")
    except Exception as e:  # last resort: precision-weighted mean, never leave the output unwritten
        print("estimation failed (%r); falling back to the precision-weighted mean" % (e,), file=sys.stderr)
        mean = float(np.sum(y / s ** 2) / np.sum(1 / s ** 2))
    with open(a.output, "w", encoding="utf-8") as fh:
        json.dump({"mean_effect": float(mean)}, fh)


if __name__ == "__main__":
    main()
