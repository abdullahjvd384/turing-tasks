"""Reference estimator for patient-initiated-visit-multistate-progression.

Model (as stated in the instruction): the true condition X(t) in {1, 2, 3} is a continuous-time Markov
chain with adjacent transitions (q12, q21, q23, q32) and death from every condition (d1, d2, d3);
death times are exact, the condition at death is unknown. Visits after the entry visit arrive with
intensity g(u) lam[X(t)], u = time since the previous visit, g an unknown positive function. Each visit
records the condition with adjacent misclassification (e12, e21, e23, e32 <= 0.2).

Likelihood. For one patient, write T for the 3 x 3 sub-generator of the chain restricted to the living
conditions (off-diagonal q's, diagonal minus the total outflow including death) and Lam = diag(lam).
Between two visits, while u (time since the previous visit) lies in a piece where g = g_m, the joint
density of "no visit, no death, condition path ends in k" evolves by the matrix
        M_m = T - g_m Lam,      alpha <- alpha expm(M_m s).
(The visit process is a Markov-modulated Poisson process whose modulating chain is X, killed at death;
expm(M s)[j, k] = P(X(s) = k, no visit and no death in (0, s] | X(0) = j).) At a visit with recorded
condition o, alpha_k <- alpha_k g(u) lam_k E[k, o]; at death alpha . d; at censoring alpha . 1. The entry
visit gives alpha = pi0 * E[:, o0]. This is the exact likelihood of the visit times, recorded
conditions, death time and censoring, so the informative visit times are used, not conditioned on.

g is estimated nonparametrically as a piecewise-constant function of u on data-driven knots (quantiles
of the observed gaps), one piece fixed at 1 (the scale of g and lam is not separately identified). All
parameters (7 rates, 3 lam, pieces of log g, 4 misclassification probabilities, pi0) are fitted jointly
by maximum likelihood (L-BFGS-B on transformed parameters). Each M_m is a tridiagonal matrix with
positive off-diagonal products, hence similar to a symmetric matrix: its eigenvalues are real and
expm(M s) = V diag(exp(mu s)) V^-1 is exact. The forward recursion runs in Numba.

Output: {"q12": ..., "q21": ..., "q23": ..., "q32": ...} per day.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import numba

N_PIECES = 16


# ----------------------------------------------------------------------------- data


def load(data_dir):
    v = pd.read_csv(os.path.join(data_dir, "visits.csv"))
    pt = pd.read_csv(os.path.join(data_dir, "patients.csv"))
    v = v.sort_values(["patient", "time"], kind="mergesort")
    pt = pt.set_index("patient").sort_index()
    return v, pt


def build(v, pt, knots):
    """Flatten every gap into segments of constant g piece.
    Gap = interval from a visit to the next visit, or to exit (death or censoring)."""
    knots = np.asarray(knots, float)                    # interior knots, increasing; piece m = [k_{m-1}, k_m)
    pieces = len(knots) + 1
    seg_piece, seg_len = [], []
    gap_seg0, gap_nseg, gap_type, gap_obs, gap_endpiece = [], [], [], [], []
    pat_gap0, pat_ngap, pat_obs0 = [], [], []
    times = v["time"].to_numpy(float)
    conds = v["condition"].to_numpy(np.int64) - 1
    pids = v["patient"].to_numpy(np.int64)
    bounds = np.flatnonzero(np.r_[True, pids[1:] != pids[:-1], True])
    exit_t = pt["exit"].to_dict()
    died = pt["died"].to_dict()
    edges = np.r_[0.0, knots]
    for b in range(len(bounds) - 1):
        lo, hi = bounds[b], bounds[b + 1]
        p = int(pids[lo])
        pat_gap0.append(len(gap_type))
        pat_obs0.append(int(conds[lo]))
        ends = list(times[lo + 1:hi]) + [float(exit_t[p])]
        start = times[lo]
        for k, tend in enumerate(ends):
            dur = max(tend - start, 0.0)
            gap_seg0.append(len(seg_piece))
            n = 0
            for m in range(pieces):
                a = edges[m]
                bnd = knots[m] if m < len(knots) else np.inf
                if dur <= a:
                    break
                s = min(dur, bnd) - a
                if s > 0:
                    seg_piece.append(m)
                    seg_len.append(s)
                    n += 1
            gap_nseg.append(n)
            gap_endpiece.append(int(np.searchsorted(knots, dur, side="right")))
            if k < len(ends) - 1:
                gap_type.append(0)
                gap_obs.append(int(conds[lo + 1 + k]))
            else:
                gap_type.append(1 if int(died[p]) == 1 else 2)
                gap_obs.append(-1)
            start = tend
        pat_ngap.append(len(ends))
    a = lambda x, t: np.asarray(x, t)
    return dict(seg_piece=a(seg_piece, np.int64), seg_len=a(seg_len, float), gap_seg0=a(gap_seg0, np.int64),
                gap_nseg=a(gap_nseg, np.int64), gap_type=a(gap_type, np.int64), gap_obs=a(gap_obs, np.int64),
                gap_endpiece=a(gap_endpiece, np.int64), pat_gap0=a(pat_gap0, np.int64),
                pat_ngap=a(pat_ngap, np.int64), pat_obs0=a(pat_obs0, np.int64), pieces=pieces)


# ----------------------------------------------------------------------------- likelihood kernel


@numba.njit(parallel=True, cache=False, fastmath=False)
def _loglik(V, Vi, mu, gv, lam, Em, pi0, dv, seg_piece, seg_len, gap_seg0, gap_nseg, gap_type, gap_obs,
            gap_endpiece, pat_gap0, pat_ngap, pat_obs0):
    n = pat_gap0.shape[0]
    out = np.zeros(n)
    for p in numba.prange(n):
        a = np.empty(3)
        w = np.empty(3)
        ll = 0.0
        o0 = pat_obs0[p]
        s = 0.0
        for k in range(3):
            a[k] = pi0[k] * Em[k, o0]
            s += a[k]
        ll += np.log(s)
        for k in range(3):
            a[k] /= s
        for gi in range(pat_gap0[p], pat_gap0[p] + pat_ngap[p]):
            for si in range(gap_seg0[gi], gap_seg0[gi] + gap_nseg[gi]):
                m = seg_piece[si]
                L = seg_len[si]
                for j in range(3):
                    acc = 0.0
                    for k in range(3):
                        acc += a[k] * V[m, k, j]
                    w[j] = acc * np.exp(mu[m, j] * L)
                for j in range(3):
                    acc = 0.0
                    for k in range(3):
                        acc += w[k] * Vi[m, k, j]
                    a[j] = acc
            t = gap_type[gi]
            s = 0.0
            if t == 0:
                o = gap_obs[gi]
                fac = gv[gap_endpiece[gi]]
                for k in range(3):
                    a[k] = max(a[k], 0.0) * fac * lam[k] * Em[k, o]
                    s += a[k]
            elif t == 1:
                for k in range(3):
                    s += max(a[k], 0.0) * dv[k]
            else:
                for k in range(3):
                    s += max(a[k], 0.0)
            if s <= 0.0:
                ll += -1e6
                break
            ll += np.log(s)
            if t == 0:
                for k in range(3):
                    a[k] /= s
        out[p] = ll
    return out.sum()


# ----------------------------------------------------------------------------- parameters


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


class Model:
    """mode: 'full' (reference). Shortcut variants used only by the negative controls:
    'ignore_visits' (visit times conditioned on: panel-data hidden Markov model, as msm), 'msm_plain'
    (the same, recorded condition taken as true), 'const_g' (g = 1), 'weibull_g' (g(u) = (u/30)^(k-1)),
    'no_misclass' (recorded condition taken as true), 'const_g_no_misclass'."""

    def __init__(self, data, mode="full", mids=None):
        self.d = data
        self.mode = mode
        self.P = data["pieces"]
        self.ref_piece = self.P // 2
        self.use_visits = mode not in ("ignore_visits", "msm_plain")
        self.free_g = mode in ("full", "no_misclass")
        self.weibull = mode == "weibull_g"
        self.misclass = mode not in ("no_misclass", "msm_plain", "const_g_no_misclass")
        self.mids = mids

    def layout(self):
        names = ["lq12", "lq21", "lq23", "lq32", "ld1", "ld2", "ld3"]
        if self.use_visits:
            names += ["ll1", "ll2", "ll3"]
        if self.free_g:
            names += [f"lg{m}" for m in range(self.P) if m != self.ref_piece]
        if self.weibull:
            names += ["lk"]
        if self.misclass:
            names += ["e12", "e21", "e23", "e32"]
        names += ["p1", "p2"]
        return names

    def unpack(self, th):
        names = self.layout()
        x = dict(zip(names, th))
        q = np.exp([x["lq12"], x["lq21"], x["lq23"], x["lq32"]])
        dv = np.exp([x["ld1"], x["ld2"], x["ld3"]])
        lam = np.exp([x["ll1"], x["ll2"], x["ll3"]]) if self.use_visits else np.zeros(3)
        lg = np.zeros(self.P)
        if self.free_g:
            for m in range(self.P):
                if m != self.ref_piece:
                    lg[m] = x[f"lg{m}"]
        if self.weibull:
            lg = (np.exp(x["lk"]) - 1.0) * np.log(self.mids / 30.0)
        gv = np.exp(lg) if self.use_visits else np.zeros(self.P)
        if self.misclass:
            e12, e21, e23, e32 = 0.3 * _sig(np.array([x["e12"], x["e21"], x["e23"], x["e32"]]))
        else:
            e12 = e21 = e23 = e32 = 0.0
        Em = np.array([[1 - e12, e12, 0.0], [e21, 1 - e21 - e23, e23], [0.0, e32, 1 - e32]])
        z = np.array([0.0, x["p1"], x["p2"]])
        pi0 = np.exp(z - z.max())
        pi0 /= pi0.sum()
        return q, dv, lam, gv, Em, pi0

    def nll(self, th):
        q, dv, lam, gv, Em, pi0 = self.unpack(th)
        q12, q21, q23, q32 = q
        T = np.array([[-(q12 + dv[0]), q12, 0.0], [q21, -(q21 + q23 + dv[1]), q23], [0.0, q32, -(q32 + dv[2])]])
        V = np.empty((self.P, 3, 3))
        Vi = np.empty((self.P, 3, 3))
        mu = np.empty((self.P, 3))
        for m in range(self.P):
            M = T - np.diag(gv[m] * lam)
            # symmetrise the tridiagonal matrix: S = D^-1 M D with D = diag(1, sqrt(M10/M01), ...)
            dd = np.array([1.0, np.sqrt(M[1, 0] / M[0, 1]), np.sqrt(M[1, 0] / M[0, 1] * M[2, 1] / M[1, 2])])
            S = (M * dd[None, :]) / dd[:, None]
            S = 0.5 * (S + S.T)
            ev, U = np.linalg.eigh(S)
            mu[m] = ev
            V[m] = (np.diag(dd) @ U)          # M = D S D^-1 = (D U) diag (U^T D^-1)
            Vi[m] = U.T @ np.diag(1.0 / dd)
        d = self.d
        # visit factor g(u) lam_k at a visit; a model that conditions on the visit times has none (= 1)
        gfac, lfac = (gv, lam) if self.use_visits else (np.ones(self.P), np.ones(3))
        ll = _loglik(V, Vi, mu, gfac, lfac, Em, pi0, dv, d["seg_piece"], d["seg_len"], d["gap_seg0"], d["gap_nseg"],
                     d["gap_type"], d["gap_obs"], d["gap_endpiece"], d["pat_gap0"], d["pat_ngap"], d["pat_obs0"])
        pen = 0.0
        if self.free_g:
            lg = np.log(gv)
            pen = 0.5 * np.sum(np.diff(lg) ** 2) / 0.5 ** 2        # weak smoothness prior on log g
        return -ll + pen

    def start(self, v, pt):
        """Crude starting values from the recorded conditions."""
        x = {}
        c = v["condition"].to_numpy() - 1
        t = v["time"].to_numpy()
        same = v["patient"].to_numpy()[1:] == v["patient"].to_numpy()[:-1]
        dt = np.diff(t)[same]
        a, b = c[:-1][same], c[1:][same]
        occ = np.bincount(a, weights=dt, minlength=3) + 1.0
        cnt = np.zeros((3, 3))
        np.add.at(cnt, (a, b), 1.0)
        rate = lambda i, j: max(cnt[i, j], 1.0) / occ[i]
        x["lq12"], x["lq21"], x["lq23"], x["lq32"] = np.log([rate(0, 1), rate(1, 0), rate(1, 2), rate(2, 1)])
        n_d = pt["died"].sum() + 1.0
        tot = pt["exit"].sum()
        x["ld1"], x["ld2"], x["ld3"] = np.log([0.3 * n_d / tot, n_d / tot, 5 * n_d / tot])
        nv = np.bincount(b, minlength=3) + 1.0
        x["ll1"], x["ll2"], x["ll3"] = np.log(nv / occ)
        for m in range(self.P):
            x[f"lg{m}"] = 0.0
        x["lk"] = 0.0
        for k in ("e12", "e21", "e23", "e32"):
            x[k] = np.log(0.1 / 0.2)        # 0.3 * sigmoid = 0.1
        x["p1"], x["p2"] = 0.0, -1.0
        return np.array([x[n] for n in self.layout()])


def knots_from(v, pt):
    t = v["time"].to_numpy()
    pid = v["patient"].to_numpy()
    same = pid[1:] == pid[:-1]
    gaps = np.diff(t)[same]
    qs = np.quantile(gaps, np.linspace(0, 1, N_PIECES + 1)[1:-1])
    return np.unique(np.round(qs, 3))


def fit(data_dir, mode="full", return_model=False, fix=None, x0=None):
    """Maximum-likelihood fit. `fix` = {parameter name: value} holds parameters fixed (profile
    likelihood, evidence only); `x0` = a starting vector of the free parameters."""
    v, pt = load(data_dir)
    knots = knots_from(v, pt)
    data = build(v, pt, knots)
    edges = np.r_[0.0, knots]
    mids = np.r_[0.5 * (edges[:-1] + edges[1:]), 1.5 * knots[-1]]
    model = Model(data, mode, mids)
    names = model.layout()
    full0 = model.start(v, pt)
    fix = dict(fix or {})
    free = [i for i, n in enumerate(names) if n not in fix]

    def expand(z):
        th = full0.copy()
        th[free] = z
        for n, val in fix.items():
            th[names.index(n)] = val
        return th

    f = lambda z: model.nll(expand(z))
    z0 = full0[free] if x0 is None else np.asarray(x0, float)
    res = minimize(f, z0, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=200000, ftol=1e-12, gtol=1e-6))
    # restart once from the optimum (L-BFGS memory reset) for a tighter optimum
    res = minimize(f, res.x, method="L-BFGS-B", options=dict(maxiter=3000, maxfun=200000, ftol=1e-13, gtol=1e-7))
    th = expand(res.x)
    q, dv, lam, gv, Em, pi0 = model.unpack(th)
    out = {"q12": float(q[0]), "q21": float(q[1]), "q23": float(q[2]), "q32": float(q[3])}
    if return_model:
        return out, model, res, th, names
    return out


def naive_counts(v):
    """Recorded transitions between consecutive visits divided by the time between visits spent in the
    earlier recorded condition (used only by a negative control)."""
    c = v["condition"].to_numpy() - 1
    t = v["time"].to_numpy()
    same = v["patient"].to_numpy()[1:] == v["patient"].to_numpy()[:-1]
    dt = np.diff(t)[same]
    a, b = c[:-1][same], c[1:][same]
    occ = np.bincount(a, weights=dt, minlength=3)
    cnt = np.zeros((3, 3))
    np.add.at(cnt, (a, b), 1.0)
    return {"q12": cnt[0, 1] / occ[0], "q21": cnt[1, 0] / occ[1], "q23": cnt[1, 2] / occ[1], "q32": cnt[2, 1] / occ[2]}


def estimate(data_dir):
    return fit(data_dir, "full")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    res = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(res, fh)


if __name__ == "__main__":
    main()
