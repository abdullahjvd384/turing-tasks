"""Negative controls for binned-error-cascades: the estimators an agent would write for one-minute bar counts.
Computed once outside the verifier (dev/task-404499/run_science_controls.py) and graded by the real verifier by replay.

Bar-level shortcuts (this file):
  inar          linear Poisson autoregression of each service's bar count on 10 lagged bars of all services plus
                half-hour time-of-day effects: the INAR(p) approximation of a binned Hawkes process (Kirchner 2016,
                2017). Lag 0 cannot enter, so triggering inside a minute is lost; no level.
  smoother_inar_w5, smoother_inar_w15
                the same with the background multiplied by a per-session level estimated by Gaussian smoothing of
                the session's own counts (width 5 or 15 bars): a pooled-smoother level.
  nolevel       the reference (exact binned moments, composite likelihood) without the level: the level variance
                is read as excitation.
  session_level the reference with one constant level per session (a random effect, shared and per service), the
                default attractor of #381730's crux.
Event-time shortcuts (bars converted to times first, each minute's errors spread uniformly over the minute,
write_jittered_events below):
  jitter381730  #381730's reference (EM over parents, hidden Markov level integrated out) on the jittered times.
  smoother_w*   GPT-6's pooled nonparametric smoother of the level (dev/shared/smoother_core.py), its kernel bounds
                set to the stated class, on the jittered times.
"""
import os
import sys

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import estimate as R  # noqa: E402

D, NBAR = 3, 390
TOD = 30            # bars per time-of-day block
DAY, OPEN, SESSION, BAR = 86400.0, 34200.0, 23400.0, 60.0


# ----------------------------------------------------------------------------- INAR family
def _design(counts, mask, p):
    S = counts.shape[0]
    rows_y, rows_x, rows_b, rows_s, rows_t = [], [], [], [], []
    for s in range(S):
        for b in range(p, NBAR):
            if not mask[s, b - p:b + 1].all():
                continue
            rows_y.append(counts[s, b]); rows_x.append(counts[s, b - p:b][::-1].ravel())   # lag 1..p, all services
            rows_b.append(b // TOD); rows_s.append(s); rows_t.append(b)
    return (np.array(rows_y, float), np.array(rows_x, float), np.array(rows_b), np.array(rows_s), np.array(rows_t))


def _fit_linear_poisson(y, X, Z):
    """max sum y log(Z nu + X a) - (Z nu + X a), nu, a >= 0 (Z: one-hot blocks, possibly level-weighted)."""
    nz, nx = Z.shape[1], X.shape[1]

    def f(th):
        lam = np.maximum(Z @ th[:nz] + X @ th[nz:], 1e-10)
        r = 1.0 - y / lam
        return -(y * np.log(lam) - lam).sum(), np.concatenate([Z.T @ r, X.T @ r])
    th0 = np.concatenate([np.full(nz, max(y.mean(), 0.1) * 0.6), np.full(nx, 0.01)])
    res = minimize(f, th0, jac=True, method="L-BFGS-B", bounds=[(1e-8, None)] * (nz + nx),
                   options=dict(maxiter=2000))
    return res.x[:nz], res.x[nz:]


def inar(counts, mask, p=10, level=None):
    y, X, blk, ses, bar = _design(counts, mask, p)
    nblk = NBAR // TOD + 1
    A = np.zeros((D, D)); bg = np.zeros(D); tot = np.zeros(D)
    for i in range(D):
        Z = np.zeros((len(y), nblk)); Z[np.arange(len(y)), blk] = 1.0
        if level is not None:
            Z *= level[ses, bar, i][:, None]
        nu, a = _fit_linear_poisson(y[:, i], X, Z)
        A[i] = a.reshape(p, D).sum(0)
        bg[i] = (Z @ nu).sum(); tot[i] = bg[i] + (X @ a).sum()
    return dict(branching_matrix=A.tolist(), endogenous_fraction=np.clip(1.0 - bg / tot, 0, 1).tolist())


def smoothed_level(counts, mask, w):
    """Per-session level: masked Gaussian smoothing of counts divided by the smoothed average bar of the day."""
    m = mask[:, :, None].astype(float)
    ybar = (counts * m).sum(0) / np.maximum(m.sum(0), 1)
    num = gaussian_filter1d(counts * m, w, axis=1, mode="nearest")
    den = gaussian_filter1d(np.broadcast_to(ybar, counts.shape) * m, w, axis=1, mode="nearest")
    return np.clip(num / np.maximum(den, 1e-6), 0.05, 20.0)


def smoother_inar(counts, mask, w, p=10):
    return inar(counts, mask, p, level=smoothed_level(counts, mask, w))


# ----------------------------------------------------------------------------- reference with a wrong level
class NoLevelProblem(R.Problem):
    LEVEL_BOUNDS = []
    LEVEL_START = []

    def level_factors(self, xl):
        z = np.zeros((R.NS, R.NS))
        return z, z

    def level_summary(self, xl):
        return {}


class SessionLevelProblem(R.Problem):
    """One constant level per session and service (a random effect), shared part and service part:
    Cov = vC + [i = j] vS for every pair of times in the session."""
    LEVEL_BOUNDS = [(-8.0, 1.0), (-8.0, 2.0)]
    LEVEL_START = [np.log(0.05), np.log(0.3)]

    def level_factors(self, xl):
        one = np.ones((R.NS, R.NS))
        return np.exp(xl[0]) * one, np.exp(xl[1]) * one

    def level_summary(self, xl):
        return dict(vC=float(np.exp(xl[0])), vS=float(np.exp(xl[1])))


def reference_variant(counts, mask, problem, deadline):
    out, diag = R.estimate(counts, mask, deadline, problem=problem)
    return out


# ----------------------------------------------------------------------------- bars -> event times
def write_jittered_events(counts, mask, folder, rng, names=("events.csv", "sessions.csv", "outages.csv"),
                          type_col="instrument", session_cols=("session", "open", "close")):
    """Each minute's errors placed at independent uniform times in their minute; lost minutes become outages
    (whole minutes). Writes the event-time format of #381730 (or, with other names, of the smoother)."""
    os.makedirs(folder, exist_ok=True)
    S = counts.shape[0]
    ts, ks = [], []
    for d in range(S):
        for i in range(D):
            n = counts[d, :, i]
            b = np.repeat(np.arange(NBAR), n)
            ts.append(d * DAY + OPEN + b * BAR + rng.uniform(0.0, BAR, len(b))); ks.append(np.full(len(b), i))
    t = np.concatenate(ts); k = np.concatenate(ks)
    o = np.lexsort((k, t))
    nl = chr(10)
    with open(os.path.join(folder, names[0]), "w", newline=nl) as fh:
        fh.write(f"time,{type_col}" + nl)
        for a, b in zip(np.round(t[o], 3), k[o]):
            fh.write(f"{a:.3f},{b}" + nl)
    with open(os.path.join(folder, names[1]), "w", newline=nl) as fh:
        fh.write(",".join(session_cols) + nl)
        for d in range(S):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}" + nl)
    with open(os.path.join(folder, names[2]), "w", newline=nl) as fh:
        fh.write("start,end" + nl)
        for d in range(S):
            b = 0
            while b < NBAR:
                if mask[d, b]:
                    b += 1
                    continue
                e = b
                while e < NBAR and not mask[d, e]:
                    e += 1
                fh.write(f"{d * DAY + OPEN + b * BAR:.3f},{d * DAY + OPEN + e * BAR:.3f}" + nl)
                b = e
