"""Alternative estimators for calibration and verifier controls (#381775).

Each estimator takes the dict returned by the reference `load()` and returns
{"alpha": .., "slope": .., "treatment": ..}.

flawed (expected to fail):
  locf            Weibull PH with the last observed measurement as a step covariate, risk from entry;
                  slope from the separate linear mixed model
  two_stage       linear mixed model alone (ML) -> posterior-mean trajectories plugged into a Weibull
                  PH with risk from entry; slope from the separate mixed model
  joint_origin    joint likelihood, delayed entry ignored (hazard integrated from diagnosis, no
                  conditioning on enrolment)
  joint_condb     joint likelihood with the usual survival-analysis entry fix applied *given the
                  random effects*: exp(-[H(T|u) - H(e|u)]) inside the integral
positive variants (expected to pass):
  joint_prior_gh  the correct marginal-conditioned likelihood, but every integral by non-adaptive
                  Gauss-Hermite on the prior (20 x 20), measurement likelihood evaluated per node
  joint_pwc       the correct marginal-conditioned likelihood with a piecewise-constant baseline
                  hazard (8 intervals at event-time quantiles) instead of the Weibull form
reference         solution/estimate.py
"""
import sys
from pathlib import Path

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import roots_hermite, roots_legendre

try:                                   # staged verifier controls ship the reference as jm_reference.py
    import jm_reference as E
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"))
    import estimate as E  # noqa: E402

GL_X, GL_W = roots_legendre(E.GL_N)
GL_X, GL_W = 0.5 * (GL_X + 1.0), 0.5 * GL_W


def _out(th):
    return {"alpha": float(th[-1]), "slope": float(th[1]), "treatment": float(th[-2])}


# ------------------------------------------------------------------------------ plug-in methods
def _lmm(data):
    th = E.two_stage_start(data)                      # first 7 entries: LMM ML; the rest: plug-in Weibull
    b0, b1, b2, D, L, s, *_ = E.unpack(np.r_[th[:7], 0.0, 0.0, 0.0, 0.0])
    return th, b0, b1, b2, D, s


def two_stage(data):
    th, *_ = _lmm(data)
    return {"alpha": float(th[10]), "slope": float(th[1]), "treatment": float(th[9])}


def locf(data, meas):
    """meas: (patient index, time, value) arrays, sorted by patient then time."""
    th, *_ = _lmm(data)
    pi, mt, mv = meas
    T, e, d, Z = data["T"], data["e"], data["d"], data["Z"]
    nxt = np.r_[mt[1:], np.inf]
    same = np.r_[pi[1:] == pi[:-1], False]
    end = np.where(same, nxt, T[pi])                  # each value holds until the next visit or exit
    start = mt
    last = np.zeros(len(T))
    last[pi] = mv                                     # last value per patient (sorted order)

    def nll(p):
        ll, lk, g, al = p
        lam, k = np.exp(ll), np.exp(lk)
        Hc = lam * (np.maximum(end, start) ** k - start ** k) * np.exp(g * Z[pi] + al * mv)
        logh = ll + lk + (k - 1) * np.log(T) + g * Z + al * last
        return (-(d * logh).sum() + Hc.sum()) / len(T)
    r = minimize(nll, [np.log(0.02), 0.0, 0.0, 0.3], method="L-BFGS-B", bounds=[(-25, 5), (-2, 2), (-5, 5), (-5, 5)])
    return {"alpha": float(r.x[3]), "slope": float(th[1]), "treatment": float(r.x[2])}


# ------------------------------------------------------------------------------ joint likelihood core
@njit(cache=False)
def _H(t, a_term, c, alpha, kind, k, glx_k, glw2, cuts, rates):
    """Cumulative hazard from 0 to t for trajectory slope c; a_term = gam Z + alpha a (log scale)."""
    if t <= 0.0:
        return 0.0
    if kind == 0:                                   # Weibull: lam k s^(k-1) (lam folded into a_term)
        acc = 0.0
        for g in range(glx_k.shape[0]):
            acc += glw2[g] * np.exp(alpha * c * t * glx_k[g])
        return np.exp(a_term) * t ** k * acc
    acc = 0.0                                       # piecewise constant
    beta = alpha * c
    for q in range(rates.shape[0]):
        lo = cuts[q]
        if lo >= t:
            break
        hi = min(cuts[q + 1], t)
        if abs(beta) < 1e-10:
            acc += rates[q] * (hi - lo)
        else:
            acc += rates[q] * (np.exp(beta * hi) - np.exp(beta * lo)) / beta
    return np.exp(a_term) * acc


@njit(cache=False)
def _logh(t, a_term, a, c, alpha, kind, k, cuts, rates):
    if kind == 0:
        return a_term + np.log(k) + (k - 1.0) * np.log(t) + alpha * c * t
    q = 0
    while q + 1 < rates.shape[0] and t >= cuts[q + 1]:
        q += 1
    return a_term + np.log(rates[q]) + alpha * c * t


@njit(cache=False)
def _core(alpha, gam, b0, b1, b2, loglam, Z, e, T, d, U0, U1, LW, offset, P0, P1, PW, mode, kind, k, glx_k,
          glw2, cuts, rates):
    """mode 0: marginal conditioning (correct); 1: entry ignored; 2: entry handled given u.
    Numerator nodes are per patient (U0, U1, LW: N x Q), denominator nodes shared (P0, P1, PW)."""
    total = 0.0
    for i in range(T.shape[0]):
        f0 = b0 + b2 * Z[i]
        mx = -1e300
        vals = np.empty(U0.shape[1])
        for q in range(U0.shape[1]):
            a = f0 + U0[i, q]
            c = b1 + U1[i, q]
            at = loglam + gam * Z[i] + alpha * a
            v = LW[i, q] - _H(T[i], at, c, alpha, kind, k, glx_k, glw2, cuts, rates)
            if mode == 2:
                v += _H(e[i], at, c, alpha, kind, k, glx_k, glw2, cuts, rates)
            if d[i] > 0:
                v += _logh(T[i], at, a, c, alpha, kind, k, cuts, rates)
            vals[q] = v
            if v > mx:
                mx = v
        acc = 0.0
        for q in range(U0.shape[1]):
            acc += np.exp(vals[q] - mx)
        li = offset[i] + mx + np.log(acc)
        if mode == 0 and e[i] > 0.0:
            mx = -1e300
            vals2 = np.empty(P0.shape[0])
            for q in range(P0.shape[0]):
                a = f0 + P0[q]
                c = b1 + P1[q]
                at = loglam + gam * Z[i] + alpha * a
                v = PW[q] - _H(e[i], at, c, alpha, kind, k, glx_k, glw2, cuts, rates)
                vals2[q] = v
                if v > mx:
                    mx = v
            acc = 0.0
            for q in range(P0.shape[0]):
                acc += np.exp(vals2[q] - mx)
            li -= mx + np.log(acc)
        total += li
    return total


def _gh2(n):
    x, w = roots_hermite(n)
    x, w = np.sqrt(2) * x, w / np.sqrt(np.pi)
    g1, g2 = np.meshgrid(x, x, indexing="ij")
    return g1.ravel(), g2.ravel(), np.log(np.outer(w, w).ravel())


def joint(data, mode=0, quad="adaptive", kind=0, n_post=E.GH_POST, n_prior=E.GH_PRIOR, n_pwc=8):
    """General joint fit. th = [b0, b1, b2, l0, l1, rz, ls, (loglam, logk | 8 log rates), gam, alpha]."""
    Z, e, T, d, N = data["Z"], data["e"], data["T"], data["d"], data["N"]
    z1a, z2a, lwa = _gh2(n_post)
    z1p, z2p, lwp = _gh2(n_prior if quad == "adaptive" else 20)
    if kind == 1:
        ev = np.sort(T[d > 0])
        cuts = np.r_[0.0, np.quantile(ev, np.arange(1, n_pwc) / n_pwc), 1e9]
        n_h = n_pwc
    else:
        cuts = np.zeros(2)
        n_h = 2
    st = data["stats"]

    def unpack(th):
        b0, b1, b2, l0, l1, rz, ls = th[:7]
        hz = th[7:7 + n_h]
        gam, alpha = th[7 + n_h], th[8 + n_h]
        r = np.tanh(rz)
        L = np.array([[np.exp(l0), 0.0], [r * np.exp(l1), np.sqrt(1 - r * r) * np.exp(l1)]])
        return b0, b1, b2, L, np.exp(ls), hz, gam, alpha

    def nll(th):
        b0, b1, b2, L, s, hz, gam, alpha = unpack(th)
        D = L @ L.T
        if kind == 0:
            loglam, k, rates = hz[0], np.exp(hz[1]), np.ones(1)
        else:
            loglam, k, rates = 0.0, 1.0, np.exp(hz)
        P0 = L[0, 0] * z1p
        P1 = L[1, 0] * z1p + L[1, 1] * z2p
        if quad == "adaptive":
            logp, m0, m1, c0, c1, c2 = E.longitudinal(D, s, b0, b1, b2, data)
            U0 = m0[:, None] + c0[:, None] * z1a[None, :]
            U1 = m1[:, None] + c1[:, None] * z1a[None, :] + c2[:, None] * z2a[None, :]
            LW = np.broadcast_to(lwa, U0.shape).copy()
            off = logp
        else:                                      # nodes on the prior, measurement likelihood per node
            f0 = b0 + b2 * Z
            Sr = st["Sy"] - f0 * st["n"] - b1 * st["St"]
            Str = st["Sty"] - f0 * st["St"] - b1 * st["Stt"]
            rr = (st["Syy"] - 2 * (f0 * st["Sy"] + b1 * st["Sty"]) + f0 ** 2 * st["n"] + 2 * f0 * b1 * st["St"]
                  + b1 ** 2 * st["Stt"])
            U0 = np.broadcast_to(P0, (N, len(P0))).copy()
            U1 = np.broadcast_to(P1, (N, len(P1))).copy()
            ss = (rr[:, None] - 2 * U0 * Sr[:, None] - 2 * U1 * Str[:, None] + U0 ** 2 * st["n"][:, None]
                  + 2 * U0 * U1 * st["St"][:, None] + U1 ** 2 * st["Stt"][:, None])
            LW = lwp[None, :] - 0.5 * ss / s ** 2 - st["n"][:, None] * np.log(np.sqrt(2 * np.pi) * s)
            off = np.zeros(N)
        glx_k = GL_X ** (2.0 / k)
        val = _core(alpha, gam, b0, b1, b2, loglam, Z, e, T, d, U0, U1, LW, off, P0, P1, lwp,
                    mode, kind, k, glx_k, 2.0 * GL_X * GL_W, cuts, rates)
        return -val / N if np.isfinite(val) else 1e300

    st0 = E.two_stage_start(data)
    if kind == 0:
        th0 = st0
        bounds = list(E.BOUNDS)
    else:
        base_rate = max(d.sum(), 1.0) / max(T.sum(), 1e-9) * np.exp(-st0[10] * st0[0])
        th0 = np.r_[st0[:7], np.full(n_pwc, np.log(base_rate)), st0[9], st0[10]]
        bounds = list(E.BOUNDS[:7]) + [(-25, 5)] * n_pwc + list(E.BOUNDS[9:])
    lo, hi = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
    r = minimize(nll, np.clip(th0, lo, hi), method="L-BFGS-B", bounds=bounds,
                 options={"maxiter": 2000, "maxfun": 50000, "ftol": 1e-12, "gtol": 1e-7})
    return {"alpha": float(r.x[-1]), "slope": float(r.x[1]), "treatment": float(r.x[-2])}


def reference(data):
    th = E.fit(data, E.two_stage_start(data))
    return {"alpha": float(th[10]), "slope": float(th[1]), "treatment": float(th[9])}


def load_with_meas(data_dir):
    """Reference load() plus the measurement arrays LOCF needs (patient index, time, value; sorted)."""
    import pandas as pd
    data = E.load(data_dir)
    pat = pd.read_csv(f"{data_dir}/patients.csv").sort_values("id").reset_index(drop=True)
    mea = pd.read_csv(f"{data_dir}/measurements.csv")
    pos = pd.Series(np.arange(len(pat)), index=pat["id"].to_numpy())
    pi = pos.loc[mea["id"].to_numpy()].to_numpy()
    order = np.lexsort((mea["time"].to_numpy(), pi))
    return data, (pi[order], mea["time"].to_numpy(float)[order], mea["value"].to_numpy(float)[order])


ESTIMATORS = {
    "reference": lambda data, meas: reference(data),
    "joint_prior_gh": lambda data, meas: joint(data, mode=0, quad="prior"),
    "joint_pwc": lambda data, meas: joint(data, mode=0, kind=1),
    "locf": lambda data, meas: locf(data, meas),
    "two_stage": lambda data, meas: two_stage(data),
    "joint_origin": lambda data, meas: joint(data, mode=1),
    "joint_condb": lambda data, meas: joint(data, mode=2),
}
