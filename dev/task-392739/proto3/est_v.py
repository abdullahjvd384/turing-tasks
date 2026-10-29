"""Two estimators for the v2 candidate (quarter-day bins, exact six-type transfer function with tracing).

  iv   : Poisson quasi-likelihood with E[Y_i(t) | V] = sum_j [R_ij * mu_j V](t), R the detected response to one
         importation (the importation itself detected with pi_symptom); exogenous regressor V only (exact given V,
         whatever the form of eta).
  endog: the v1 winning approach extended: every past detected case is a detected parent (K * C) plus new importations
         at rate mu V (detected directly with pi_symptom, undetected ones propagating through undetected chains);
         eta ignored. Conditions on the past cases, which carry eta: endogenous.

usage: python est_v.py --data-dir D --output F [--method iv|endog]
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import gamma

H_BIN = 0.25


def load(d):
    c = pd.read_csv(f"{d}/cases.csv")
    tr = pd.read_csv(f"{d}/travel.csv")
    s = json.load(open(f"{d}/surveillance.json"))
    return c, tr["volume"].to_numpy(float), s


def setup(c, V, days):
    N = int(np.ceil(days / H_BIN))
    M = 1
    while M < 2 * N:
        M *= 2
    b = np.minimum((c.onset.to_numpy() / H_BIN).astype(int), N - 1)
    g = c.age_group.to_numpy(int)
    C = np.zeros((3, N))
    np.add.at(C, (g, b), 1)
    Vb = np.repeat(V, int(round(1 / H_BIN)))[:N] * H_BIN        # expected importations per bin at mu = 1
    cdf = gamma.cdf(np.arange(M + 1) * H_BIN, 3, scale=2.0)
    gk = np.zeros(M)
    gk[1:] = np.diff(cdf)[:-1]
    return N, M, C, Vb, np.fft.rfft(gk), np.fft.rfft(C, M), np.fft.rfft(Vb, M)


def six_type(A, ps, pt, Gw):
    q = pt + (1 - pt) * ps
    D = np.array([[1 - ps, 1 - q], [ps, q]])                     # [child status, parent status], 0 = undetected
    B = np.kron(D, A)                                            # index d * 3 + i
    Hm = np.linalg.inv(np.eye(6)[None] - B[None] * Gw[:, None, None])
    return Hm


def fit(d, method):
    c, V, s = load(d)
    ps, pt = s["pi_symptom"], s["pi_trace"]
    N, M, C, Vb, Gw, Cw, Vw = setup(c, V, s["days"])
    q = pt + (1 - pt) * ps
    I3 = np.eye(3)

    known = method.endswith("_known")
    if known:                                   # expected importations per group and day are given: mu fixed
        e = pd.read_csv(f"{d}/expected_imports.csv")
        mu_known = e[["g0", "g1", "g2"]].to_numpy().mean(0) / V.mean()

    spl = method.startswith("endogspl")         # generic attack: import term times exp(spline), knots every w days
    if spl:
        w = float(method[len("endogspl"):].split("_")[0])
        knots = np.arange(0, s["days"] + w, w)
        tb = (np.arange(N) + 0.5) * H_BIN
        Bs = np.maximum(0, 1 - np.abs(tb[:, None] - knots[None]) / w)      # hat basis, N x nk
        nk = len(knots)

    def lam(x):
        A = np.exp(x[:9]).reshape(3, 3)
        mu = mu_known if known else np.exp(x[9:12])
        Vw_ = Vw
        if spl:
            Vw_ = np.fft.rfft(Vb * np.exp(Bs @ x[12:12 + nk]), M)
        if method.startswith("iv"):
            Hm = six_type(A, ps, pt, Gw)
            # detected rows (3..5), import enters undetected (cols 0..2) w.p. 1-ps, detected (3..5) w.p. ps
            R = Hm[:, 3:, :3] * (1 - ps) + Hm[:, 3:, 3:] * ps
            F = np.einsum("wij,j,w->iw", R, mu, Vw)
        else:
            Gm = Gw[:, None, None]
            P = ps * (A[None] @ np.linalg.inv(I3[None] - (1 - ps) * A[None] * Gm)) * Gm
            K = q * A[None] * Gm + (1 - q) * (P @ A[None]) * Gm
            F = np.einsum("wij,jw->iw", K, Cw) + ps * mu[:, None] * Vw_[None] \
                + (1 - ps) * np.einsum("wij,j,w->iw", P, mu, Vw_)
        return np.fft.irfft(F, M)[:, :N]

    def nll(x):
        A = np.exp(x[:9]).reshape(3, 3)
        if np.max(np.abs(np.linalg.eigvals(A))) > 0.99:
            return 1e12
        l = np.maximum(lam(x), 1e-12)
        pen = 0.5 * np.sum(np.diff(x[12:]) ** 2) / 0.3 ** 2 if spl else 0.0   # mild roughness prior on log eta
        return float(l.sum() - (C * np.log(l)).sum()) + pen

    best = None
    for a0 in (0.1, 0.25):
        x0 = np.concatenate([np.full(9, np.log(a0)), np.log(np.full(3, C.sum() / (3 * s["days"]) * 0.3))]
                            + ([np.zeros(nk)] if spl else []))
        r = minimize(nll, x0, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-7})
        r = minimize(nll, r.x, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    A = np.exp(best.x[:9]).reshape(3, 3)
    return float(max(abs(np.linalg.eigvals(A))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--method", default="iv")
    a = ap.parse_args()
    json.dump({"reproduction_number": fit(a.data_dir, a.method)}, open(a.output, "w"))
