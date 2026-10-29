"""The v1 winning approach adapted to the v2 data (science controls): a Poisson quasi-likelihood on quarter-day bins
with the exact first-moment conditional intensity of the thinned six-type process given the observed history (both
roster models solved v1 this way), with importations at rate mu_i V(t) and mu free.

  conditional_intensity    every past detected case is a detected parent (tracing kernel), new importations at rate
                           mu V (detected directly with pi_symptom, undetected ones propagating through undetected
                           chains); eta ignored. Conditions on the past cases, which carry eta: endogenous.
  conditional_spline_<w>   the same with a flexible importation factor: mu V(t) exp(s(t)), s piecewise linear with
                           knots every w days (7 or 30) under a mild roughness prior, fitted jointly with A and mu.

usage: python conditional.py <method> --data-dir D --output F
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                     # noqa: E402
import pandas as pd                    # noqa: E402
from scipy.optimize import minimize    # noqa: E402
from scipy.stats import gamma          # noqa: E402

H_BIN = 0.25


def fit(d, method):
    c = pd.read_csv(f"{d}/cases.csv")
    V = pd.read_csv(f"{d}/travel.csv")["volume"].to_numpy(float)
    s = json.load(open(f"{d}/surveillance.json"))
    ps, pt = s["pi_symptom"], s["pi_trace"]
    q = pt + (1 - pt) * ps
    N = int(np.ceil(s["days"] / H_BIN))
    M = 1
    while M < 2 * N:
        M *= 2
    b = np.minimum((c.onset.to_numpy() / H_BIN).astype(int), N - 1)
    C = np.zeros((3, N))
    np.add.at(C, (c.age_group.to_numpy(int), b), 1)
    Vb = np.repeat(V, int(round(1 / H_BIN)))[:N] * H_BIN
    cdf = gamma.cdf(np.arange(M + 1) * H_BIN, 3, scale=2.0)
    gk = np.zeros(M)
    gk[1:] = np.diff(cdf)[:-1]
    Gm = np.fft.rfft(gk)[:, None, None]
    Cw = np.fft.rfft(C, M)
    Vw = np.fft.rfft(Vb, M)
    I3 = np.eye(3)
    spl = method.startswith("conditional_spline_")
    nk = 0
    if spl:
        w = float(method.rsplit("_", 1)[1])
        knots = np.arange(0, s["days"] + w, w)
        tb = (np.arange(N) + 0.5) * H_BIN
        Bs = np.maximum(0, 1 - np.abs(tb[:, None] - knots[None]) / w)
        nk = len(knots)

    def lam(x):
        A = np.exp(x[:9]).reshape(3, 3)
        mu = np.exp(x[9:12])
        Vx = np.fft.rfft(Vb * np.exp(Bs @ x[12:12 + nk]), M) if spl else Vw
        P = ps * (A[None] @ np.linalg.inv(I3[None] - (1 - ps) * A[None] * Gm)) * Gm
        K = q * A[None] * Gm + (1 - q) * (P @ A[None]) * Gm
        F = np.einsum("wij,jw->iw", K, Cw) + ps * mu[:, None] * Vx[None] + (1 - ps) * np.einsum("wij,j,w->iw", P, mu, Vx)
        return np.fft.irfft(F, M)[:, :N]

    def nll(x):
        A = np.exp(x[:9]).reshape(3, 3)
        if np.max(np.abs(np.linalg.eigvals(A))) > 0.99:
            return 1e12
        l = np.maximum(lam(x), 1e-12)
        pen = 0.5 * np.sum(np.diff(x[12:]) ** 2) / 0.3 ** 2 if spl else 0.0
        return float(l.sum() - (C * np.log(l)).sum()) + pen

    best = None
    for a0 in (0.1, 0.25):
        x0 = np.concatenate([np.full(9, np.log(a0)), np.log(np.full(3, C.sum() / (3 * s["days"]) * 0.3)), np.zeros(nk)])
        r = minimize(nll, x0, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-7})
        r = minimize(nll, r.x, method="L-BFGS-B", options={"maxiter": 3000, "ftol": 1e-13, "gtol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    return float(max(abs(np.linalg.eigvals(np.exp(best.x[:9]).reshape(3, 3)))))


METHODS = {"conditional_intensity": lambda d: fit(d, "conditional_intensity"),
           "conditional_spline_7": lambda d: fit(d, "conditional_spline_7"),
           "conditional_spline_30": lambda d: fit(d, "conditional_spline_30")}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("method")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    json.dump({"reproduction_number": METHODS[a.method](a.data_dir)}, open(a.output, "w"))
