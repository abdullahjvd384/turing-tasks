"""Independent comparator (task 392739, v2): time-domain state-space quasi-likelihood (Kalman filter).

Structurally different from the reference (a frequency-domain Whittle likelihood with a free importation-noise
spectrum): this method works in the time domain with an explicit dynamic model of every component.

The gamma serial interval (shape 3, rate r = 0.5 per day) is the impulse response of three exponential stages, so the
expected offspring rate of the six-type process is linear in a state Z (three stage filters per type) driven by the
arrivals. Daily steps. State s = (Z: 18, eta: 1); eta is a latent AR(1) on the daily scale (mean 1), the importation
factor; importations of group i on day k arrive at rate mu_i V_k eta_k (undetected share 1 - pi_symptom). Arrivals of a
day: detected ones are the observed counts y_k (3 detected types), undetected ones are latent with Poisson variance.
Gaussian quasi-likelihood of y_k given the past (Kalman filter, Poisson observation variance at the predicted mean).
Parameters: log A (9), log mu (3), logit phi, log sigma of eta: 14, L-BFGS from two starts.

usage: python comparator.py --data-dir D --output F
"""
import argparse
import json
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np                       # noqa: E402
import pandas as pd                      # noqa: E402
from numba import njit                   # noqa: E402
from scipy.linalg import expm            # noqa: E402
from scipy.optimize import minimize      # noqa: E402

K = 3
R_STAGE = 0.5          # shape 3 / mean 6 days


def stage_maps(h=1.0):
    M = np.array([[-R_STAGE, 0, 0], [R_STAGE, -R_STAGE, 0], [0, R_STAGE, -R_STAGE]])
    Phi = expm(M * h)
    # an arrival uniformly placed in the step: average of expm(M s) e1 over s in [0, h]
    ss = np.linspace(0, h, 201)
    Gam = np.mean([expm(M * s)[:, 0] for s in ss], axis=0)
    return Phi, Gam


@njit(cache=False)
def kf_nll(Y, Vd, A, mu, phi, sig, ps, pt, Phi, Gam):
    n = Y.shape[0]
    D = np.array([[1 - ps, 1 - pt], [ps, pt]])
    B = np.zeros((6, 6))
    for a in range(2):
        for b in range(2):
            for i in range(3):
                for j in range(3):
                    B[a * 3 + i, b * 3 + j] = D[a, b] * A[i, j]
    ns = 19
    # lambda = c_k * eta + R_STAGE * B @ z3 ; z3 of type t sits at index 3 t + 2
    Lz = np.zeros((6, ns))
    for a in range(6):
        for t in range(6):
            Lz[a, 3 * t + 2] = R_STAGE * B[a, t]
    m = np.zeros(ns)
    m[18] = 1.0
    P = np.zeros((ns, ns))
    P[18, 18] = sig * sig / max(1 - phi * phi, 1e-6)
    # rough start: stationary mean of the stage filters at the average importation rate
    lam0 = np.zeros(6)
    for i in range(3):
        lam0[i] = (1 - ps) * mu[i]
        lam0[3 + i] = ps * mu[i]
    tot = np.linalg.solve(np.eye(6) - B, lam0)
    for t in range(6):
        for q in range(3):
            m[3 * t + q] = tot[t] / R_STAGE
            P[3 * t + q, 3 * t + q] = tot[t] / R_STAGE
    nll = 0.0
    Fm = np.zeros((ns, ns))
    for k in range(n):
        c = np.zeros(6)
        for i in range(3):
            c[i] = (1 - ps) * mu[i] * Vd[k]
            c[3 + i] = ps * mu[i] * Vd[k]
        L = Lz.copy()
        for a in range(6):
            L[a, 18] = c[a]
        lam = L @ m
        for a in range(6):
            if lam[a] < 1e-9:
                lam[a] = 1e-9
        Ld = L[3:6]
        yhat = lam[3:6]
        S = Ld @ P @ Ld.T
        for i in range(3):
            S[i, i] += yhat[i]
        Si = np.linalg.inv(S)
        r = Y[k] - yhat
        sign, ld = np.linalg.slogdet(S)
        nll += 0.5 * (ld + r @ Si @ r)
        Kg = P @ Ld.T @ Si
        m = m + Kg @ r
        P = P - Kg @ S @ Kg.T
        # propagate: Z' = Phi Z + Gam * (y_detected + undetected arrivals), eta' = 1 + phi (eta - 1) + e
        lu = L[0:3] @ m
        Fm[:, :] = 0.0
        for t in range(6):
            for q in range(3):
                for qq in range(3):
                    Fm[3 * t + q, 3 * t + qq] = Phi[q, qq]
        Fm[18, 18] = phi
        for i in range(3):                       # undetected arrivals of type i (state-dependent mean)
            for q in range(3):
                for s_ in range(ns):
                    Fm[3 * i + q, s_] += Gam[q] * L[i, s_]
        mn = Fm @ m
        mn[18] += 1 - phi
        for i in range(3):                       # detected arrivals: observed counts
            for q in range(3):
                mn[3 * (3 + i) + q] += Gam[q] * Y[k, i]
        Pn = Fm @ P @ Fm.T
        for i in range(3):
            v = max(lu[i], 1e-9)
            for q in range(3):
                for qq in range(3):
                    Pn[3 * i + q, 3 * i + qq] += Gam[q] * Gam[qq] * v
        Pn[18, 18] += sig * sig
        m, P = mn, 0.5 * (Pn + Pn.T)
    return nll


def fit(d):
    c = pd.read_csv(f"{d}/cases.csv")
    V = pd.read_csv(f"{d}/travel.csv")["volume"].to_numpy(float)
    s = json.load(open(f"{d}/surveillance.json"))
    ps = s["pi_symptom"]
    pt = s["pi_trace"] + (1 - s["pi_trace"]) * ps
    n = len(V)
    Y = np.zeros((n, K))
    np.add.at(Y, (np.minimum(c.onset.to_numpy().astype(int), n - 1), c.age_group.to_numpy(int)), 1)
    Phi, Gam = stage_maps()

    def f(x):
        A = np.exp(x[:9]).reshape(3, 3)
        if max(abs(np.linalg.eigvals(np.kron(np.array([[1 - ps, 1 - pt], [ps, pt]]), A)))) >= 0.995:
            return 1e12
        v = kf_nll(Y, V, A, np.exp(x[9:12]), 1 / (1 + np.exp(-x[12])), np.exp(x[13]), ps, pt, Phi, Gam)
        return v if np.isfinite(v) else 1e12

    best = None
    rate = Y.mean(0)
    for a0 in (0.08, 0.2):
        x0 = np.concatenate([np.full(9, np.log(a0)), np.log(np.maximum(rate, 1e-3) / ps * 0.4), [1.0, np.log(0.3)]])
        r = minimize(f, x0, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-12, "gtol": 1e-7})
        if best is None or r.fun < best.fun:
            best = r
    return float(max(abs(np.linalg.eigvals(np.exp(best.x[:9]).reshape(3, 3)))))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    json.dump({"reproduction_number": fit(a.data_dir)}, open(a.output, "w"))
