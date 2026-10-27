"""Generate the development datasets and the hidden datasets (with their ground truth) of task 394683.

usage: python3 generate_data.py --env-out <dir> --tests-out <dir>

Every dataset is simulated from the model stated in instruction.md: independent particles injected at position 0
at time 0 move along a channel with velocity v_k while their unrecorded internal state is k (a continuous-time
Markov chain with generator Q on K <= 3 states, started from its stationary law) plus Brownian motion with
diffusivity D (the same in every state). Three detectors at distances L1 < L2 < L3 record each particle's first
arrival time. The scored quantities are the 0.1, 0.5 and 0.9 quantiles of the first arrival time at a farther
distance L_q, computed EXACTLY from the generating parameters: the Laplace transform of the state-resolved
first-passage law over a distance L is Psi_L(s) = W exp(-Theta L) W^-1, where (D theta^2 I + theta V + Q - s I) w = 0
and Theta holds the K roots with Re theta > 0 (backward equation D u'' + V u' + (Q - s I) u = 0, u(L) = I, bounded
as x -> -inf); the distribution function is inverted numerically (Euler algorithm of Abate & Whitt) and the
quantiles found by bisection. The truth is therefore known by construction from the parameters; nothing is
estimated from the simulated arrivals. The arrival times themselves come from an Euler-Maruyama simulation with
step DT, exact exponential dwell times (switches applied at the first step boundary after each dwell ends) and a
Brownian-bridge correction for crossings inside a step.
All randomness comes from numpy's PCG64 generator with a fixed seed per dataset, so the files are reproduced byte
for byte (arrival times are rounded to 6 decimals, quantiles to 10 significant digits).
"""
import argparse
import json
import os
from math import comb

import numpy as np

DT = 2.0e-4             # Euler-Maruyama step of the data simulation
LEVELS = (0.1, 0.5, 0.9)

# name, seed, velocities per state, generator Q (rows), diffusivity D, detector distances, query distance, particles
SPECS = [
    ("dataset_1", 39468301, [1.00, 0.30], [[-0.20, 0.20], [0.30, -0.30]], 0.020, [1.0, 2.5, 5.0], 50.0, 20000),
    ("dataset_2", 39468302, [1.40, 0.80, 0.25], [[-0.60, 0.40, 0.20], [0.50, -0.80, 0.30], [0.15, 0.35, -0.50]],
     0.010, [0.8, 2.0, 4.0], 60.0, 20000),
    ("dataset_3", 39468303, [0.60, 0.20], [[-0.08, 0.08], [0.12, -0.12]], 0.040, [1.5, 3.0, 6.0], 40.0, 20000),
    ("hidden_1", 39468311, [1.20, 0.40], [[-0.25, 0.25], [0.15, -0.15]], 0.015, [1.0, 2.0, 4.5], 45.0, 18000),
    ("hidden_2", 39468312, [1.60, 0.90, 0.30], [[-0.30, 0.20, 0.10], [0.25, -0.45, 0.20], [0.10, 0.30, -0.40]],
     0.030, [0.7, 1.8, 3.6], 55.0, 22000),
    ("hidden_3", 39468313, [0.80, 0.25], [[-0.10, 0.10], [0.40, -0.40]], 0.008, [1.2, 2.4, 6.0], 48.0, 20000),
    ("hidden_4", 39468314, [1.10, 0.55, 0.20], [[-1.20, 0.80, 0.40], [0.60, -0.90, 0.30], [0.20, 0.60, -0.80]],
     0.050, [0.6, 1.5, 3.0], 60.0, 25000),
    ("hidden_5", 39468315, [0.50, 0.15], [[-0.12, 0.12], [0.08, -0.08]], 0.012, [1.4, 3.5, 7.0], 70.0, 16000),
    ("hidden_6", 39468316, [1.50, 0.70, 0.35], [[-0.15, 0.10, 0.05], [0.05, -0.20, 0.15], [0.10, 0.10, -0.20]],
     0.020, [0.9, 2.2, 5.5], 75.0, 20000),
]


# ---------------------------------------------------------------- exact first-passage law (Laplace domain)
def stationary(Q):
    K = Q.shape[0]
    A = np.vstack([Q.T, np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def psi(s, L, v, Q, D):
    """Psi_L(s) = E[exp(-s T_L); state at arrival | start state] for an array of complex s: shape (n, K, K)."""
    s = np.asarray(s, dtype=complex)
    K = len(v)
    n = s.shape[0]
    A = np.zeros((n, 2 * K, 2 * K), dtype=complex)        # companion form of the quadratic eigenproblem
    A[:, :K, K:] = np.eye(K)
    A[:, K:, :K] = -(Q[None, :, :] - s[:, None, None] * np.eye(K)[None]) / D
    A[:, K:, K:] = -np.diag(v)[None] / D
    lam, vec = np.linalg.eig(A)
    idx = np.argsort(-lam.real, axis=1)[:, :K]             # the K roots with Re theta > 0 (Re s > 0)
    theta = np.take_along_axis(lam, idx, axis=1)
    W = np.take_along_axis(vec[:, :K, :], idx[:, None, :], axis=2)
    E = np.exp(-theta * L)
    return np.einsum("nik,nk,nkj->nij", W, E, np.linalg.inv(W))


def invert(fhat, t, A=22.0, N=24, M=14):
    """Inverse Laplace transform at times t by the Euler algorithm (Abate & Whitt 1995): nodes
    s_k = (A + 2 pi i k) / (2 t), k = 0..N+M (Re s > 0), binomial averaging of the partial sums S_N..S_{N+M}."""
    t = np.asarray(t, dtype=float)
    k = np.arange(N + M + 1)
    s = (A + 2j * np.pi * k[None, :]) / (2 * t[:, None])
    vals = fhat(s.ravel()).reshape(s.shape).real
    terms = ((-1.0) ** k)[None, :] * vals
    terms[:, 0] *= 0.5
    partial = np.cumsum(terms, axis=1)
    w = np.array([comb(M, j) for j in range(M + 1)], dtype=float) / 2.0 ** M
    return np.exp(A / 2) / t * (partial[:, N:N + M + 1] @ w)


def fpt_cdf(t, L, v, Q, D, pi0):
    """Distribution function of the first arrival time at distance L (start: position 0, state ~ pi0)."""
    return invert(lambda s: np.einsum("i,nij->n", pi0, psi(s, L, v, Q, D)) / s, t)


def quantiles(levels, L, v, Q, D, pi0, tol=1e-11):
    levels = np.asarray(levels, float)
    vbar = float(pi0 @ v)
    lo = np.full(levels.shape, 1e-6)
    hi = np.full(levels.shape, 60.0 * L / vbar)
    for _ in range(300):
        mid = 0.5 * (lo + hi)
        up = fpt_cdf(mid, L, v, Q, D, pi0) < levels
        lo = np.where(up, mid, lo)
        hi = np.where(up, hi, mid)
        if np.all(hi - lo < tol * hi):
            break
    return 0.5 * (lo + hi)


# ---------------------------------------------------------------- data simulation
def simulate(n, L_list, v, Q, D, rng, dt=DT):
    """First arrival times of n independent particles at each detector distance in L_list: array (n, len(L_list))."""
    K = len(v)
    pi0 = stationary(Q)
    rates = -np.diag(Q)
    P = Q / rates[:, None]
    np.fill_diagonal(P, 0.0)
    cumP = np.cumsum(P, axis=1)
    Ls = np.asarray(L_list, float)
    out = np.zeros((n, len(Ls)))
    x = np.zeros(n)
    st = rng.choice(K, size=n, p=pi0)
    next_sw = rng.exponential(1.0 / rates[st])
    nxt = np.zeros(n, int)                                 # index of the next detector per particle
    alive = np.ones(n, bool)
    sd = np.sqrt(2.0 * D * dt)
    t = 0.0
    step = 0
    while alive.any():
        sw = alive & (next_sw <= t)
        if sw.any():
            ids = np.nonzero(sw)[0]
            u = rng.random(ids.size)
            new = (u[:, None] > cumP[st[ids]]).sum(axis=1)
            new = np.minimum(new, K - 1)
            st[ids] = new
            next_sw[ids] = t + rng.exponential(1.0 / rates[new])
        xold = x.copy()
        noise = rng.standard_normal(n)
        x = x + v[st] * dt + sd * noise
        step += 1
        t = step * dt
        target = Ls[np.minimum(nxt, len(Ls) - 1)]
        crossed = alive & (x >= target)
        below = alive & ~crossed
        if below.any():                                    # Brownian-bridge crossing inside the step
            a = target[below] - xold[below]
            b = target[below] - x[below]
            pcross = np.exp(-a * b / (D * dt))
            hit = rng.random(pcross.shape) < pcross
            crossed[np.nonzero(below)[0][hit]] = True
        if crossed.any():
            ids = np.nonzero(crossed)[0]
            out[ids, nxt[ids]] = t
            nxt[ids] += 1
            alive[ids] = nxt[ids] < len(Ls)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-out", required=True)
    ap.add_argument("--tests-out", required=True)
    args = ap.parse_args()
    truth = {}
    for name, seed, v, Q, D, dets, Lq, n in SPECS:
        v = np.array(v, float)
        Q = np.array(Q, float)
        pi0 = stationary(Q)
        rng = np.random.default_rng(seed)
        arr = simulate(n, dets, v, Q, D, rng)
        hidden = name.startswith("hidden_")
        d = os.path.join(args.tests_out if hidden else args.env_out, name)
        os.makedirs(d, exist_ok=True)
        prefix = "hidden_" if hidden else ""
        with open(os.path.join(d, prefix + "arrivals.csv"), "w", newline="\n") as fh:
            fh.write("particle,t1,t2,t3\n")
            for i in range(n):
                fh.write(f"{i + 1},{arr[i, 0]:.6f},{arr[i, 1]:.6f},{arr[i, 2]:.6f}\n")
        query = {"detector_distances": [float(x) for x in dets], "query_distance": float(Lq),
                 "levels": [float(x) for x in LEVELS]}
        with open(os.path.join(d, prefix + "query.json"), "w", newline="\n") as fh:
            json.dump(query, fh)
            fh.write("\n")
        if hidden:
            q = quantiles(LEVELS, Lq, v, Q, D, pi0)
            truth[name] = {"t10": float(f"{q[0]:.10g}"), "t50": float(f"{q[1]:.10g}"), "t90": float(f"{q[2]:.10g}"),
                           "parameters": {"velocities": v.tolist(), "generator": Q.tolist(), "diffusivity": D,
                                          "stationary": [float(f"{p:.10g}") for p in pi0],
                                          "detector_distances": [float(x) for x in dets],
                                          "query_distance": float(Lq), "particles": n}}
        print(name, "done", flush=True)
    os.makedirs(args.tests_out, exist_ok=True)
    with open(os.path.join(args.tests_out, "ground_truth.json"), "w", newline="\n") as fh:
        json.dump(truth, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
