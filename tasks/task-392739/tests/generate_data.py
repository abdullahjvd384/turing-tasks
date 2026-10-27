"""Generate the development datasets and the hidden datasets (with their ground truth) of task 392739.

usage: python3 generate_data.py --env-out <dir> --tests-out <dir>

Every dataset is simulated from the model stated in instruction.md. Onsets of a chronic condition form a stationary
Poisson stream in calendar time. At onset an individual's unrecorded disease state is drawn from the onset law alpha
(K <= 3 states); the state then follows a continuous-time Markov chain with generator Q, and while the state is k the
progression event has the constant hazard h_k. On one screening date every individual with onset before that date
and no progression yet is enrolled (a prevalent cohort; the onset dates are unknown). The onset rate r (per month) is
given to the solver (design.json); the number of enrolled individuals is therefore Poisson with mean r m, where m is
the mean time from onset to progression of an incident individual (prevalence = incidence x mean duration). Because enrolment selects the
progression-free individuals of a stationary stream, the state at enrolment has the law
    beta = alpha (Lambda - Q)^{-1} / (alpha (Lambda - Q)^{-1} 1),    Lambda = diag(h),
the expected state-resolved occupation time from onset (derived in closed form; checked against a simulated
stream in solution/evidence/truth_mc_check.txt). After enrolment the chain continues; the progression hazard is h_k,
loss to follow-up has the state-dependent hazard d_k, and follow-up stops at the window W. The marker is measured at
the visits 0, delta, 2 delta, ... (before the exit) as mu_{S(t)} + sigma * N(0, 1), independently across visits.
The scored quantities are the 0.1, 0.5 and 0.9 quantiles of the time from onset to progression of an INCIDENT
individual (state at onset ~ alpha) in the absence of loss to follow-up:
    S_inc(t) = alpha exp((Q - Lambda) t) 1,
computed EXACTLY from the generating parameters (matrix exponential, root finding). The truth is therefore known by
construction; nothing is estimated from the simulated cohort.
All randomness comes from numpy's PCG64 generator with a fixed seed per dataset, so the files are reproduced byte
for byte (times rounded to 4 decimals, marker values to 4 decimals, quantiles to 10 significant digits).
"""
import argparse
import json
import os

import numpy as np
from scipy.linalg import expm, solve
from scipy.optimize import brentq

LEVELS = (0.1, 0.5, 0.9)
EXIT_NAMES = ("progression", "dropout", "censored")

# name, seed, alpha (onset law), Q (generator rows), h (progression hazards), d (dropout hazards), mu (marker means),
# sigma (marker sd), W (follow-up window, months), delta (visit interval, months), n (target mean cohort size: the onset
# rate is r = n / m with m the mean incident progression time, and the cohort size is drawn as Poisson(r m))
SPECS = [
    ("dataset_1", 39273901, [0.80, 0.20], [[-0.03, 0.03], [0.02, -0.02]], [0.15, 0.010], [0.010, 0.030],
     [2.0, 0.0], 0.7, 24.0, 3.0, 6000),
    ("dataset_2", 39273902, [0.60, 0.30, 0.10], [[-0.05, 0.03, 0.02], [0.02, -0.05, 0.03], [0.01, 0.03, -0.04]],
     [0.20, 0.04, 0.005], [0.005, 0.02, 0.05], [3.0, 1.5, 0.0], 0.6, 30.0, 3.0, 6000),
    ("dataset_3", 39273903, [0.30, 0.70], [[-0.03, 0.03], [0.02, -0.02]], [0.03, 0.20], [0.04, 0.01],
     [-1.0, 1.0], 0.8, 24.0, 2.0, 6000),
    ("hidden_1", 39273911, [0.80, 0.20], [[-0.02, 0.02], [0.02, -0.02]], [0.20, 0.010], [0.010, 0.030],
     [1.5, 0.0], 0.6, 36.0, 2.0, 8000),
    ("hidden_2", 39273912, [0.60, 0.30, 0.10], [[-0.04, 0.03, 0.01], [0.02, -0.05, 0.03], [0.01, 0.03, -0.04]],
     [0.20, 0.04, 0.005], [0.004, 0.015, 0.045], [2.5, 1.0, -0.5], 0.5, 36.0, 2.0, 8000),
    ("hidden_3", 39273913, [0.25, 0.75], [[-0.02, 0.02], [0.03, -0.03]], [0.03, 0.20], [0.04, 0.008],
     [0.0, 2.0], 0.9, 24.0, 2.0, 7000),
    ("hidden_4", 39273914, [0.50, 0.45, 0.05], [[-0.03, 0.02, 0.01], [0.01, -0.03, 0.02], [0.005, 0.015, -0.02]],
     [0.25, 0.05, 0.004], [0.010, 0.030, 0.060], [1.0, 2.5, 4.0], 0.7, 30.0, 3.0, 9000),
    ("hidden_5", 39273915, [0.85, 0.15], [[-0.03, 0.03], [0.02, -0.02]], [0.25, 0.008], [0.010, 0.040],
     [0.0, 1.5], 0.5, 30.0, 2.0, 8000),
    ("hidden_6", 39273916, [0.15, 0.25, 0.60], [[-0.03, 0.02, 0.01], [0.015, -0.035, 0.02], [0.01, 0.02, -0.03]],
     [0.004, 0.03, 0.15], [0.035, 0.012, 0.006], [3.5, 2.0, 0.5], 0.8, 30.0, 3.0, 8000),
]


# ---------------------------------------------------------------- exact laws
def stationary(Q):
    K = Q.shape[0]
    A = np.vstack([Q.T, np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def entry_law(alpha, Q, h):
    """State law at enrolment of a prevalent cohort drawn from a stationary onset stream: alpha (Lambda - Q)^{-1},
    normalised (Lambda - Q is a nonsingular M-matrix whenever some h_k > 0)."""
    beta = solve((np.diag(h) - Q).T, alpha)
    return beta / beta.sum()


def mean_inc(alpha, Q, h):
    """Mean time from onset to progression of an incident individual (no loss to follow-up): alpha (Lambda - Q)^{-1} 1."""
    return float(alpha @ solve(np.diag(h) - Q, np.ones(len(h))))


def surv_inc(t, alpha, Q, h):
    return float(alpha @ expm((Q - np.diag(h)) * t) @ np.ones(len(h)))


def quantiles_inc(levels, alpha, Q, h):
    out = []
    for p in levels:
        f = lambda t: (1.0 - surv_inc(t, alpha, Q, h)) - p
        hi = 1.0
        while f(hi) < 0:
            hi *= 2.0
        out.append(brentq(f, 1e-9, hi, xtol=1e-13, rtol=1e-14, maxiter=1000))
    return np.array(out)


# ---------------------------------------------------------------- simulation (exact, Gillespie)
def sim_path(rng, s0, Q, exit_rates, tmax):
    """Chain from state s0 with per-state exit hazards exit_rates (K, m). Returns (segments [(start, state)],
    exit time or None, exit type or None); exits after tmax are not generated."""
    K = Q.shape[0]
    t, s = 0.0, s0
    segs = [(0.0, s)]
    while True:
        tot = -Q[s, s] + exit_rates[s].sum()
        dt = rng.exponential(1.0 / tot)
        if t + dt >= tmax:
            return segs, None, None
        t += dt
        u = rng.random() * tot
        acc = 0.0
        for j in range(K):
            if j == s:
                continue
            acc += Q[s, j]
            if u < acc:
                s = j
                segs.append((t, s))
                break
        else:
            for m in range(exit_rates.shape[1]):
                acc += exit_rates[s, m]
                if u < acc:
                    return segs, t, m
            return segs, t, exit_rates.shape[1] - 1       # rounding guard


def state_at(segs, times):
    starts = np.array([a for a, _ in segs])
    states = np.array([b for _, b in segs])
    idx = np.searchsorted(starts, times, side="right") - 1
    return states[idx]


def simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta):
    """n enrolled individuals: entry state ~ beta (exact law of the enrolled, see module docstring), then the chain
    with progression hazard h and dropout hazard d until the exit or the window W; marker at 0, delta, ... < exit."""
    K = len(h)
    beta = entry_law(alpha, Q, h)
    s0 = rng.choice(K, size=n, p=beta)
    rates = np.column_stack([h, d])
    visits = np.arange(0.0, W - 1e-9, delta)
    recs = []
    for i in range(n):
        segs, te, m = sim_path(rng, s0[i], Q, rates, W)
        if te is None:
            texit, kind = W, 2
        else:                                   # written with 4 decimals: keep a recorded exit strictly inside (0, W)
            texit, kind = min(max(te, 1e-4), W - 1e-4), m
        vt = visits[visits < texit]
        st = state_at(segs, vt)
        y = mu[st] + sigma * rng.standard_normal(vt.size)
        recs.append((i + 1, texit, kind, vt, y))
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env-out", required=True)
    ap.add_argument("--tests-out", required=True)
    args = ap.parse_args()
    truth = {}
    for name, seed, alpha, Q, h, d, mu, sigma, W, delta, n in SPECS:
        alpha = np.array(alpha, float)
        Q = np.array(Q, float)
        h = np.array(h, float)
        d = np.array(d, float)
        mu = np.array(mu, float)
        rng = np.random.default_rng(seed)
        m = mean_inc(alpha, Q, h)
        rate = float(f"{n / m:.4g}")                       # onset rate (per month), given to the solver
        n = int(rng.poisson(rate * m))                     # cohort size: Poisson(rate x mean incident duration)
        recs = simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta)
        hidden = name.startswith("hidden_")
        out = os.path.join(args.tests_out if hidden else args.env_out, name)
        os.makedirs(out, exist_ok=True)
        prefix = "hidden_" if hidden else ""
        with open(os.path.join(out, prefix + "followup.csv"), "w", newline="\n") as fh:
            fh.write("patient,exit_time,exit_type\n")
            for pid, texit, kind, vt, y in recs:
                fh.write(f"{pid},{texit:.4f},{EXIT_NAMES[kind]}\n")
        with open(os.path.join(out, prefix + "marker.csv"), "w", newline="\n") as fh:
            fh.write("patient,visit_time,value\n")
            for pid, texit, kind, vt, y in recs:
                for t, v in zip(vt, y):
                    fh.write(f"{pid},{t:.4f},{v:.4f}\n")
        design = {"follow_up_window": float(W), "visit_interval": float(delta), "onset_rate": rate,
                  "levels": [float(x) for x in LEVELS]}
        with open(os.path.join(out, prefix + "design.json"), "w", newline="\n") as fh:
            json.dump(design, fh)
            fh.write("\n")
        if hidden:
            q = quantiles_inc(LEVELS, alpha, Q, h)
            truth[name] = {"t10": float(f"{q[0]:.10g}"), "t50": float(f"{q[1]:.10g}"), "t90": float(f"{q[2]:.10g}"),
                           "parameters": {"onset_law": alpha.tolist(), "generator": Q.tolist(),
                                          "progression_hazards": h.tolist(), "dropout_hazards": d.tolist(),
                                          "marker_means": mu.tolist(), "marker_sd": float(sigma),
                                          "entry_law": [float(f"{p:.10g}") for p in entry_law(alpha, Q, h)],
                                          "stationary": [float(f"{p:.10g}") for p in stationary(Q)],
                                          "follow_up_window": float(W), "visit_interval": float(delta),
                                          "onset_rate": rate, "mean_incident_duration": float(f"{m:.10g}"), "enrolled": n}}
        print(name, "done", flush=True)
    os.makedirs(args.tests_out, exist_ok=True)
    with open(os.path.join(args.tests_out, "ground_truth.json"), "w", newline="\n") as fh:
        json.dump(truth, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main()
