"""Prototype core for task 392739: prevalent-cohort natural history with a hidden Markov disease state.

Model
  * Onsets form a stationary Poisson stream in calendar time; at onset the latent state S has law alpha (K <= 3).
  * S is a CTMC with generator Q; while in state k the terminal event ("progression") has hazard h_k.
  * At one calendar date every onset-but-event-free individual is enrolled (prevalent cohort, onset date unknown).
    Entry state law: beta ∝ alpha (Lambda - Q)^{-1}  (length-biased by state-resolved survival).
  * After enrolment: same chain, event hazard h_k, loss-to-follow-up hazard d_k (state dependent), administrative
    censoring at W; marker y ~ N(mu_{S(t)}, sigma^2) at visits 0, delta, 2 delta, ... < exit time.
Target: quantiles of the time from onset to the event for an incident individual, in the absence of loss to follow-up:
  S_inc(t) = alpha exp((Q - Lambda) t) 1.
"""
import numpy as np
from scipy.linalg import expm, solve
from scipy.optimize import brentq


def stationary(Q):
    K = Q.shape[0]
    A = np.vstack([Q.T, np.ones(K)])
    b = np.zeros(K + 1); b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def entry_law(alpha, Q, h):
    M = np.diag(h) - Q                      # Lambda - Q, nonsingular M-matrix when some h_k > 0
    beta = solve(M.T, alpha)                # alpha (Lambda - Q)^{-1}
    return beta / beta.sum()


def surv_inc(t, alpha, Q, h):
    G = Q - np.diag(h)
    return float(alpha @ expm(G * t) @ np.ones(len(h)))


def quantiles_inc(levels, alpha, Q, h):
    out = []
    for p in levels:
        f = lambda t: (1.0 - surv_inc(t, alpha, Q, h)) - p
        hi = 1.0
        while f(hi) < 0:
            hi *= 2.0
        out.append(brentq(f, 1e-9, hi, xtol=1e-12, rtol=1e-13, maxiter=500))
    return np.array(out)


# ------------------------------------------------------------------ simulation
def sim_path(rng, s0, Q, exit_rates, tmax):
    """Simulate the chain from state s0 with per-state exit hazards (array (K, m): m exit types). Returns
    (list of (time, state) segments start times, exit time or None, exit type or None)."""
    K = Q.shape[0]
    t = 0.0
    s = s0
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
            acc2 = acc
            for m in range(exit_rates.shape[1]):
                acc2 += exit_rates[s, m]
                if u < acc2:
                    return segs, t, m
            raise RuntimeError


def state_at(segs, times):
    starts = np.array([a for a, _ in segs]); states = np.array([b for _, b in segs])
    idx = np.searchsorted(starts, times, side="right") - 1
    return states[idx]


def simulate_cohort(rng, n, alpha, Q, h, d, mu, sigma, W, delta):
    """Prevalent cohort of n enrolled individuals. Entry state drawn exactly from beta (the enrolment selects
    event-free individuals from a stationary onset stream; beta is the exact entry law). Returns records."""
    K = len(h)
    beta = entry_law(alpha, Q, h)
    s0 = rng.choice(K, size=n, p=beta)
    rates = np.column_stack([h, d])
    visits = np.arange(0.0, W, delta)
    recs = []
    for i in range(n):
        segs, te, m = sim_path(rng, s0[i], Q, rates, W)
        if te is None:
            texit, kind = W, "censored"
        else:
            texit, kind = te, ("event", "dropout")[m]
        vt = visits[visits < texit]
        st = state_at(segs, vt)
        y = mu[st] + sigma * rng.standard_normal(vt.size)
        recs.append((i + 1, texit, kind, vt, y))
    return recs


def simulate_cohort_from_stream(rng, n_target, alpha, Q, h, d, mu, sigma, W, delta, horizon):
    """Independent check of the entry law: simulate onsets over [-horizon, 0] (stationary stream), run the chain with
    event hazard only until time 0, keep the event-free ones -> their state at 0 should follow beta."""
    K = len(h)
    rates = h[:, None]
    kept = []
    while len(kept) < n_target:
        a = rng.uniform(0, horizon)           # time since onset at enrolment
        s0 = rng.choice(K, p=alpha)
        segs, te, m = sim_path(rng, s0, Q, rates, a)
        if te is None:
            kept.append(state_at(segs, np.array([a]))[0])
    return np.bincount(np.array(kept), minlength=K) / n_target
