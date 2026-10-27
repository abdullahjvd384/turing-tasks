"""Structurally independent correct method for task 394683 (calibration comparator; graded by replay).

python3 comparator.py --data-dir <DIR> --output <FILE>

Same stated model as the reference, different numerics and estimator:
  * forward law: the modulated diffusion is replaced by a continuous-time Markov chain on a lattice of cells
    (Scharfetter-Gummel exponential-fitting rates, reflecting far upstream, absorbing at the detector); the
    state-resolved first-passage density matrices are the absorption fluxes of exp(G t), obtained by uniform time
    stepping with one matrix exponential of the lattice generator per segment (no Laplace transform, no root selection);
  * estimator: three-state maximum likelihood of the joint law of the three segment times (strong Markov property at
    the passages), Nelder-Mead from a moment start, with the lattice densities interpolated in time;
  * prediction: the quantiles at the query distance are read from a Monte Carlo simulation of the fitted model
    (100,000 particles, exact exponential dwell times, Euler-Maruyama with Brownian-bridge crossing correction).
"""
import argparse
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np                     # noqa: E402
from scipy.optimize import minimize    # noqa: E402

K = 3
NCELL = 100
LEVELS = np.array([0.1, 0.5, 0.9])
T0 = time.time()


def unpack(th):
    v = np.exp(th[:K])
    rates = np.exp(th[K:K + K * (K - 1)])
    Q = np.zeros((K, K))
    pos = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[pos]
                pos += 1
        Q[i, i] = -Q[i].sum()
    return v, Q, float(np.exp(th[-1]))


def stationary(Q):
    A = np.vstack([Q.T, np.ones(K)])
    b = np.zeros(K + 1)
    b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def lattice_densities(tgrid, L, v, Q, D, back=0.6, nsteps=1500):
    """State-resolved first-passage density matrices F_L(t)[i, j] on tgrid from the lattice chain: the probability
    row vectors of the K start cells are propagated on a uniform time grid by repeated multiplication with
    P = expm(G dt) (one matrix exponential per call; stable, unlike an eigendecomposition of the non-normal G), the
    absorption flux of state j is p(last cell of j) * forward rate of j, and the flux is interpolated at tgrid."""
    from scipy.linalg import expm
    n = NCELL
    h = (L + back) / n
    m = int(round(back / h - 0.5))
    dim = K * n
    G = np.zeros((dim, dim))
    fwd = np.zeros(K)
    idx = np.arange(n)
    for k in range(K):
        pe = v[k] * h / D
        a = D / h ** 2 * pe / (1.0 - np.exp(-pe))      # forward rate (Scharfetter-Gummel)
        b = D / h ** 2 * pe / (np.exp(pe) - 1.0)       # backward rate
        fwd[k] = a
        base = k * n
        G[base + idx[:-1], base + idx[1:]] += a
        G[base + idx[1:], base + idx[:-1]] += b
        G[base + idx, base + idx] -= a                 # leaving forward (last cell: into the absorber)
        G[base + idx[1:], base + idx[1:]] -= b         # leaving backward (cell 0 reflects)
    for i in range(K):
        for j in range(K):
            G[i * n:(i + 1) * n, j * n:(j + 1) * n] += Q[i, j] * np.eye(n)
    tmax = float(tgrid[-1]) * 1.02
    dt = tmax / nsteps
    P = expm(G * dt)
    last = np.array([j * n + n - 1 for j in range(K)])
    p = np.zeros((K, dim))
    for i in range(K):
        p[i, i * n + m] = 1.0
    times = np.arange(nsteps + 1) * dt
    flux = np.zeros((nsteps + 1, K, K))
    flux[0] = p[:, last] * fwd[None, :]
    for step in range(1, nsteps + 1):
        p = p @ P
        flux[step] = p[:, last] * fwd[None, :]
    out = np.empty((len(tgrid), K, K))
    for i in range(K):
        for j in range(K):
            out[:, i, j] = np.interp(tgrid, times, flux[:, i, j])
    return np.maximum(out, 1e-300)


class Lik:
    def __init__(self, segs, taus, n_grid=200):
        self.segs, self.taus = segs, taus
        self.grids, self.idx, self.frac = [], [], []
        for j in range(3):
            tj = taus[:, j]
            g = np.unique(np.concatenate([np.geomspace(tj.min() * 0.8, tj.max() * 1.25, 60),
                                          np.quantile(tj, np.linspace(0, 1, n_grid - 60))]))
            i = np.clip(np.searchsorted(g, tj) - 1, 0, len(g) - 2)
            self.grids.append(g)
            self.idx.append(i)
            self.frac.append((tj - g[i]) / (g[i + 1] - g[i]))

    def nll(self, th):
        try:
            v, Q, D = unpack(th)
            if np.any(v > 5) or D > 1 or np.any(np.exp(th[K:-1]) > 60):
                return 1e30
            pi0 = np.maximum(stationary(Q), 0.0)
            a = None
            for j in range(3):
                logf = np.log(lattice_densities(self.grids[j], self.segs[j], v, Q, D))
                i, w = self.idx[j], self.frac[j][:, None, None]
                F = np.exp((1 - w) * logf[i] + w * logf[i + 1])
                a = np.einsum("i,nij->nj", pi0, F) if a is None else np.einsum("ni,nij->nj", a, F)
            dens = a.sum(axis=1)
            if np.any(~np.isfinite(dens)) or np.any(dens <= 0):
                return 1e30
            return -np.log(dens).sum()
        except (np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e30


def simulate(n, L, v, Q, D, rng, dt=2e-3):
    """Monte Carlo first-passage times at distance L of n particles of the fitted model."""
    pi0 = np.maximum(stationary(Q), 0.0)
    pi0 /= pi0.sum()
    rates = -np.diag(Q)
    P = Q / rates[:, None]
    np.fill_diagonal(P, 0.0)
    cumP = np.cumsum(P, axis=1)
    out = np.zeros(n)
    x = np.zeros(n)
    st = rng.choice(K, size=n, p=pi0)
    next_sw = rng.exponential(1.0 / rates[st])
    alive = np.ones(n, bool)
    sd = np.sqrt(2.0 * D * dt)
    step = 0
    t = 0.0
    while alive.any():
        sw = alive & (next_sw <= t)
        if sw.any():
            ids = np.nonzero(sw)[0]
            new = np.minimum((rng.random(ids.size)[:, None] > cumP[st[ids]]).sum(axis=1), K - 1)
            st[ids] = new
            next_sw[ids] = t + rng.exponential(1.0 / rates[new])
        xold = x.copy()
        x = x + v[st] * dt + sd * rng.standard_normal(n)
        step += 1
        t = step * dt
        crossed = alive & (x >= L)
        below = alive & ~crossed
        if below.any():
            pc = np.exp(-(L - xold[below]) * (L - x[below]) / (D * dt))
            crossed[np.nonzero(below)[0][rng.random(pc.shape) < pc]] = True
        if crossed.any():
            ids = np.nonzero(crossed)[0]
            out[ids] = t
            alive[ids] = False
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    query = json.load(open(os.path.join(a.data_dir, "query.json")))
    dets = np.array(query["detector_distances"], float)
    Lq = float(query["query_distance"])
    arr = np.loadtxt(os.path.join(a.data_dir, "arrivals.csv"), delimiter=",", skiprows=1)
    times = arr[:, 1:4]
    taus = np.column_stack([times[:, 0], times[:, 1] - times[:, 0], times[:, 2] - times[:, 1]])
    segs = np.diff(np.concatenate([[0.0], dets]))
    lik = Lik(segs, taus)
    # moment start: velocities spread around the mean velocity of the slowest and fastest tenth of the particles
    tot = times[:, 2]
    v_fast, v_mid, v_slow = dets[2] / np.quantile(tot, [0.05, 0.5, 0.95])
    rate = 1.5 / tot.mean()
    th0 = np.concatenate([np.log([v_fast, v_mid, v_slow]), np.full(K * (K - 1), np.log(rate)), [np.log(0.02)]])
    res = minimize(lik.nll, th0, method="Nelder-Mead",
                   options={"maxfev": 450, "xatol": 1e-5, "fatol": 1e-4, "adaptive": True})
    print(f"[comparator] stage 1 nll {res.fun:.3f} ({res.nfev} evaluations, {time.time() - T0:.0f} s)", file=sys.stderr, flush=True)
    res = minimize(lik.nll, res.x, method="Nelder-Mead",
                   options={"maxfev": 250, "xatol": 1e-6, "fatol": 1e-6, "adaptive": True})
    v, Q, D = unpack(res.x)
    print(f"[comparator] stage 2 nll {res.fun:.3f}; v={v.round(4).tolist()} D={D:.5f} rates={(-np.diag(Q)).round(4).tolist()} "
          f"({time.time() - T0:.0f} s)", file=sys.stderr, flush=True)
    rng = np.random.default_rng(394683)
    sim = simulate(100_000, Lq, v, Q, D, rng)
    q = np.quantile(sim, LEVELS)
    print(f"[comparator] quantiles at {Lq}: {q.round(4).tolist()} ({time.time() - T0:.0f} s)", file=sys.stderr, flush=True)
    with open(a.output, "w") as fh:
        json.dump({"t10": float(q[0]), "t50": float(q[1]), "t90": float(q[2])}, fh)


if __name__ == "__main__":
    main()
