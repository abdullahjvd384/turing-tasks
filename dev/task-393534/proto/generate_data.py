"""Synthetic photon-by-photon smFRET generator for smfret-photon-kinetics-blinking-disorder.

Generative model (per dataset: one construct, `n_mol` surface-immobilised molecules, continuous donor
excitation, two detection channels, time unit ms, timestamps recorded in whole microseconds):

  * conformation C(t) in {H, L} (high / low FRET), a two-state process with rates
        H -> L : k_HL                      (constant)
        L -> H : k_LH * Z(t)               (dynamic disorder)
    Z(t) is a hidden, piecewise-constant, stationary process per molecule (independent between molecules and of
    everything else) with stationary mean exactly 1, so k_LH is the stationary mean of the L -> H rate.
    Its FORM differs between datasets (`z`):
      - "markov": a finite-state Markov chain on `levels` with generator `gen` (two-level switching, three
        levels, or a nearest-neighbour birth-death chain on a log grid of levels);
      - "redraw": a value drawn uniformly from fixed `atoms` at the times of a Poisson process of mean spacing
        `dwell` (a continuous, gamma-shaped spread of levels);
      - "semi": a semi-Markov process: a value from `vals` with probabilities `probs` at every renewal, gamma
        distributed holding times (shape `shape`, mean `dwell`), so not memoryless.
    Levels are rescaled so that the stationary (time) mean is exactly 1; every level lies in [0.2, 4].
  * acceptor photophysics A(t) in {bright, dark}, independent of C and Z: bright periods are exponential with
    mean `bright` ms; dark periods are i.i.d. from a law whose FORM differs between datasets (`dark`: exponential,
    two-exponential mixture, lognormal, gamma), conditioned on being at most DARK_MAX = 30 ms (rejection).
  * photons: a Poisson process of constant rate lambda_m per molecule (uniform in `lam`), whatever the state
    (the total detected rate does not depend on C or A); each photon is detected in the acceptor channel with
    probability eps_H, eps_L (acceptor bright, conformation H, L) or eps_D (acceptor dark), else in the donor
    channel. Arrival times are floored to whole microseconds.
  * record: from a stationary start (every process is run from t = -BURN ms) for a duration T_m =
    min(100 + Exp(T_mean), 2000) ms, ended by donor photobleaching, independent of everything.

Truth (tests/data/ground_truth.json): the generating k_HL and k_LH (per ms) of each hidden dataset, known by
construction; nothing is fitted and the oracle plays no part. With numpy 1.26.4 a run reproduces every file
byte for byte (fixed per-dataset seeds).

usage: python3 generate_data.py <task_dir>   (writes <task_dir>/environment/data/dataset_*/ and
                                              <task_dir>/tests/data/hidden_*/ + ground_truth.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

TICK = 0.001          # ms per recorded time unit (1 us)
BURN = 1000.0         # ms of burn-in before every record (stationary start)
DARK_MAX = 30.0       # ms, longest possible dark period


def _stationary(G):
    n = G.shape[0]
    A = np.vstack([G.T, np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def _birth_death(levels, rate):
    n = len(levels)
    G = np.zeros((n, n))
    for i in range(n - 1):
        G[i, i + 1] = G[i + 1, i] = rate
    np.fill_diagonal(G, -G.sum(1))
    return G


def normalise_z(z):
    """Rescale the levels so that the stationary mean is exactly 1."""
    z = dict(z)
    if z["kind"] == "markov":
        lv = np.asarray(z["levels"], float)
        z["levels"] = lv / (_stationary(np.asarray(z["gen"], float)) @ lv)
    elif z["kind"] == "redraw":
        a = np.asarray(z["atoms"], float)
        z["atoms"] = a / a.mean()
    elif z["kind"] == "semi":
        v = np.asarray(z["vals"], float)
        z["vals"] = v / (np.asarray(z["probs"], float) @ v)
    return z


def z_path(z, rng, T):
    """Change times (first = -BURN) and levels of one molecule's Z on [-BURN, T]."""
    t = -BURN
    times, levels = [], []
    if z["kind"] == "markov":
        lv = z["levels"]; G = np.asarray(z["gen"], float)
        s = rng.choice(len(lv), p=_stationary(G).clip(0) / _stationary(G).clip(0).sum())
        while t < T:
            times.append(t); levels.append(lv[s])
            out = -G[s, s]
            t += rng.exponential(1.0 / out)
            p = G[s].clip(0); p[s] = 0.0
            s = rng.choice(len(lv), p=p / p.sum())
    elif z["kind"] == "redraw":
        while t < T:
            times.append(t); levels.append(z["atoms"][rng.integers(len(z["atoms"]))])
            t += rng.exponential(z["dwell"])
    elif z["kind"] == "semi":
        while t < T:
            times.append(t); levels.append(z["vals"][rng.choice(len(z["vals"]), p=z["probs"])])
            t += rng.gamma(z["shape"], z["dwell"] / z["shape"])
    return np.asarray(times), np.asarray(levels)


def dark_draw(law, rng):
    while True:
        k = law["kind"]
        if k == "exp":
            x = rng.exponential(law["mean"])
        elif k == "mix":
            x = rng.exponential(law["means"][rng.choice(len(law["w"]), p=law["w"])])
        elif k == "lognorm":
            x = np.exp(rng.normal(np.log(law["median"]), law["sigma"]))
        elif k == "gamma":
            x = rng.gamma(law["shape"], law["mean"] / law["shape"])
        else:
            raise ValueError(k)
        if x <= DARK_MAX:
            return x


def molecule(p, z, rng, T):
    zt, zl = z_path(z, rng, T)
    # conformation, event-driven inside the pieces of Z (memoryless, so restarting at a change is exact)
    c = int(rng.random() < 0.5)          # 0 = H, 1 = L; the burn-in makes the start stationary
    t = -BURN
    ct, cs = [t], [c]
    zi = 0
    while t < T:
        rate = p["kHL"] if c == 0 else p["kLH"] * zl[zi]
        nxt = zt[zi + 1] if zi + 1 < len(zt) else np.inf
        dt = rng.exponential(1.0 / rate)
        if t + dt < nxt:
            t += dt; c = 1 - c
            ct.append(t); cs.append(c)
        else:
            t = nxt; zi += 1
    at, av = [], []
    t = -BURN; a = 0                      # 0 = bright, 1 = dark
    while t < T:
        at.append(t); av.append(a)
        t += rng.exponential(p["bright"]) if a == 0 else dark_draw(p["dark"], rng)
        a = 1 - a
    ct, cs, at, av = map(np.asarray, (ct, cs, at, av))
    lam = rng.uniform(*p["lam"])
    n = rng.poisson(lam * T)
    ticks = np.floor(np.sort(rng.uniform(0.0, T, n)) / TICK).astype(np.int64)
    tq = ticks * TICK
    cc = cs[np.searchsorted(ct, tq, side="right") - 1]
    aa = av[np.searchsorted(at, tq, side="right") - 1]
    eps = np.where(aa == 1, p["epsD"], np.where(cc == 0, p["epsH"], p["epsL"]))
    chan = (rng.random(n) < eps).astype(np.int64)
    return ticks, chan, int(np.floor(T / TICK))


def simulate(p, seed):
    rng = np.random.default_rng(seed)
    z = normalise_z(p["z"])
    mols = []
    for _ in range(p["n_mol"]):
        T = min(100.0 + rng.exponential(p["T_mean"]), 2000.0)
        mols.append(molecule(p, z, rng, T))
    return mols


def write(mols, d, prefix=""):
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{prefix}photons.csv", "w", newline="\n") as fh:
        fh.write("molecule,time_us,channel\n")
        for m, (ticks, chan, _) in enumerate(mols, 1):
            fh.write("".join(f"{m},{t},{c}\n" for t, c in zip(ticks.tolist(), chan.tolist())))
    with open(d / f"{prefix}molecules.csv", "w", newline="\n") as fh:
        fh.write("molecule,duration_us\n")
        for m, (_, _, dur) in enumerate(mols, 1):
            fh.write(f"{m},{dur}\n")
