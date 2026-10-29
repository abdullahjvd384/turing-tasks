"""Generic attack on the superspreading-variance target (what a strong agent would write without the exact theory):
R and A from the winners' first-moment fit; importation level from Gaussian-smoothed flagged importations; V by
simulation matching: simulate the stated model (gamma infectiousness, tracing, symptom detection) for a grid of V and
match the variance-to-mean ratio of weekly counts of the non-imported detected cases.

usage: python attack_ss.py --data-dir D --output F [--bw days]
"""
import argparse
import json
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "models"))
import opus_v1  # noqa: E402


def stat(t_local, days):
    w = np.bincount((t_local // 7).astype(int), minlength=int(days // 7) + 1)[:int(days // 7)]
    return w.var() / w.mean()


def simulate(A, mu_path, V, ps, pt, rng, days):
    """mu_path: (n_days, 3) expected importations per day and group. Returns detected non-imported onset times."""
    t_all, g_all, d_all = [], [], []
    for i in range(3):
        n = rng.poisson(mu_path[:, i])
        t = np.repeat(np.arange(len(n)), n) + rng.random(n.sum())
        t_all.append(t)
        g_all.append(np.full(len(t), i))
    t = np.concatenate(t_all)
    g = np.concatenate(g_all)
    det = rng.random(len(t)) < ps
    q = pt + (1 - pt) * ps
    out = []
    while len(t):
        nu = rng.gamma(1 / V, V, len(t)) if V > 0 else np.ones(len(t))
        tn, gn, dn = [], [], []
        for i in range(3):
            m = rng.poisson(nu * A[i, g])
            tc = np.repeat(t, m) + rng.gamma(3.0, 2.0, m.sum())
            dp = np.repeat(det, m)
            dc = rng.random(len(tc)) < np.where(dp, q, ps)
            keep = tc < days
            tn.append(tc[keep])
            gn.append(np.full(keep.sum(), i))
            dn.append(dc[keep])
        t, g, det = np.concatenate(tn), np.concatenate(gn), np.concatenate(dn)
        out.append(t[det])
    return np.concatenate(out) if out else np.zeros(0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--bw", type=float, default=7.0)
    a = ap.parse_args()
    s = json.load(open(f"{a.data_dir}/surveillance.json"))
    df = pd.read_csv(f"{a.data_dir}/cases.csv")
    days, ps, pt = s["days"], s["pi_symptom"], s["pi_trace"]
    R, A = opus_v1.fit(df, days, ps, pt)
    imp = df[df.imported == 1]
    n = int(days)
    I = np.zeros((n, 3))
    np.add.at(I, (np.minimum(imp.onset.to_numpy().astype(int), n - 1), imp.age_group.to_numpy()), 1)
    mu_path = np.maximum(gaussian_filter1d(I, a.bw, axis=0, mode="reflect"), 0) / ps
    obs = stat(df[df.imported == 0].onset.to_numpy(), days)
    rng = np.random.default_rng(1)
    grid = [0.0, 0.5, 1, 2, 3, 4, 6, 8, 12]
    sims = [np.mean([stat(simulate(A, mu_path, V, ps, pt, rng, days), days) for _ in range(3)]) for V in grid]
    sims = np.maximum.accumulate(np.asarray(sims))
    V = float(np.interp(obs, sims, grid)) if obs > sims[0] else 0.0
    json.dump({"reproduction_number": float(R), "infectiousness_variance": V, "stat_obs": obs,
               "stat_sims": [float(x) for x in sims]}, open(a.output, "w"))


if __name__ == "__main__":
    main()
