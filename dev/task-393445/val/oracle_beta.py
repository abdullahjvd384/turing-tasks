"""Diagnostic: how well is beta identified with the TRUE reply structure? (PROJECT_LOG section 7)

Re-simulates a realisation with exactly the generator's random stream (same calls in the same order), recording
for every reply its parent and every call's salience, then fits (c, gamma, beta) by maximum likelihood of the reply
delays given (a) the true parents and true saliences and (b) the true parents with the salience integrated over its
empirical law on the reference grid (the reference's marginal likelihood). Light: seconds per realisation.

usage: python oracle_beta.py SPEC OFFSET [SPEC OFFSET ...]
"""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "tests"))
sys.path.insert(0, str(ROOT / "tasks" / "task-393445" / "solution"))
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

import estimate as e  # noqa: E402
import generate_data as g  # noqa: E402


def simulate_labelled(spec, rng):
    """generate_data.simulate with parent and salience bookkeeping (identical random stream)."""
    A = np.asarray(spec["A"], float)
    beta = spec["beta"]
    t_all, sp_all, cause_all, par_all = [], [], [], []
    for i in range(g.NSP):
        for t0 in g.spontaneous(rng, spec, i):
            t_all.append(t0); sp_all.append(i); cause_all.append(0); par_all.append(-1)
            if rng.uniform() < spec["burst"]["p"]:
                k = g.burst_size(rng, spec["burst"])
                kinds = rng.choice(g.NSP, k, p=spec["burst"]["mix"][i])
                head = len(t_all) - 1
                for r, d in zip(kinds, g.burst_delays(rng, spec["burst"], k)):
                    if t0 + d < g.T_END:
                        t_all.append(t0 + d); sp_all.append(int(r)); cause_all.append(1); par_all.append(head)
    nu_all = np.zeros(10 ** 6)
    gen = list(range(len(t_all)))
    while gen:
        nus = g.draw_salience(rng, spec["sal"], len(gen))
        nxt = []
        for idx, nu in zip(gen, nus):
            nu_all[idx] = nu
            j, tp = sp_all[idx], t_all[idx]
            if nu <= 0.0:
                continue
            scale = spec["c"][j] * nu ** (-beta)
            for i in range(g.NSP):
                k = rng.poisson(nu * A[i, j])
                if k == 0:
                    continue
                for d in g.reply_delays(rng, scale, spec["gam"][j], k):
                    if tp + d < g.T_END:
                        t_all.append(tp + d); sp_all.append(i); cause_all.append(2); par_all.append(idx)
                        nxt.append(len(t_all) - 1)
        gen = nxt
    n = len(t_all)
    return (np.round(np.asarray(t_all), 3), np.asarray(sp_all), np.asarray(cause_all), np.asarray(par_all),
            nu_all[:n])


def fit_true_nu(lag, jsrc, nusrc):
    x0 = np.r_[np.log([6.0] * 3), np.zeros(3), 0.25]
    bnds = [(np.log(2), np.log(20))] * 3 + [(np.log(.7), np.log(1.5))] * 3 + [(0.0, 0.5)]
    # reference's conditional likelihood written inline: delays beyond MIN_LAT, scale c nu^-beta
    def f(x):
        a = np.exp(x[jsrc]) * nusrc ** (-x[6]); gg = np.exp(x[3 + jsrc])
        z = 1.0 - (1.0 + e.SPAN / a) ** (-gg)
        return -np.sum(np.log(gg / a / z) - (1.0 + gg) * np.log1p(lag / a))
    return minimize(f, x0, method="L-BFGS-B", bounds=bnds).x[6]


def main(pairs):
    for name, off in pairs:
        spec = g.SPECS[name]
        t, sp, cause, par, nu = simulate_labelled(spec, np.random.default_rng(spec["seed"] + 1000 * off))
        rep = np.nonzero((cause == 2) & (t < g.T_END))[0]
        lag = t[rep] - t[par[rep]] - e.MIN_LAT
        lag = np.maximum(lag, 0.0)
        b_true_nu = fit_true_nu(lag, sp[par[rep]], nu[par[rep]])
        # marginal: true parents, salience integrated over the empirical law on the grid
        idx = np.abs(e.GRID[None, :] - nu[:, None]).argmin(1)
        pi = np.bincount(idx, minlength=e.GRID.size) / len(idx)
        o = np.argsort(par[rep], kind="stable"); kid = rep[o]
        cnt = np.bincount(par[rep], minlength=len(t))
        parents = np.nonzero(cnt > 0)[0]
        ptr = np.r_[0, np.cumsum(cnt[parents])].astype(np.int64)
        lagk = np.maximum(t[kid] - t[par[kid]] - e.MIN_LAT, 0.0)
        colsum = np.asarray(spec["A"]).sum(0)
        x0 = np.r_[np.log([6.0] * 3), np.zeros(3), 0.25]
        bnds = [(np.log(2), np.log(20))] * 3 + [(np.log(.7), np.log(1.5))] * 3 + [(0.0, 0.5)]
        res = minimize(e.marginal_nll, x0, args=(sp[parents], cnt[parents].astype(np.int64), ptr, lagk,
                                                 np.log(np.maximum(pi, 1e-300)), e.GRID, colsum),
                       method="L-BFGS-B", jac=True, bounds=bnds)
        print(f"{name:17s} k{off} beta_true {spec['beta']:.2f}  true-nu fit {b_true_nu:.3f}  "
              f"true-parents marginal fit {res.x[6]:.3f}  replies {len(rep)}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main([(a[i], int(a[i + 1])) for i in range(0, len(a), 2)])
