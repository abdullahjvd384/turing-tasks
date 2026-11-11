"""Class-edge attack (CLAUDE.md "Identifiability": attack the stated class at its edge). Two specifications at the
edges of what the instruction allows, simulated with the task's own generator (tests/generate_data.py), written as
<out>/<name>_k<r>/{trades.csv, record.csv, truth.json} for the reference (evalv.py grades them).

edge_kernel: every c_j = 2 s (the power-law kernel at its steepest inside 2 s), gamma at both bounds (0.4 / 0.9 / 0.4),
  fast law end-loaded (log-normal, median 0.35 s) so hedges reach the end of the fast window, legs front-loaded
  (truncated exponential, scale 0.1 s) so legs and hedges share the same lags, level at the stated spread and
  correlation bounds (jump level, sd of log 0.76 -> SD 0.89 x mean, regime mean 1200 s -> corr = exp(-u/1200)),
  daily profile at the generated maximum; Bs and Bf scaled by one factor to rho(A) = 0.74 (to_radius).
edge_burst: leg-count variance at the stated bound (geometric, mean 5 legs per burst, burst share 0.25 -> variance
  9.69 per decision including zeros; P(n > 15) = 3.5 % of bursts), legs mostly on other instruments, end-loaded leg
  delays (beta(4, 1) on the window), two-peak fast law, fast share 0.71 on every column, log-OU level at the
  spread bound, rho(A) = 0.74.
Every spec is checked against the stated bounds before it is simulated (assertions below); exogenous rates are
chosen so that every file has 32,000-45,000 trades (asserted after simulation).

usage: python edge_specs.py <task_dir> <out_dir> [realisations=1]
"""
import json
import sys
from pathlib import Path

import numpy as np

TASK, OUT = Path(sys.argv[1]), Path(sys.argv[2])
NREAL = int(sys.argv[3]) if len(sys.argv) > 3 else 1
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

EDGE = {
    "edge_kernel": dict(
        seed=9101, Bs=[[.22, .05, .03], [.05, .20, .05], [.03, .05, .22]],
        Bf=[[.05, .08, .06], [.07, .05, .08], [.06, .07, .05]], c=[2, 2, 2], g=[.4, .9, .4],
        fast=dict(form="lognorm", med=.35, sdl=.3), m=[.00078, .00078, .00078],
        day=dict(a1=[0.4, 0.4, 0.4], p1=[15, 15, 15], a2=[0.1, 0.1, 0.1], p2=[4, 4, 4]),
        level=dict(form="jump", sd=.76, tau=1200),
        burst=dict(p=.30, law="poisson", nu=2.0, mix=G._rows([[8, 1, 1], [1, 8, 1], [1, 1, 8]]),
                   delay="exp", scale=.1)),
    "edge_burst": dict(
        seed=9102, Bs=[[.05, .02, .02], [.02, .05, .02], [.02, .02, .05]],
        Bf=[[.06, .08, .08], [.08, .06, .08], [.08, .08, .06]], c=[6, 10, 15], g=[.6, .7, .8],
        fast=dict(form="twopeak", med1=.035, med2=.3, sdl=.3, w1=.5), m=[.00064, .00064, .00064],
        day=dict(a1=[0.3, 0.3, 0.3], p1=[14, 15, 16], a2=[0.075, 0.075, 0.075], p2=[3, 6, 9]),
        level=dict(form="logou", sd=.76, tau=2200),
        burst=dict(p=.25, law="geom", nmean=5.0, mix=G._rows([[2, 4, 4], [4, 2, 4], [4, 4, 2]]),
                   delay="beta", a=4.0, b=1.0)),
}


def to_radius(s, target=0.74):
    """Scale Bs and Bf by one factor so that rho(A) = target (A is linear in B)."""
    k = target / float(max(abs(np.linalg.eigvals(G.matrices(s)[2]))))
    return dict(s, Bs=(np.asarray(s["Bs"]) * k).round(5).tolist(), Bf=(np.asarray(s["Bf"]) * k).round(5).tolist())


EDGE = {n: to_radius(s) for n, s in EDGE.items()}


def check(name, s):
    B, M, A = G.matrices(s)
    rho = float(max(abs(np.linalg.eigvals(A))))
    mu, var = G.legs_moments(s["burst"])
    p = s["burst"]["p"]
    var0 = p * (var + mu * mu) - (p * mu) ** 2          # number of legs per decision, zeros included
    h = np.arange(0, 24, 1 / 60)
    worst = 0.0
    for i in range(3):
        sh = G.day_shape(h, s["day"], i)
        worst = max(worst, max(sh[k:k + 61].max() / sh[k:k + 61].min() for k in range(len(h) - 60)))
    sd = s["level"]["sd"]
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    u = np.arange(30.0, 50000.0)
    if s["level"]["form"] == "logou":
        rx = np.exp(-10.0 * np.ceil(u / 10.0) / s["level"]["tau"])
        corr = (np.exp(sd * sd * rx) - 1.0) / (np.exp(sd * sd) - 1.0)
    else:
        corr = np.exp(-u / s["level"]["tau"])
    margin = float((corr - (1.0 - u / 1200.0)).min())
    assert rho <= 0.75 and var0 <= 10.0 and worst <= 1.3 and cv <= 0.9 and margin >= -1e-12, name
    assert all(2 <= c <= 20 for c in s["c"]) and all(.4 <= g <= .9 for g in s["g"]), name
    return dict(rho=round(rho, 4), leg_var_with_zeros=round(var0, 3), hour_ratio=round(float(worst), 3),
                level_cv=round(cv, 3), corr_margin=round(margin, 4))


for name, spec in EDGE.items():
    info = check(name, spec)
    for r in range(NREAL):
        s = dict(spec, seed=spec["seed"] + 1000 * r)
        T, I, K = G.simulate(s, np.random.default_rng(s["seed"]))
        T, I, K = np.asarray(T), np.asarray(I), np.asarray(K)
        d = OUT / f"{name}_k{r}"
        assert 32000 <= len(T) <= 45000, (name, r, len(T))
        G.write_dataset(d, T, I)
        tr = G.truth_record(s, T, I, K)
        (d / "truth.json").write_text(json.dumps(tr, indent=1), encoding="utf-8", newline="\n")
        print(name, r, info, "trades", len(T), "fast share", [round(x, 3) for x in tr["fast_share"]], flush=True)
