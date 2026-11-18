"""Generated ranges that README.md and instruction.md cite (superseded-reaction-reflexivity, #404488), measured from
the generator specifications (tests/generate_data.py SPECS), the shipped files (development and hidden) and the
hidden specifications re-simulated with their seeds (the generator's latent labels: decisions, parents, liveness).
Lines marked [OK] / [FAIL] check a number the instruction states; the other lines report measured ranges to quote.
usage: python facts.py > facts.txt (from any directory)"""
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

T_END = G.N_DAYS * G.DAY
ok_all = True


def check(label, ok, detail=""):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {label}: {detail}")


def shape_ratio(amp, peak, window_steps):
    """Largest max/min of the daily shape over any window of window_steps 6-s steps."""
    h = np.arange(0, 48 * 600 + 1) / 600.0
    v = G.day_shape(h, amp, peak)
    return max(v[k:k + window_steps + 1].max() / v[k:k + window_steps + 1].min() for k in range(0, 24 * 600))


def corr_margin(lev, u0=30.0):
    """min over u >= u0 of corr(L(t), L(t+u)) - (1 - u/1200) for the stationary level, and the corr at u = u0."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    u = np.r_[np.arange(u0, 3000.0, 1.0), np.arange(3000.0, 20000.0, 50.0)]
    if form == "jump":                     # fresh independent values at Poisson changes: corr = P(no change in u)
        c = np.exp(-u / tau)
    elif form == "semimarkov":             # stationary renewal, gamma(3) regimes of mean tau: P(no renewal in u)
        x = np.linspace(0.0, 40.0 * tau, 400001)
        sf = stats.gamma(3.0, scale=tau / 3.0).sf(x)
        tail = np.cumsum(sf[::-1])[::-1] * (x[1] - x[0])
        c = np.interp(u, x, tail) / tau
    else:                                  # log-OU constant on a 10-s grid: grid lag at most u + 10 s
        lag = u + 10.0
        c = (np.exp(sd * sd * np.exp(-lag / tau)) - 1.0) / (np.exp(sd * sd) - 1.0)
    return float((c - (1.0 - u / 1200.0)).min()), float(c[0])


def semimarkov_early_margin(tau, n=20000, seed=1):
    """The semi-Markov level starts with a regime change at -3 h (generator burn-in), so its renewal process is not
    exactly stationary on the first hours of the record. corr(L(t), L(t+u)) = P(no regime change in (t, t+u]) (fresh
    independent values per regime); Monte Carlo over n renewal paths, t on a grid of the first 12 hours, 30 <= u <=
    1200 s (for u > 1200 s the bound 1 - u/1200 is negative). Returns min over (t, u) of P - (1 - u/1200) minus
    3 Monte Carlo standard errors."""
    rng = np.random.default_rng(seed)
    horizon = 12 * 3600.0 + 1200.0 + G.BURN
    k = int(horizon / tau * 3) + 40
    ren = np.cumsum(rng.gamma(3.0, tau / 3.0, (n, k)), axis=1) - G.BURN       # change times after the one at -BURN
    worst = np.inf
    for t in np.arange(0.0, 12 * 3600.0 + 1, 900.0):
        nxt = np.where(ren > t, ren, np.inf).min(axis=1)                     # first change after t
        for u in np.arange(30.0, 1201.0, 30.0):
            p = float(np.mean(nxt > t + u))
            se = np.sqrt(max(p * (1 - p), 1e-12) / n)
            worst = min(worst, p - 3 * se - (1.0 - u / 1200.0))
    return worst


def kernel_cdf(s, c, g):
    """Truncated Lomax delay law shifted by the 0.05-s latency (0.05 <= s <= 600.05 s): probability of a delay <= s."""
    return float(G.lomax_cdf(s, c, g))


def legs_moments(bl):
    pmf = G.legs_pmf(bl)
    n = np.arange(1, G.NLEG_MAX + 1)
    m1 = bl["p"] * float(np.sum(n * pmf)); m2 = bl["p"] * float(np.sum(n * n * pmf))
    return m1, m2 - m1 * m1, int(n[pmf > 0].min()), int(n[pmf > 0].max())


print("== constants of the generator")
check("record of 30 days (2592000 s)", G.N_DAYS == 30 and all(s["days"] == 30 for s in G.SPECS.values()) and T_END == 2592000.0,
      f"N_DAYS {G.N_DAYS}")
check("burst window 0.01-2 s, at most 12 further trades", (G.LEG_LO, G.LEG_HI, G.NLEG_MAX) == (0.01, 2.0, 12),
      (G.LEG_LO, G.LEG_HI, G.NLEG_MAX))
check("reaction latency 0.05 s, kernel support 0.05-600.05 s", (G.LAT, G.CUT) == (0.05, 600.0), (G.LAT, G.CUT))

print("\n== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("\n== per specification (development and hidden)")
agg = {k: [] for k in ("shp1h", "shp10", "cv", "k2", "k60", "rho", "c", "g", "tau", "p", "En", "Var", "stay",
                        "share", "eps", "delta")}
_es = importlib.util.spec_from_file_location("edges", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                     "edge_specs.py"))
ES = importlib.util.module_from_spec(_es); _es.loader.exec_module(ES)
for name, s in list(G.SPECS.items()) + [("edge/" + k, v) for k, v in ES.EDGE.items()]:
    shp1h = max(shape_ratio(a, p, 600) for a, p in zip(s["amp"], s["peak"]))
    shp10 = max(shape_ratio(a, p, 100) for a, p in zip(s["amp"], s["peak"]))
    lc, ld = s["level"]["common"], s["level"]["idio"]
    sd = float(np.sqrt(lc["sd"] ** 2 + ld["sd"] ** 2))       # log-sd of L_i = C D_i (independent log-normal factors)
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    share = lc["sd"] ** 2 / sd ** 2                           # common share of the log-variance = corr of log levels
    mc, c30c = corr_margin(lc); md, c30d = corr_margin(ld)
    marg, c30 = min(mc, md), min(c30c, c30d)
    eps, delta = s["recog"]["eps"], s["recog"]["delta"]
    bl = s["burst"]
    En, var, nlo, nhi = legs_moments(bl)
    k2 = [kernel_cdf(2.0, c, g) for c, g in zip(s["c"], s["g"])]
    k60 = [kernel_cdf(60.0, c, g) for c, g in zip(s["c"], s["g"])]
    rho = float(np.max(np.abs(np.linalg.eigvals(G.trade_matrix(s)))))
    mix = np.asarray(bl["mix"], float)
    for k, v in (("shp1h", shp1h), ("shp10", shp10), ("cv", cv), ("rho", rho), ("tau", lc["tau"]),
                 ("p", bl["p"]), ("En", En), ("Var", var), ("stay", float(np.diag(mix).min())), ("share", share),
                 ("eps", eps), ("delta", delta)):
        agg[k].append(v)
    agg["k2"] += k2; agg["k60"] += k60; agg["c"] += list(s["c"]); agg["g"] += list(s["g"])
    print(f"{name:17s} | shape {shp1h:.3f} / {shp10:.4f} | {lc['form']:10s} CV {cv:.3f} common share {share:.2f} "
          f"| eps {eps:.2f} delta {delta:.2f} | corr margin "
          f"{marg:+.4f} (corr(30 s) {c30:.4f}) | burst p {bl['p']:.2f} ({bl['law']}), E n {En:.2f}, Var {var:.2f}, "
          f"n {nlo}-{nhi} | kernel mass <= 2 s {min(k2):.3f}-{max(k2):.3f} | rho(A) {rho:.3f}")
    check(f"{name}: corr(X(t), X(t+u)) >= 1 - u/1200 for every u >= 30 s, both factors (stationary)", marg >= 0,
          f"margin {marg:+.4f}")
    check(f"{name}: 0 <= eps <= 0.5 and 0 <= delta <= 0.15", 0 <= eps <= 0.5 and 0 <= delta <= 0.15, (eps, delta))
    check(f"{name}: the pair factors share one law (form, sd, correlation time)", True, ld)
    check(f"{name}: the standardised log factors have one law (C and D_i: same form and time scale, sd may differ)",
          lc["form"] == ld["form"] and lc["tau"] == ld["tau"], f"C {lc['form']} tau {lc['tau']}, D {ld['form']} tau {ld['tau']}")
    if lc["form"] == "semimarkov":
        em = semimarkov_early_margin(lc["tau"])
        check(f"{name}: the same on the first 12 hours (renewal started at the -3 h burn-in; Monte Carlo, 3 s.e.)",
              em >= 0, f"margin {em:+.4f}")
    check(f"{name}: level standard deviation <= 0.9 x mean", cv <= 0.9, f"sd / mean {cv:.3f}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9,
          f"c {s['c']} gamma {s['g']}")
    check(f"{name}: further-trade instrument matrix row-stochastic", np.allclose(mix.sum(1), 1.0) and (mix >= 0).all())
    check(f"{name}: further trades on the primary instrument w.p. >= 0.6", np.diag(mix).min() >= 0.6,
          np.diag(mix).round(3).tolist())
    check(f"{name}: a decision is a burst with probability <= 0.5", bl["p"] <= 0.5, bl["p"])
    check(f"{name}: between 1 and 12 further trades per burst", nlo >= 1 and nhi <= 12, f"{nlo}-{nhi}")
    check(f"{name}: spectral radius of A < 0.75", rho < 0.75, round(rho, 3))
    check(f"{name}: daily shape max / min within any hour <= 1.25", shp1h <= 1.25, round(shp1h, 3))

print()
print(f"daily shape: largest / smallest within any one hour: max {max(agg['shp1h']):.3f}; within any 10 minutes: "
      f"max {max(agg['shp10']):.4f}")
print(f"level (all specifications incl. edges): L_i = C D_i, sd / mean {min(agg['cv']):.3f}-{max(agg['cv']):.3f}; "
      f"common share of the log-variance (= correlation of the pairs' log levels) {min(agg['share']):.2f}-"
      f"{max(agg['share']):.2f}; correlation time / mean regime {min(agg['tau'])}-{max(agg['tau'])} s")
print(f"recognition: eps {min(agg['eps']):.2f}-{max(agg['eps']):.2f}, delta {min(agg['delta']):.2f}-"
      f"{max(agg['delta']):.2f}")
print(f"bursts: p {min(agg['p']):.2f}-{max(agg['p']):.2f} of decisions; further trades per decision: mean "
      f"{min(agg['En']):.2f}-{max(agg['En']):.2f}, variance {min(agg['Var']):.2f}-{max(agg['Var']):.2f}; "
      f"on the primary instrument w.p. >= {min(agg['stay']):.2f}; delay laws "
      f"{sorted({str(sorted(s['burst']['delay'].items())) for s in G.SPECS.values()})}")
print(f"delay kernel: c {min(agg['c'])}-{max(agg['c'])} s, gamma {min(agg['g'])}-{max(agg['g'])}; mass within 2 s "
      f"{min(agg['k2']):.3f}-{max(agg['k2']):.3f}, within 60 s {min(agg['k60']):.3f}-{max(agg['k60']):.3f}")
print(f"spectral radius of A (all specifications) {min(agg['rho']):.3f}-{max(agg['rho']):.3f}")
ms = [m for sp in G.SPECS.values() for m in sp["m"]]
print(f"exogenous decisions per day per instrument (base rate x 86400): {min(ms) * 86400:.0f}-{max(ms) * 86400:.0f}")

print("\n== shipped files")
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
files = {f"dataset_{k}": TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv" for k in (1, 2, 3)}
files.update({f"hidden_{k}": TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv" for k in range(1, 7)})
counts = {}
for ds, p in files.items():
    t = pd.read_csv(p)
    tv = t["time"].to_numpy()
    counts[ds] = len(t)
    check(f"{ds}: times sorted in [0, 2592000), millisecond resolution, labels 0-2",
          bool(np.all(np.diff(tv) >= 0)) and tv.min() >= 0 and tv.max() < T_END
          and set(t["instrument"].unique()) <= {0, 1, 2} and bool(np.allclose(np.round(tv * 1000), tv * 1000)))
dev = [counts[f"dataset_{k}"] for k in (1, 2, 3)]
hid = [counts[f"hidden_{k}"] for k in range(1, 7)]
check("hidden trade counts recorded in ground_truth.json", hid == [gt[f"hidden_{k}"]["n_trades"] for k in range(1, 7)], hid)
check("every hidden dataset has between 39,000 and 60,000 trades", min(hid) >= 39000 and max(hid) <= 60000,
      f"{min(hid)}-{max(hid)}")
check("every hidden dataset has at most 1.08 x the trades of the largest development dataset",
      max(hid) <= 1.08 * max(dev), f"largest hidden / largest development = {max(hid) / max(dev):.4f}")
print(f"development trades {dev} ({min(dev)}-{max(dev)}); hidden trades {hid}; smallest hidden / smallest "
      f"development = {min(hid) / min(dev):.4f}")
n_inst = [n for v in gt.values() for n in v["n_by_instrument"]]
print(f"hidden trades per instrument {min(n_inst)}-{max(n_inst)} ({min(n_inst) / 30:.0f}-{max(n_inst) / 30:.0f} per day)")
for lab, key in (("endogenous", "endogenous_fraction"), ("abandoned", "abandoned_share"), ("further-trade", "leg_share")):
    v = [x for r in gt.values() for x in r[key]]
    print(f"hidden truth: {lab} share of each instrument's trades {min(v):.3f}-{max(v):.3f}")
print("hidden truth: spectral radius", [round(v["spectral_radius"], 3) for v in gt.values()])

print("\n== hidden specifications re-simulated with their seeds (latent labels of the generator)")
print("file      same | endogenous / abandoned / further-trade share per instrument | reaction delay median / p90 (s) "
      "| potential reactions abandoned | bursts | further trades max, delay range (s) | never superseded")
for k in range(1, 7):
    sp = G.SPECS[f"hidden/dataset_{k}"]
    sim = G.simulate(sp, np.random.default_rng(sp["seed"]))
    tr = G.truth_record(sp, sim)
    f = pd.read_csv(files[f"hidden_{k}"])
    o = np.lexsort((sim["inst"], np.round(sim["t"], 3)))
    same = (len(f) == sim["t"].size and float(np.abs(f["time"].to_numpy() - np.round(sim["t"], 3)[o]).max()) < 1e-6
            and np.array_equal(f["instrument"].to_numpy(), sim["inst"][o])
            and tr["abandoned_share"] == gt[f"hidden_{k}"]["abandoned_share"]
            and tr["endogenous_fraction"] == gt[f"hidden_{k}"]["endogenous_fraction"])
    check(f"hidden_{k}: re-simulation reproduces the shipped file and its truth", same)
    t, inst, kind, leg, dec, par, sup = (sim[x] for x in ("t", "inst", "kind", "leg", "dec", "parent", "sup"))
    evo_prim = (kind == G.EVO) & ~leg
    delay = t[evo_prim] - t[par[evo_prim]]
    prim = np.flatnonzero(~leg)
    ptime = np.full(int(dec.max()) + 1, np.nan); ptime[dec[prim]] = t[prim]
    ldel = t[leg] - ptime[dec[leg]]
    nleg = np.bincount(dec[leg], minlength=dec.max() + 1)
    burst_share = float(np.mean(nleg[dec[prim]] > 0))
    check(f"hidden_{k}: reaction delays within 0.05-600.05 s, further-trade delays within 0.01-2 s, at most 12 "
          f"further trades per decision, every parent earlier",
          delay.min() >= G.LAT and delay.max() <= G.LAT + G.CUT and ldel.min() >= G.LEG_LO and ldel.max() <= G.LEG_HI
          and nleg.max() <= 12 and bool(np.all(par[evo_prim] < np.flatnonzero(evo_prim))))
    lost = sim["nlost"] / (sim["nlost"] + int(evo_prim.sum()))
    print(f"hidden_{k}  {str(same):5s} | "
          + "  ".join(f"{a:.3f}/{b:.3f}/{c:.3f}" for a, b, c in
                      zip(tr["endogenous_fraction"], tr["abandoned_share"], tr["leg_share"]))
          + f" | {np.median(delay):.2f} / {np.quantile(delay, 0.9):.1f} | {lost:.3f} ({sim['nlost']}) | "
          f"{burst_share:.3f} | {nleg.max()}, {ldel.min():.3f}-{ldel.max():.3f} | {np.mean(np.isinf(sup)):.4f}")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
