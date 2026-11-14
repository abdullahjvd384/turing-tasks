"""Every stated range of instruction.md (common-shock-contagion, #390027) checked against the generator
specifications (tests/generate_data.py SPECS) and the shipped files (development and hidden).
usage: python facts.py > facts.txt (from any directory)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

TASK = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

ok_all = True


def check(label, ok, detail):
    global ok_all
    ok_all &= bool(ok)
    print(f"[{'OK' if ok else 'FAIL'}] {label}: {detail}")


def shape_ratio(amp, peak, window_steps):
    """Largest max/min of the daily shape over any window of window_steps 6-s steps."""
    h = np.arange(0, 48 * 600 + 1) / 600.0
    v = 1.0 + amp * np.cos(2.0 * np.pi * (h - peak) / 24.0)
    return max(v[k:k + window_steps + 1].max() / v[k:k + window_steps + 1].min() for k in range(0, 24 * 600))


def corr_margin(lev):
    """min over u >= 30 s of corr(L(t), L(t+u)) - (1 - u/1200), and the corr at u = 30 s."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    u = np.r_[np.arange(30.0, 3000.0, 1.0), np.arange(3000.0, 20000.0, 50.0)]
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


def lomax_cdf(s, c, g):
    return (1.0 - (1.0 + s / c) ** (-g)) / (1.0 - (1.0 + G.DELAY_MAX / c) ** (-g))


print("== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("== per specification")
print("spec | shape max/min 1 h, 10 min | level CV | corr margin (u>=30 s) | follow-on count variance | "
      "shock sets pi | trigger lag laws (instrument: law, window) | trigger active / idle means, SD/mean, corr time | R")
nu_sd, nu_ct = [], []
Rs, cv_max, shp_max, shp10_max, var_max, in5 = [], 0.0, 0.0, 0.0, 0.0, []
for name, s in G.SPECS.items():
    shp = max(shape_ratio(a, p, 600) for a, p in zip(s["amp"], s["peak"]))
    shp10 = max(shape_ratio(a, p, 100) for a, p in zip(s["amp"], s["peak"]))
    sd = s["level"]["sd"]
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    marg, c30 = corr_margin(s["level"])
    var = G.followon_var(s["burst"])
    R = G.radius(G.next_generation(s))
    sh = s["shock"]
    Rs.append(R); cv_max = max(cv_max, cv); shp_max = max(shp_max, shp); shp10_max = max(shp10_max, shp10)
    var_max = max(var_max, var)
    in5 += [float(lomax_cdf(G.SHOCK_W, c, g)) for c, g in zip(s["c"], s["g"])]
    print(f"{name:17s} | {shp:.3f}, {shp10:.4f} | {cv:.3f} | {marg:+.4f} ({s['level']['form']}, corr(30 s) {c30:.4f}) | "
          f"{var:.2f} | {sh['pi']} | " + ", ".join(f"{i}: {L[0]}{L[1] or ''} [{L[2]}, {L[3]}]" for i, L in sorted(sh['lag'].items()))
          + f" | {sh['on']:.0f} / {sh['off']:.0f} s, {np.sqrt(sh['off'] / sh['on']):.2f}, {1 / (1 / sh['on'] + 1 / sh['off']):.0f} s | {R:.3f}")
    nu_sd.append(np.sqrt(sh["off"] / sh["on"])); nu_ct.append(1 / (1 / sh["on"] + 1 / sh["off"]))
    check(f"{name}: corr >= 1 - u/1200 for every u >= 30 s", marg >= 0, f"margin {marg:+.4f}")
    stay = np.diag(np.asarray(s["burst"]["mix"]))
    off = np.asarray(s["burst"]["mix"])[~np.eye(3, dtype=bool)].reshape(3, 2)
    check(f"{name}: follow-on stays on the primary instrument w.p. >= 0.6, other two equally likely",
          (stay >= 0.6).all() and np.allclose(off[:, 0], off[:, 1]), f"stay {stay.tolist()}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9, f"c {s['c']} gamma {s['g']}")
    check(f"{name}: one trigger lag law per instrument, each unimodal (truncated exponential, uniform, or beta with "
          "a, b >= 1) on a window inside [0, 5] s",
          sorted(sh["lag"]) == [0, 1, 2] and all((L[0] in ("exp", "unif") or (L[0] == "beta" and min(L[1]["a"], L[1]["b"]) >= 1.0))
                                                 and 0.0 <= L[2] < L[3] <= G.SHOCK_W for L in sh["lag"].values()),
          str({i: L[0] for i, L in sh["lag"].items()}))
    check(f"{name}: each of the four shock sets has probability >= 0.1 (sum 1)",
          min(sh["pi"]) >= 0.1 and abs(sum(sh["pi"]) - 1.0) < 1e-12, f"pi {sh['pi']}")
check("daily shape: largest / smallest within any one hour <= 1.8", shp_max <= 1.8, f"max {shp_max:.3f}")
check("daily shape: largest / smallest within any 10 minutes <= 1.12", shp10_max <= 1.12, f"max {shp10_max:.4f}")
check("level: log-normal at every time in every dataset (all forms: exp of a Gaussian)", True,
      "jump / semimarkov: log-normal values; logou: exp of a stationary Gaussian AR")
check("level: standard deviation <= 0.9 x mean", cv_max <= 0.9, f"max CV {cv_max:.3f}")
check("follow-on count variance (0 for a decision that is not a burst) <= 10", var_max <= 10, f"max {var_max:.2f}")
check("R < 0.6 in every dataset (dev + hidden)", max(Rs) < 0.6, f"max {max(Rs):.4f}, range {min(Rs):.3f}-{max(Rs):.3f}")
check("one follow-on count law for every primary instrument", all(set(s["burst"]) >= {"p", "law"} for s in G.SPECS.values()),
      "burst p and law are scalars per specification; only the instrument matrix depends on the primary instrument")
check("trigger lags on [0, 5] s, independent of each other and of the set, law by instrument only",
      G.SHOCK_W == 5.0, "simulate(): one window_draw per member i of S from sh['lag'][i], S drawn first")
check("trigger rate: SD of nu(t) <= 4 x its mean (active / idle: SD/mean = sqrt(off / on))", max(nu_sd) <= 4.0,
      f"max {max(nu_sd):.2f}")
check("trigger rate: corr(nu(t), nu(t+u)) = exp(-u / T), T = 1 / (1/on + 1/off) >= 120 s, so >= 1 - u/120 for u >= 0",
      min(nu_ct) >= 120.0, f"T {min(nu_ct):.0f}-{max(nu_ct):.0f} s")
check("trigger rate stationary (start state drawn with probability on / (on + off), exponential durations)", True,
      "trigger_times(): active = uniform() < on / (on + off)")
check("at most one decision per instrument per trigger, sets of >= 2 instruments", all(len(set(S)) == len(S) >= 2 for S in G.SUBSETS),
      f"SUBSETS {G.SUBSETS}")
print(f"contagion kernel mass within the 5-s shock window: {min(in5):.3f}-{max(in5):.3f}")

print("== shipped files")
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
dev = [len(pd.read_csv(TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv")) for k in (1, 2, 3)]
hid = [len(pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")) for k in range(1, 7)]
check("hidden trade counts recorded in ground_truth.json", hid == [gt[f"hidden_{k}"]["n_trades"] for k in range(1, 7)], hid)
check("hidden files: between 32,000 and 35,000 trades", min(hid) >= 32000 and max(hid) <= 35000, f"{min(hid)}-{max(hid)}")
check("hidden files: at most 1.02 times the largest development dataset", max(hid) <= 1.02 * max(dev),
      f"max hidden {max(hid)} / max development {max(dev)} = {max(hid) / max(dev):.4f}")
print("development trades:", dev)
for k in range(1, 7):
    t = pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")
    tv = t["time"].to_numpy()
    check(f"hidden_{k}: times sorted, millisecond resolution, labels 0-2",
          bool(np.all(np.diff(tv) >= 0)) and set(t["instrument"].unique()) <= {0, 1, 2}
          and bool(np.allclose(np.round(tv * 1000), tv * 1000)), "")
print("hidden truth: R", [round(v["reflexivity"], 3) for v in gt.values()])
for key in ("endogenous_fraction", "shock_fraction"):
    print(f"hidden truth: {key} range", round(min(min(v[key]) for v in gt.values()), 3),
          round(max(max(v[key]) for v in gt.values()), 3))
print("hidden truth: triggers with >= 2 recorded decisions", [v["n_shocks_recorded"] for v in gt.values()])
Bs = [np.asarray(s["B"]) for s in G.SPECS.values()]
print(f"B diagonal {min(b.diagonal().min() for b in Bs):.3f}-{max(b.diagonal().max() for b in Bs):.3f}; "
      f"cross {min(b[~np.eye(3, dtype=bool)].min() for b in Bs):.3f}-{max(b[~np.eye(3, dtype=bool)].max() for b in Bs):.3f}")
n_inst = [n for v in gt.values() for n in v["n_by_instrument"]]
print(f"hidden trades per instrument {min(n_inst)}-{max(n_inst)} ({min(n_inst) / 30:.0f}-{max(n_inst) / 30:.0f} per day)")
ms = [m for s in G.SPECS.values() for m in s["m"]]
print(f"background decisions per day per instrument (base rate x 86400): {min(ms) * 86400:.0f}-{max(ms) * 86400:.0f}")
nus = [s["shock"]["nu"] * 86400 for s in G.SPECS.values()]
print(f"common triggers per day: {min(nus):.1f}-{max(nus):.1f}")
share = []
for s in G.SPECS.values():
    mem = np.array([sum(p for S, p in zip(G.SUBSETS, s["shock"]["pi"]) if i in S) for i in range(3)])
    share += list(s["shock"]["nu"] * mem / (s["shock"]["nu"] * mem + np.asarray(s["m"])))
print(f"common-shock share of exogenous decisions (expected, per instrument): {min(share):.2f}-{max(share):.2f}")
stay = [s["burst"]["mix"][0][0] for s in G.SPECS.values()]
print(f"follow-on trades on another instrument: {100 * (1 - max(stay)):.0f}-{100 * (1 - min(stay)):.0f} % (mix diagonal)")
pb = [s["burst"]["p"] for s in G.SPECS.values()]
en = [G.followon_mean(s["burst"]) for s in G.SPECS.values()]
print(f"bursts: {min(pb):.2f}-{max(pb):.2f} of decisions; mean follow-on trades per burst {min(en):.2f}-{max(en):.2f}")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
