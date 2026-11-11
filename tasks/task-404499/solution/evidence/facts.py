"""Generated ranges that README.md and instruction.md cite (patient-order-reflexivity, #404499), measured from the
generator specifications (tests/generate_data.py SPECS) and the shipped files (development and hidden). Lines marked
[OK] / [FAIL] check a relation the generator fixes (its docstring); the other lines report measured ranges to quote.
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
    """min over u >= u0 of corr(L(t), L(t+u)) - (1 - u/1200), and the corr at u = u0."""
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


def kernel_cdf(s, c, g):
    """Truncated Lomax delay law shifted by the 0.05-s latency (0.05 <= s <= 600.05 s): probability of a delay <= s."""
    s = max(s - G.LAT, 0.0)
    return (1.0 - (1.0 + s / c) ** (-g)) / (1.0 - (1.0 + G.CUT / c) ** (-g))


print("== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("\n== per specification")
agg = {k: [] for k in ("shp1h", "shp10", "cv", "lvar", "k2", "k60", "rho", "c", "g", "tau")}
for name, s in G.SPECS.items():
    shp1h = max(shape_ratio(a, p, 600) for a, p in zip(s["amp"], s["peak"]))
    shp10 = max(shape_ratio(a, p, 100) for a, p in zip(s["amp"], s["peak"]))
    sd = s["level"]["sd"]
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    marg, c30 = corr_margin(s["level"])
    bl = s["burst"]
    lvar = G.legs_var(bl)
    k2 = [kernel_cdf(2.0, c, g) for c, g in zip(s["c"], s["g"])]
    k60 = [kernel_cdf(60.0, c, g) for c, g in zip(s["c"], s["g"])]
    rho = float(np.max(np.abs(np.linalg.eigvals(G.trade_matrix(s)))))
    for k, v in (("shp1h", shp1h), ("shp10", shp10), ("cv", cv), ("lvar", lvar), ("rho", rho),
                 ("tau", s["level"]["tau"])):
        agg[k].append(v)
    agg["k2"] += k2; agg["k60"] += k60; agg["c"] += list(s["c"]); agg["g"] += list(s["g"])
    print(f"{name:17s} | shape {shp1h:.3f} / {shp10:.4f} | {s['level']['form']:10s} CV {cv:.3f} | corr margin "
          f"{marg:+.4f} (corr(30 s) {c30:.4f}) | legs p {bl['p']:.2f}, E n {G.legs_mean(bl):.2f}, Var {lvar:.2f} | "
          f"kernel mass <= 2 s {min(k2):.3f}-{max(k2):.3f} | rho(A) {rho:.3f}")
    check(f"{name}: corr(L(t), L(t+u)) >= 1 - u/1200 for every u >= 30 s", marg >= 0, f"margin {marg:+.4f}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9,
          f"c {s['c']} gamma {s['g']}")
    mix = np.asarray(bl["mix"], float)
    check(f"{name}: burst instrument matrix row-stochastic", np.allclose(mix.sum(1), 1.0) and (mix >= 0).all())
    if s["level"]["form"] in ("jump", "semimarkov"):
        check(f"{name}: level regimes tau >= 1500 s", s["level"]["tau"] >= 1500, s["level"]["tau"])
    check(f"{name}: patient probability q_i <= 0.7", max(s["q"]) <= 0.7, s["q"])
    pm = [pl["mean"] for pl in s["patience"]]
    check(f"{name}: mean patience within [60, 900] s", min(pm) >= 60 and max(pm) <= 900, pm)
    check(f"{name}: burst legs on the primary instrument w.p. >= 0.6", min(np.diag(mix)) >= 0.6,
          np.diag(mix).round(3).tolist())
    check(f"{name}: legs-per-decision variance <= 10", lvar <= 10, round(lvar, 3))
    check(f"{name}: a decision is a burst with probability <= 0.5", bl["p"] <= 0.5, bl["p"])
    check(f"{name}: spectral radius of A < 0.7", rho < 0.7, round(rho, 3))
    check(f"{name}: daily shape max / min within any hour <= 1.8", shp1h <= 1.8, round(shp1h, 3))
    agg.setdefault("q", []).extend(s["q"])
    agg.setdefault("pm", []).extend(pm)
    agg.setdefault("pl", []).extend(pl["law"] for pl in s["patience"])
    agg.setdefault("rel", []).extend(str(sorted(r.items())) for r in s["release"])

print()
print(f"daily shape: largest / smallest within any one hour: max {max(agg['shp1h']):.3f}; within any 10 minutes: "
      f"max {max(agg['shp10']):.4f}")
print(f"level: log-normal mean 1, CV {min(agg['cv']):.3f}-{max(agg['cv']):.3f} (standard deviation / mean); "
      f"correlation time / mean regime {min(agg['tau'])}-{max(agg['tau'])} s")
print(f"legs per decision: variance (0 for a decision that is not a burst) {min(agg['lvar']):.2f}-{max(agg['lvar']):.2f}")
print(f"delay kernel: c {min(agg['c'])}-{max(agg['c'])} s, gamma {min(agg['g'])}-{max(agg['g'])}; mass within 2 s "
      f"{min(agg['k2']):.3f}-{max(agg['k2']):.3f}, within 60 s {min(agg['k60']):.3f}-{max(agg['k60']):.3f}")
print(f"spectral radius of A (all specifications) {min(agg['rho']):.3f}-{max(agg['rho']):.3f}")
pb = [s["burst"]["p"] for s in G.SPECS.values()]
en = [G.legs_mean(s["burst"]) for s in G.SPECS.values()]
stay = [min(np.diag(s["burst"]["mix"])) for s in G.SPECS.values()]
print(f"bursts: p {min(pb):.2f}-{max(pb):.2f} of decisions; mean legs per burst {min(en):.2f}-{max(en):.2f}; "
      f"legs on the primary instrument w.p. >= {min(stay):.2f}")

print(f"patient probability {min(agg['q']):.2f}-{max(agg['q']):.2f}; mean patience {min(agg['pm'])}-{max(agg['pm'])} s; "
      f"patience laws {sorted(set(agg['pl']))}")
print("release-delay laws on [0.05, 3] s:", sorted(set(agg["rel"])))

print("\n== releases per releasing trade (hidden specifications re-simulated with their seeds)")
for name, sp in G.SPECS.items():
    if not name.startswith("hidden"):
        continue
    G.RELEASE_LOG.clear()
    G.simulate(sp, np.random.default_rng(sp["seed"]))
    rl = np.asarray(G.RELEASE_LOG)
    print(f"{name}: {rl.size} releasing trades, {rl.sum()} released decisions, share with 2 or more releases "
          f"{np.mean(rl >= 2):.3f}, max {rl.max()}")

print("\n== shipped files")
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
dev = [len(pd.read_csv(TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv")) for k in (1, 2, 3)]
hid = [len(pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")) for k in range(1, 7)]
check("hidden trade counts recorded in ground_truth.json", hid == [gt[f"hidden_{k}"]["n_trades"] for k in range(1, 7)], hid)
print(f"development trades {dev} ({min(dev)}-{max(dev)})")
print(f"hidden trades {hid} ({min(hid)}-{max(hid)}); largest hidden / largest development = "
      f"{max(hid) / max(dev):.4f}; smallest hidden / smallest development = {min(hid) / min(dev):.4f}")
for k in range(1, 7):
    t = pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")
    tv = t["time"].to_numpy()
    check(f"hidden_{k}: times sorted in [0, 2592000), millisecond resolution, labels 0-2",
          bool(np.all(np.diff(tv) >= 0)) and tv.min() >= 0 and tv.max() < G.T_END
          and set(t["instrument"].unique()) <= {0, 1, 2} and bool(np.allclose(np.round(tv * 1000), tv * 1000)))
n_inst = [n for v in gt.values() for n in v["n_by_instrument"]]
print(f"hidden trades per instrument {min(n_inst)}-{max(n_inst)} ({min(n_inst) / 30:.0f}-{max(n_inst) / 30:.0f} per day)")
for lab, key in (("endogenous", "endogenous_fraction"), ("released", "released_fraction"),
                 ("timed-out", "timed_out_fraction"),
                 ("leg", "leg_share")):
    v = [x for r in gt.values() for x in r[key]]
    print(f"hidden truth: {lab} share of each instrument's trades {min(v):.3f}-{max(v):.3f}")
s = [x + y for r in gt.values() for x, y in zip(r["endogenous_fraction"], r["released_fraction"])]
print(f"hidden truth: endogenous + released share {min(s):.3f}-{max(s):.3f}")
print("hidden truth: spectral radius", [round(v["spectral_radius"], 3) for v in gt.values()])
ms = [m for sp in G.SPECS.values() for m in sp["m"]]
print(f"exogenous decisions per day per instrument (base rate x 86400): {min(ms) * 86400:.0f}-{max(ms) * 86400:.0f}")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
