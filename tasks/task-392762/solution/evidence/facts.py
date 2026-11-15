"""Generated ranges that README.md and instruction.md cite (anticipated-block-reflexivity, #392762), measured from the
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
    """Truncated Lomax delay law (0 <= s <= 600 s): probability of a delay <= s."""
    return (1.0 - (1.0 + s / c) ** (-g)) / (1.0 - (1.0 + G.CUT / c) ** (-g))


print("== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("\n== per specification")
print("spec | shape max/min 1 h / 10 min | level: common form sd tau / instrument form sd tau, CV of L, corr(log L_i, "
      "log L_k) | corr margins C / D (u>=30 s) | legs: p, E n, Var (0 if no burst) | antic: law, E m, Var m | "
      "kernel mass <= 2 s / <= 60 s | rho(A)")
agg = {k: [] for k in ("shp1h", "shp10", "cv", "xcorr", "lvar", "avar", "amean", "k2", "k60", "rho", "c", "g", "tau",
                       "sdc", "sdd", "sdtot")}
for name, s in G.SPECS.items():
    shp1h = max(shape_ratio(a, p, 600) for a, p in zip(s["amp"], s["peak"]))
    shp10 = max(shape_ratio(a, p, 100) for a, p in zip(s["amp"], s["peak"]))
    lc, ld = s["level"]["common"], s["level"]["idio"]
    sdtot = float(np.hypot(lc["sd"], ld["sd"]))
    cv = float(np.sqrt(np.exp(sdtot ** 2) - 1.0))                  # L = C D: log-sd adds in quadrature
    xcorr = lc["sd"] ** 2 / sdtot ** 2                            # corr(log L_i, log L_k), i != k
    margc, c30c = corr_margin(lc)
    margd, c30d = corr_margin(ld)
    bl, al = s["burst"], s["antic"]
    lvar, avar, amean = G.legs_var(bl), G.antic_var(al), G.antic_mean(al)
    k2 = [kernel_cdf(2.0, c, g) for c, g in zip(s["c"], s["g"])]
    k60 = [kernel_cdf(60.0, c, g) for c, g in zip(s["c"], s["g"])]
    rho = float(np.max(np.abs(np.linalg.eigvals(G.trade_matrix(s)))))
    for k, v in (("shp1h", shp1h), ("shp10", shp10), ("cv", cv), ("xcorr", xcorr), ("lvar", lvar), ("avar", avar),
                 ("amean", amean), ("rho", rho), ("sdc", lc["sd"]), ("sdd", ld["sd"]), ("sdtot", sdtot)):
        agg[k].append(v)
    agg["tau"] += [lc["tau"], ld["tau"]]
    agg["k2"] += k2; agg["k60"] += k60; agg["c"] += list(s["c"]); agg["g"] += list(s["g"])
    print(f"{name:17s} | {shp1h:.3f} / {shp10:.4f} | {lc['form']} {lc['sd']} {lc['tau']} / {ld['form']} {ld['sd']} "
          f"{ld['tau']}, CV {cv:.3f}, corr {xcorr:.3f} | {margc:+.4f} / {margd:+.4f} (corr(30 s) {c30c:.4f} / "
          f"{c30d:.4f}) | {bl['p']:.2f}, {G.legs_mean(bl):.2f}, {lvar:.2f} | {al['law']:7s} {amean:.2f}, {avar:.2f} | "
          f"{min(k2):.3f}-{max(k2):.3f} / {min(k60):.3f}-{max(k60):.3f} | {rho:.3f}")
    check(f"{name}: corr(X(t), X(t+u)) >= 1 - u/1200 for every u >= 30 s, both factors", min(margc, margd) >= 0,
          f"margins {margc:+.4f} / {margd:+.4f}")
    check(f"{name}: standard deviation of L_i(t) at most 0.9 x its mean", cv <= 0.9, f"CV {cv:.3f}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9,
          f"c {s['c']} gamma {s['g']}")
    for lab in ("burst", "antic"):
        mix = np.asarray(s[lab]["mix"], float)
        check(f"{name}: {lab} instrument matrix row-stochastic", np.allclose(mix.sum(1), 1.0) and (mix >= 0).all())
    for fac in (lc, ld):
        if fac["form"] in ("jump", "semimarkov"):
            check(f"{name}: level factor regimes tau >= 1500 s", fac["tau"] >= 1500, fac["tau"])

print()
print(f"daily shape: largest / smallest within any one hour: max {max(agg['shp1h']):.3f}; within any 10 minutes: "
      f"max {max(agg['shp10']):.4f}")
print(f"level L_i = C D_i: log-normal mean 1, log-sd {min(agg['sdtot']):.3f}-{max(agg['sdtot']):.3f} (common factor "
      f"{min(agg['sdc']):.2f}-{max(agg['sdc']):.2f}, instrument factor {min(agg['sdd']):.2f}-{max(agg['sdd']):.2f}), "
      f"CV {min(agg['cv']):.3f}-{max(agg['cv']):.3f} (standard deviation / mean); correlation of log L_i and log L_k "
      f"(i != k) {min(agg['xcorr']):.3f}-{max(agg['xcorr']):.3f}; factor correlation time / mean regime "
      f"{min(agg['tau'])}-{max(agg['tau'])} s")
print(f"legs per decision: variance (0 for a decision that is not a burst) {min(agg['lvar']):.2f}-{max(agg['lvar']):.2f}")
print(f"anticipatory trades per block: mean {min(agg['amean']):.2f}-{max(agg['amean']):.2f}, variance "
      f"{min(agg['avar']):.2f}-{max(agg['avar']):.2f}")
print(f"delay kernel: c {min(agg['c'])}-{max(agg['c'])} s, gamma {min(agg['g'])}-{max(agg['g'])}; mass within 2 s "
      f"{min(agg['k2']):.3f}-{max(agg['k2']):.3f}, within 60 s {min(agg['k60']):.3f}-{max(agg['k60']):.3f}")
print(f"spectral radius of A (all specifications) {min(agg['rho']):.3f}-{max(agg['rho']):.3f}")
pb = [s["burst"]["p"] for s in G.SPECS.values()]
en = [G.legs_mean(s["burst"]) for s in G.SPECS.values()]
stay = [min(np.diag(s["burst"]["mix"])) for s in G.SPECS.values()]
astay = [np.asarray(s["antic"]["mix"], float).diagonal() for s in G.SPECS.values()]
print(f"bursts: p {min(pb):.2f}-{max(pb):.2f} of exogenous / evoked decisions; mean legs per burst "
      f"{min(en):.2f}-{max(en):.2f}; legs on the primary instrument w.p. >= {min(stay):.2f}")
print(f"anticipatory trade on the block's own instrument: {min(x.min() for x in astay):.2f}-"
      f"{max(x.max() for x in astay):.2f}")
print(f"windows: legs {G.LEG_LO}-{G.LEG_HI} s after the primary, anticipatory trades {G.LEAD_LO}-{G.LEAD_HI} s before "
      f"the block's primary (true clock, before millisecond rounding)")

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
for lab, key in (("endogenous", "endogenous_fraction"), ("anticipatory", "anticipatory_fraction"),
                 ("leg", "leg_share")):
    v = [x for r in gt.values() for x in r[key]]
    print(f"hidden truth: {lab} share of each instrument's trades {min(v):.3f}-{max(v):.3f}")
s = [x + y for r in gt.values() for x, y in zip(r["endogenous_fraction"], r["anticipatory_fraction"])]
print(f"hidden truth: endogenous + anticipatory share {min(s):.3f}-{max(s):.3f}")
print("hidden truth: spectral radius", [round(v["spectral_radius"], 3) for v in gt.values()])
ms = [m for sp in G.SPECS.values() for m in sp["m"]]
print(f"exogenous decisions per day per instrument (base rate x 86400): {min(ms) * 86400:.0f}-{max(ms) * 86400:.0f}")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
