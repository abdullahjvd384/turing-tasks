"""Generated ranges that README.md and instruction.md cite (news-spike-reflexivity, #392870), measured from the
generator specifications (tests/generate_data.py SPECS) and the shipped files (development and hidden). Lines marked
[OK] / [FAIL] check a bound the instruction states; the other lines report measured ranges to quote.
usage: python facts.py > facts.txt (from any directory)"""
import json
import sys
sys.dont_write_bytecode = True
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
    v = G.daily(h, amp, peak)
    return max(v[k:k + window_steps + 1].max() / v[k:k + window_steps + 1].min() for k in range(0, 24 * 600))


def corr_margin(fx, u0=30.0):
    """min over u >= u0 of corr(X(t), X(t+u)) - (1 - u/1200), and the corr at u = u0."""
    sd, tau, form = fx["sd"], fx["tau"], fx["form"]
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


def rho(M):
    return float(np.max(np.abs(np.linalg.eigvals(np.asarray(M, float)))))


print("== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("\n== per specification")
print("spec | shape max/min 1 h / 10 min | level: common form sd tau / instrument form sd tau, sd/mean of L, "
      "corr(log L_i, log L_k) | corr margins C / D (u>=30 s) | legs: p, E n, Var (0 if no burst) | "
      "kernel mass <= 2 s / <= 60 s | rho(A) | news: per day, decisions per event, psi(0), P(<10 s), median, "
      "mean, P(>600 s), size variance")
agg = {k: [] for k in ("shp1h", "shp10", "cv", "xcorr", "lvar", "lmean", "k2", "k60", "rx", "c", "g",
                       "tau", "sdc", "sdd", "sdtot", "stay", "p", "nrate", "nper", "psi0", "p10", "pmed", "pmean",
                       "p600", "evar")}
XG = np.linspace(0.0, G.NCUT, 360001)
for name, s in G.SPECS.items():
    shp1h = max(shape_ratio(a, p, 600) for a, p in zip(s["a"], s["h"]))
    shp10 = max(shape_ratio(a, p, 100) for a, p in zip(s["a"], s["h"]))
    lc, ld = s["C"], s["Dq"]
    sdtot = float(np.hypot(lc["sd"], ld["sd"]))
    cv = float(np.sqrt(np.exp(sdtot ** 2) - 1.0))                  # L = C D: log-sd adds in quadrature
    xcorr = lc["sd"] ** 2 / sdtot ** 2                            # corr(log L_i, log L_k), i != k
    margc, c30c = corr_margin(lc)
    margd, c30d = corr_margin(ld)
    bl = s["burst"]
    lmean, lvar = G.size_moments(bl)
    k2 = [kernel_cdf(2.0, c, g) for c, g in zip(s["c"], s["g"])]
    k60 = [kernel_cdf(60.0, c, g) for c, g in zip(s["c"], s["g"])]
    AX = G.branching_matrix(s)
    rx = rho(AX)
    nw = s["news"]
    dens = G.news_profile(nw, XG); cdf = np.cumsum(dens) * (XG[1] - XG[0])
    psi0 = float(dens.max()); p10 = float(np.interp(10.0, XG, cdf)); pmed = float(np.interp(0.5, cdf, XG))
    pmean = float((XG * dens).sum() * (XG[1] - XG[0])); p600 = max(0.0, float(1.0 - np.interp(600.0, XG, cdf)))
    evar = G.news_size_variance(nw); nper = float(sum(nw["load"])); nrate = nw["rate"] * G.DAY
    for k, v in (("psi0", psi0), ("p10", p10), ("pmed", pmed), ("pmean", pmean), ("p600", p600), ("evar", evar),
                 ("nper", nper), ("nrate", nrate)):
        agg[k].append(v)
    for k, v in (("shp1h", shp1h), ("shp10", shp10), ("cv", cv), ("xcorr", xcorr), ("lvar", lvar), ("lmean", lmean),
                 ("rx", rx), ("sdc", lc["sd"]), ("sdd", ld["sd"]),
                 ("sdtot", sdtot), ("p", bl["p"])):
        agg[k].append(v)
    agg["tau"] += [lc["tau"], ld["tau"]]
    agg["k2"] += k2; agg["k60"] += k60; agg["c"] += list(s["c"]); agg["g"] += list(s["g"])
    agg["stay"].append(float(np.diag(bl["mix"]).min()))
    print(f"{name:17s} | {shp1h:.3f} / {shp10:.4f} | {lc['form']} {lc['sd']} {lc['tau']} / {ld['form']} {ld['sd']} "
          f"{ld['tau']}, {cv:.3f}, {xcorr:.3f} | {margc:+.4f} / {margd:+.4f} (corr(30 s) {c30c:.4f} / "
          f"{c30d:.4f}) | {bl['p']:.2f}, {lmean:.2f}, {lvar:.2f} | "
          f"{min(k2):.3f}-{max(k2):.3f} / {min(k60):.3f}-{max(k60):.3f} | {rx:.3f} | {nrate:.0f}, {nper:.1f}, {psi0:.4f}, "
          f"{p10:.3f}, {pmed:.0f} s, {pmean:.0f} s, {p600:.3f}, {evar:.2f}")
    check(f"{name}: daily amplitude 0 <= a_i <= 0.65", min(s["a"]) >= 0 and max(s["a"]) <= 0.65, s["a"])
    check(f"{name}: standard deviation of log C at least that of log D_i", lc["sd"] >= ld["sd"],
          f"{lc['sd']} / {ld['sd']}")
    check(f"{name}: further trade on the primary's instrument with probability >= 0.6",
          float(np.diag(bl["mix"]).min()) >= 0.6, f"{float(np.diag(bl['mix']).min()):.2f}")
    check(f"{name}: corr(X(t), X(t+u)) >= 1 - u/1200 for every u >= 30 s, both factors", min(margc, margd) >= 0,
          f"margins {margc:+.4f} / {margd:+.4f}")
    check(f"{name}: standard deviation of L_i(t) at most 0.9 x its mean", cv <= 0.9, f"{cv:.3f}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9,
          f"c {s['c']} gamma {s['g']}")
    check(f"{name}: news profile at most 1/30 per s", psi0 <= G.PSI_MAX + 1e-12, f"{psi0:.4f}")
    check(f"{name}: news profile non-increasing on [0, 1800] s, zero beyond",
          bool(np.all(np.diff(dens) <= 1e-12)) and float(G.news_profile(nw, np.array([1800.5]))[0]) == 0.0)
    check(f"{name}: news size variance at most 3 (mean 1)", evar <= 3.0, f"{evar:.2f}")
    check(f"{name}: news loads non-negative", min(nw["load"]) >= 0, nw["load"])
    check(f"{name}: after-news boost 0 <= kappa <= 0.9, window 600 s", 0.0 <= s["kappa"] <= 0.9
          and G.NEWS_WINDOW == 600.0, s["kappa"])
    check(f"{name}: variance of the number of further trades <= 10", lvar <= 10, f"{lvar:.2f}")
    mix = np.asarray(bl["mix"], float)
    check(f"{name}: leg instrument matrix row-stochastic", np.allclose(mix.sum(1), 1.0) and (mix >= 0).all())
    check(f"{name}: decision matrix non-negative", (np.asarray(s["B"]) >= 0).all())

print()
print(f"daily shape: largest / smallest within any one hour: max {max(agg['shp1h']):.3f}; within any 10 minutes: "
      f"max {max(agg['shp10']):.4f}")
print(f"level L_i = C D_i: log-normal mean 1, log-sd {min(agg['sdtot']):.3f}-{max(agg['sdtot']):.3f} (common factor "
      f"{min(agg['sdc']):.2f}-{max(agg['sdc']):.2f}, instrument factor {min(agg['sdd']):.2f}-{max(agg['sdd']):.2f}), "
      f"sd / mean {min(agg['cv']):.3f}-{max(agg['cv']):.3f}; correlation of log L_i and log L_k "
      f"(i != k) {min(agg['xcorr']):.3f}-{max(agg['xcorr']):.3f}; factor correlation time / mean regime "
      f"{min(agg['tau'])}-{max(agg['tau'])} s")
print(f"further trades per decision (0 for a decision that is not a burst): mean {min(agg['lmean']):.2f}-"
      f"{max(agg['lmean']):.2f}, variance {min(agg['lvar']):.2f}-{max(agg['lvar']):.2f}; burst probability "
      f"{min(agg['p']):.2f}-{max(agg['p']):.2f}; legs on the primary instrument w.p. >= {min(agg['stay']):.2f}")
print(f"delay kernel: c {min(agg['c'])}-{max(agg['c'])} s, gamma {min(agg['g'])}-{max(agg['g'])}; mass within 2 s "
      f"{min(agg['k2']):.3f}-{max(agg['k2']):.3f}, within 60 s {min(agg['k60']):.3f}-{max(agg['k60']):.3f}")
print(f"rho(A) {min(agg['rx']):.3f}-{max(agg['rx']):.3f}")
print(f"news: events per day {min(agg['nrate']):.0f}-{max(agg['nrate']):.0f}; expected news-driven decisions per event "
      f"(three instruments) {min(agg['nper']):.1f}-{max(agg['nper']):.1f}; profile max {min(agg['psi0']):.4f}-"
      f"{max(agg['psi0']):.4f} per s; P(delay < 10 s) {min(agg['p10']):.3f}-{max(agg['p10']):.3f}; median delay "
      f"{min(agg['pmed']):.0f}-{max(agg['pmed']):.0f} s; mean {min(agg['pmean']):.0f}-{max(agg['pmean']):.0f} s; "
      f"P(delay > 600 s) {min(agg['p600']):.3f}-{max(agg['p600']):.3f}; size variance {min(agg['evar']):.2f}-"
      f"{max(agg['evar']):.2f}")
print(f"windows: legs {G.LEG_LO}-{G.LEG_HI} s after the primary (true clock, before millisecond rounding); kernel "
      f"support {G.CUT:.0f} s")

print("\n== shipped files")
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
dev = [len(pd.read_csv(TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv")) for k in (1, 2, 3)]
hid = [len(pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")) for k in range(1, 7)]
check("hidden trade counts recorded in ground_truth.json", hid == [gt[f"hidden_{k}"]["n_trades"] for k in range(1, 7)], hid)
check("hidden trade counts between 32,000 and 40,000, no more than the largest development count",
      min(hid) >= 32000 and max(hid) <= 40000 and max(hid) <= max(dev), f"{min(hid)}-{max(hid)} vs {max(dev)}")
print(f"development trades {dev} ({min(dev)}-{max(dev)})")
print(f"hidden trades {hid} ({min(hid)}-{max(hid)}); largest hidden / largest development = "
      f"{max(hid) / max(dev):.4f}")
for k in range(1, 7):
    t = pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")
    tv = t["time"].to_numpy()
    check(f"hidden_{k}: times sorted in [0, 2592000), millisecond resolution, labels 0-2",
          bool(np.all(np.diff(tv) >= 0)) and tv.min() >= 0 and tv.max() < G.T_END
          and set(t["instrument"].unique()) <= {0, 1, 2} and bool(np.allclose(np.round(tv * 1000), tv * 1000)))
n_inst = [n for v in gt.values() for n in v["n_by_instrument"]]
print(f"hidden trades per instrument {min(n_inst)}-{max(n_inst)} ({min(n_inst) / 30:.0f}-{max(n_inst) / 30:.0f} per day)")
for lab, key in (("endogenous", "endogenous_fraction"), ("news", "news_fraction"), ("leg", "leg_share")):
    v = [x for r in gt.values() for x in r[key]]
    print(f"hidden truth: {lab} share of each instrument's trades {min(v):.3f}-{max(v):.3f}")
print("hidden truth: rho(A)", [round(v["spectral_radius"], 3) for v in gt.values()], "news events",
      [v["n_news_events"] for v in gt.values()])
ms = [m for sp in G.SPECS.values() for m in sp["m"]]
bs = [sp["m"][i] / (sp["m"][i] + sp["news"]["rate"] * sp["news"]["load"][i]) for sp in G.SPECS.values() for i in range(3)]
print(f"base decisions as a share of exogenous decisions (rates; all nine specifications): {min(bs):.2f}-{max(bs):.2f}")
print(f"base decisions per day per instrument (base rate x 86400): {min(ms) * 86400:.0f}-{max(ms) * 86400:.0f}")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
