"""Every stated range of instruction.md (informed-trade-cascades, #382876) checked against the generator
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


def shape_ratio_1h(amp, peak):
    """Largest max/min of the daily shape over any one-hour window (6-s grid, windows every 6 s)."""
    h = np.arange(0, 48 * 600 + 1) / 600.0
    v = G.daily_shape(h, amp, peak)
    w = 600
    return max(v[k:k + w + 1].max() / v[k:k + w + 1].min() for k in range(0, 24 * 600, 1))


def corr_margin(lev):
    """min over u >= 30 s of corr(L(t), L(t+u)) - (1 - u/1200), and the form's corr at u = 30 s."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    u = np.r_[np.arange(30.0, 3000.0, 1.0), np.arange(3000.0, 20000.0, 50.0)]
    if form == "jump":                     # fresh independent values at Poisson switches: corr = P(no switch in u)
        c = np.exp(-u / tau)
    elif form == "semimarkov":             # stationary renewal, gamma(3) regimes of mean tau: P(no renewal in u)
        dist = stats.gamma(3.0, scale=tau / 3.0)
        x = np.linspace(0.0, 40.0 * tau, 400001)
        sf = dist.sf(x)
        tail = np.cumsum(sf[::-1])[::-1] * (x[1] - x[0])     # integral_x^inf S
        c = np.interp(u, x, tail) / tau
    else:                                  # log-OU constant on a 10-s grid: grid lag at most u + 10 s
        lag = u + G.OU_STEP
        c = (np.exp(sd * sd * np.exp(-lag / tau)) - 1.0) / (np.exp(sd * sd) - 1.0)
    return float((c - (1.0 - u / 1200.0)).min()), float(c[0])


def further_variance_with_zeros(bl):
    """Variance of the number of further trades of a decision (0 if not a burst)."""
    m, v = G.burst_count_moments(bl)
    p = bl["p"]
    return p * (v + m * m) - (p * m) ** 2


print("== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("== per specification")
print("spec | shape max/min in 1 h | level CV | corr margin (u>=30 s) | further-trade count variance (incl. 0) | "
      "c range | gamma range | min B0-B1 | R | R with B0")
Rs, cv_max, shp_max, var_max = [], 0.0, 0.0, 0.0
for name, s in G.SPECS.items():
    shp = max(shape_ratio_1h(a, p) for a, p in zip(s["amp"], s["peak"]))
    sd = s["level"]["sd"]
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    marg, c30 = corr_margin(s["level"])
    var = further_variance_with_zeros(s["burst"])
    B0, B1 = np.asarray(s["B0"]), np.asarray(s["B1"])
    M = G.further_trades(s)
    R = G.spectral_radius((np.eye(3) + M) @ B1)
    R0 = G.spectral_radius((np.eye(3) + M) @ B0)
    Rs.append(R); cv_max = max(cv_max, cv); shp_max = max(shp_max, shp); var_max = max(var_max, var)
    print(f"{name:17s} | {shp:.3f} | {cv:.3f} | {marg:+.4f} ({s['level']['form']}, corr(30 s) {c30:.4f}) | {var:.2f} | "
          f"{min(s['c'])}-{max(s['c'])} | {min(s['g'])}-{max(s['g'])} | {float((B0 - B1).min()):+.3f} | {R:.3f} | {R0:.3f}")
    check(f"{name}: corr >= 1 - u/1200 for every u >= 30 s", marg >= 0, f"margin {marg:+.4f}")
    check(f"{name}: B0 >= B1 entrywise", (B0 >= B1).all(), f"min difference {float((B0 - B1).min()):+.3f}")
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9, f"c {s['c']} gamma {s['g']}")
check("daily shape: largest / smallest within any one hour <= 1.8", shp_max <= 1.8, f"max {shp_max:.3f}")
check("level: standard deviation <= 0.9 x mean", cv_max <= 0.9, f"max CV {cv_max:.3f}")
check("further-trade count variance (0 for a single-trade decision) <= 10", var_max <= 10, f"max {var_max:.2f}")
check("R < 0.65 in every dataset (dev + hidden)", max(Rs) < 0.65, f"max {max(Rs):.4f}, range {min(Rs):.3f}-{max(Rs):.3f}")
same_law = all(set(s["burst"]) >= {"p", "law"} for s in G.SPECS.values())
check("one further-trade count law for every primary instrument (p and size law per dataset, not per instrument)",
      same_law, "burst p and law are scalars per specification; only the instrument mix depends on the primary instrument")

print("== shipped files")
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
dev = [len(pd.read_csv(TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv")) for k in (1, 2, 3)]
hid = [len(pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")) for k in range(1, 7)]
check("hidden trade counts recorded in ground_truth.json", hid == [gt[f"hidden_{k}"]["n_trades"] for k in range(1, 7)], hid)
check("hidden files: between 32,000 and 36,000 trades", min(hid) >= 32000 and max(hid) <= 36000, f"{min(hid)}-{max(hid)}")
check("hidden files: no more than the largest development dataset", max(hid) <= max(dev),
      f"max hidden {max(hid)} / max development {max(dev)} = {max(hid) / max(dev):.4f}")
print("development trades:", dev)
for k in range(1, 7):
    t = pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")
    check(f"hidden_{k}: times sorted, millisecond resolution, labels 0-2",
          bool(np.all(np.diff(t["time"].to_numpy()) >= 0)) and set(t["instrument"].unique()) <= {0, 1, 2}
          and bool(np.allclose(np.round(t["time"].to_numpy() * 1000), t["time"].to_numpy() * 1000)), "")
print("hidden truth: R", [round(v["reflexivity"], 3) for v in gt.values()])
print("hidden truth: R with B0 (one generation only)", [round(v["reflexivity_exogenous_trades"], 3) for v in gt.values()])
print("hidden truth: pooled-type radius (#393492's model converges to it)", [round(v["reflexivity_pooled"], 3) for v in gt.values()],
      "gap", [round(v["reflexivity_pooled"] - v["reflexivity"], 3) for v in gt.values()])
print("hidden truth: endogenous fraction range", round(min(min(v["endogenous_fraction"]) for v in gt.values()), 3),
      round(max(max(v["endogenous_fraction"]) for v in gt.values()), 3))
print("hidden truth: further-trade share range", round(min(min(v["further_trade_share"]) for v in gt.values()), 3),
      round(max(max(v["further_trade_share"]) for v in gt.values()), 3))
ratios = []
for s in G.SPECS.values():
    B0, B1 = np.asarray(s["B0"]), np.asarray(s["B1"])
    with np.errstate(divide="ignore", invalid="ignore"):
        ratios.append(np.where(B1 > 0, B0 / B1, np.nan))
diag = np.concatenate([np.diag(r) for r in ratios]); off = np.concatenate([r[~np.eye(3, dtype=bool)] for r in ratios])
n_inf = sum(int(((np.asarray(s["B1"]) == 0) & (np.asarray(s["B0"]) > 0)).sum()) for s in G.SPECS.values())
print(f"B0/B1 ratios: diagonal {np.nanmin(diag):.2f}-{np.nanmax(diag):.2f}; cross (B1 > 0) {np.nanmin(off):.2f}-{np.nanmax(off):.2f}; "
      f"entries with B1 = 0 < B0: {n_inf}")
print(f"burst delays: BURST_LO + (BURST_HI - BURST_LO) X, X in [0, 1): [{G.BURST_LO}, {G.BURST_HI}] s before millisecond rounding")
n_exo = [round(n * (1 - f)) for v in gt.values() for n, f in zip(v["n_by_instrument"], v["endogenous_fraction"])]
n_endo = [round(n * f) for v in gt.values() for n, f in zip(v["n_by_instrument"], v["endogenous_fraction"])]
n_inst = [n for v in gt.values() for n in v["n_by_instrument"]]
print(f"hidden parent trades per instrument and file: exogenous >= {min(n_exo)}, endogenous >= {min(n_endo)}; "
      f"trades per instrument {min(n_inst)}-{max(n_inst)} (one every {30 * 1440 / max(n_inst):.1f}-{30 * 1440 / min(n_inst):.1f} min)")
print(f"exogenous decisions per day per instrument (base rate x 86400): "
      f"{min(m for s in G.SPECS.values() for m in s['m']) * 86400:.0f}-{max(m for s in G.SPECS.values() for m in s['m']) * 86400:.0f}")
print(f"further trades on another instrument: {100 * (1 - max(s['burst']['mix'] for s in G.SPECS.values())):.0f}-"
      f"{100 * (1 - min(s['burst']['mix'] for s in G.SPECS.values())):.0f} % of the further trades (mix diagonal)")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
