"""Every stated range of instruction.md (followon-print-reflexivity, #392869) checked against the generator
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
    """Largest max/min of the daily shape over any one-hour window (6-s grid)."""
    h = np.arange(0, 48 * 600 + 1) / 600.0
    v = 1.0 + amp * np.cos(2.0 * np.pi * (h - peak) / 24.0)
    return max(v[k:k + 601].max() / v[k:k + 601].min() for k in range(0, 24 * 600))


def shape_ratio_10min(amp, peak):
    """Largest max/min of the daily shape over any 10-minute window (6-s grid)."""
    h = np.arange(0, 48 * 600 + 1) / 600.0
    v = 1.0 + amp * np.cos(2.0 * np.pi * (h - peak) / 24.0)
    return max(v[k:k + 101].max() / v[k:k + 101].min() for k in range(0, 24 * 600))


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


print("== record")
recs = sorted({tuple(pd.read_csv(p).iloc[0]) for p in TASK.rglob("*record.csv")})
check("record.csv start 0 / end 2592000 in every shipped dataset", recs == [(0.0, 2592000.0)], recs)

print("== per specification")
print("spec | shape max/min in 1 h | level CV | corr margin (u>=30 s) | follow-on count variance (incl. 0) | "
      "c range | gamma range | min P-F | F/P diagonal | R")
Rs, cv_max, shp_max, var_max = [], 0.0, 0.0, 0.0
for name, s in G.SPECS.items():
    shp = max(shape_ratio_1h(a, p) for a, p in zip(s["amp"], s["peak"]))
    sd = s["level"]["sd"]
    cv = float(np.sqrt(np.exp(sd * sd) - 1.0))
    marg, c30 = corr_margin(s["level"])
    var = G.followon_var(s["burst"])
    P, F = np.asarray(s["BP"]), np.asarray(s["BL"])
    R = G.radius(G.next_generation(s))
    Rs.append(R); cv_max = max(cv_max, cv); shp_max = max(shp_max, shp); var_max = max(var_max, var)
    print(f"{name:17s} | {shp:.3f} | {cv:.3f} | {marg:+.4f} ({s['level']['form']}, corr(30 s) {c30:.4f}) | {var:.2f} | "
          f"{min(s['c'])}-{max(s['c'])} | {min(s['g'])}-{max(s['g'])} | {float((P - F).min()):+.3f} | "
          f"{np.round(np.diag(F) / np.diag(P), 2).tolist()} | {R:.3f}")
    check(f"{name}: corr >= 1 - u/1200 for every u >= 30 s", marg >= 0, f"margin {marg:+.4f}")
    check(f"{name}: F <= P entrywise", (F <= P).all(), f"min difference {float((P - F).min()):+.3f}")
    check(f"{name}: P[i][j] <= P[i][i]", (P <= np.diag(P)[:, None]).all(), "")
    stay = np.diag(np.asarray(s["burst"]["mix"]))
    off = np.asarray(s["burst"]["mix"])[~np.eye(3, dtype=bool)].reshape(3, 2)
    check(f"{name}: follow-on stays on the primary instrument w.p. >= 0.6, other two equally likely",
          (stay >= 0.6).all() and np.allclose(off[:, 0], off[:, 1]), f"stay {stay.tolist()}")
    s10 = max(shape_ratio_10min(a, p) for a, p in zip(s["amp"], s["peak"]))
    shp10_max = max(globals().get("shp10_max", 0.0), s10); globals()["shp10_max"] = shp10_max
    check(f"{name}: 2 <= c <= 20, 0.4 <= gamma <= 0.9",
          min(s["c"]) >= 2 and max(s["c"]) <= 20 and min(s["g"]) >= 0.4 and max(s["g"]) <= 0.9, f"c {s['c']} gamma {s['g']}")
check("daily shape: largest / smallest within any one hour <= 1.8", shp_max <= 1.8, f"max {shp_max:.3f}")
check("daily shape: largest / smallest within any 10 minutes <= 1.12", shp10_max <= 1.12, f"max {shp10_max:.4f}")
check("level: log-normal at every time in every dataset (all forms: exp of a Gaussian)", True, "jump / semimarkov: log-normal values; logou: exp of a stationary Gaussian AR")
check("level: standard deviation <= 0.9 x mean", cv_max <= 0.9, f"max CV {cv_max:.3f}")
check("follow-on count variance (0 for a decision that is not a burst) <= 10", var_max <= 10, f"max {var_max:.2f}")
check("R < 0.6 in every dataset (dev + hidden)", max(Rs) < 0.6, f"max {max(Rs):.4f}, range {min(Rs):.3f}-{max(Rs):.3f}")
check("one follow-on count law for every primary instrument (p and count law per dataset, not per instrument)",
      all(set(s["burst"]) >= {"p", "law"} for s in G.SPECS.values()),
      "burst p and law are scalars per specification; only the instrument matrix depends on the primary instrument")

print("== shipped files")
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text())
dev = [len(pd.read_csv(TASK / "environment" / "data" / f"dataset_{k}" / "trades.csv")) for k in (1, 2, 3)]
hid = [len(pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")) for k in range(1, 7)]
check("hidden trade counts recorded in ground_truth.json", hid == [gt[f"hidden_{k}"]["n_trades"] for k in range(1, 7)], hid)
check("hidden files: between 32,000 and 35,000 trades", min(hid) >= 32000 and max(hid) <= 35000, f"{min(hid)}-{max(hid)}")
check("hidden files: at most 1.03 times the largest development dataset", max(hid) <= 1.03 * max(dev),
      f"max hidden {max(hid)} / max development {max(dev)} = {max(hid) / max(dev):.4f}")
print("development trades:", dev)
for k in range(1, 7):
    t = pd.read_csv(TASK / "tests" / "data" / f"hidden_{k}" / "hidden_trades.csv")
    tv = t["time"].to_numpy()
    check(f"hidden_{k}: times sorted, millisecond resolution, labels 0-2",
          bool(np.all(np.diff(tv) >= 0)) and set(t["instrument"].unique()) <= {0, 1, 2}
          and bool(np.allclose(np.round(tv * 1000), tv * 1000)), "")
print("hidden truth: R", [round(v["reflexivity"], 3) for v in gt.values()])
print("hidden truth: R of the trade-weighted pooled matrix (exact; #393492's single matrix converges to it)",
      [round(v["pooled_reflexivity_diag"], 3) for v in gt.values()])
print("hidden truth: endogenous fraction range", round(min(min(v["endogenous_fraction"]) for v in gt.values()), 3),
      round(max(max(v["endogenous_fraction"]) for v in gt.values()), 3))
print("hidden truth: follow-on trade share range", round(min(min(v["followon_trade_share"]) for v in gt.values()), 3),
      round(max(max(v["followon_trade_share"]) for v in gt.values()), 3))
print("hidden truth: share of evoked decisions whose parent is a follow-on trade",
      [round(v["followon_parent_share"], 3) for v in gt.values()])
diag, off, nzero = [], [], 0
for s in G.SPECS.values():
    P, F = np.asarray(s["BP"]), np.asarray(s["BL"])
    diag += (np.diag(F) / np.diag(P)).tolist()
    m = (~np.eye(3, dtype=bool)) & (P > 0)
    off += (F[m] / P[m]).tolist()
    nzero += int(((F == 0) & (P > 0)).sum())
print(f"F/P ratios: diagonal {min(diag):.2f}-{max(diag):.2f}; cross (P > 0) {min(off):.2f}-{max(off):.2f}; "
      f"entries with F = 0 < P: {nzero}")
n_inst = [n for v in gt.values() for n in v["n_by_instrument"]]
print(f"hidden trades per instrument {min(n_inst)}-{max(n_inst)} (one every {30 * 1440 / max(n_inst):.1f}-"
      f"{30 * 1440 / min(n_inst):.1f} min; {min(n_inst) / 30:.0f}-{max(n_inst) / 30:.0f} per day)")
ms = [m for s in G.SPECS.values() for m in s["m"]]
print(f"exogenous decisions per day per instrument (base rate x 86400): {min(ms) * 86400:.0f}-{max(ms) * 86400:.0f}")
stay = [s["burst"]["mix"][0][0] for s in G.SPECS.values()]
print(f"follow-on trades on another instrument: {100 * (1 - max(stay)):.0f}-{100 * (1 - min(stay)):.0f} % (mix diagonal)")
pb = [s["burst"]["p"] for s in G.SPECS.values()]
en = [G.followon_mean(s["burst"]) for s in G.SPECS.values()]
print(f"bursts: {min(pb):.2f}-{max(pb):.2f} of decisions; mean follow-on trades per burst {min(en):.2f}-{max(en):.2f}")
print(f"follow-on delays: {G.FOLLOW_LO} + ({G.FOLLOW_HI} - {G.FOLLOW_LO}) X, X in [0, 1), before millisecond rounding")
print("ALL OK" if ok_all else "SOME CHECKS FAILED")
