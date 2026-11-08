"""Numbers behind the README's Physical premise table and data-generation section, and the text plots of the synthetic data,
computed from the generator's SPECS, ground_truth.json and the data files (no fitting). usage: python premise_facts.py <task_dir>"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

TASK = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(TASK / "tests"))
sys.dont_write_bytecode = True
import generate_data as G  # noqa: E402

TRUTH = json.loads((TASK / "tests/data/ground_truth.json").read_text())
L = 600.0
HID = {k: v for k, v in G.SPECS.items() if k.startswith("hidden/")}
HOURS = 20 * G.SESSION / 3600.0


def quant(c, g, q):
    z = 1.0 - (1.0 + L / c) ** (-g)
    return c * ((1.0 - q * z) ** (-1.0 / g) - 1.0)


def beyond(c, g, s):
    z = 1.0 - (1.0 + L / c) ** (-g)
    return 1.0 - (1.0 - (1.0 + s / c) ** (-g)) / z


print("Per hidden set: recorded trades per hour of session (primary exchange / other lit exchanges / off-exchange), off-exchange share, delay median and 90 % (s),")
print("share of delays beyond 60 s and within 1 s, outage minutes per session, mean regime length (s), spectral radius.")
rate = {0: [], 1: [], 2: []}; share = []; meds = []; q90 = []; b60 = []; outm = []; w1 = []; tot = []
for k, sp in HID.items():
    key = "hidden_" + k.split("_")[-1]
    ty = np.array([int(r["type"]) for r in csv.DictReader(open(TASK / "tests/data" / key / "hidden_events.csv"))])
    n = np.bincount(ty, minlength=3)
    for j in range(3):
        rate[j].append(n[j] / HOURS)
    share.append(n[2] / n.sum()); tot.append(n.sum() / HOURS)
    rows = (TASK / "tests/data" / key / "hidden_outages.csv").read_text().splitlines()[1:]
    om = sum(float(b) - float(a) for a, b in (r.split(",") for r in rows)) / 20 / 60
    outm.append(om)
    m = [round(quant(c, g, .5), 1) for c, g in zip(sp["c"], sp["g"])]
    q = [round(quant(c, g, .9)) for c, g in zip(sp["c"], sp["g"])]
    b = [round(beyond(c, g, 60.0), 2) for c, g in zip(sp["c"], sp["g"])]
    w = [round(1 - beyond(c, g, 1.0), 3) for c, g in zip(sp["c"], sp["g"])]
    meds += m; q90 += q; b60 += b; w1 += w
    print(f"{key}: per hour {n[0] / HOURS:5.1f} / {n[1] / HOURS:5.1f} / {n[2] / HOURS:5.1f}; all {n.sum() / HOURS:5.1f}; off-exchange share {n[2] / n.sum():.3f}; delay median {m}, 90 % {q}, "
          f"beyond 60 s {b}, within 1 s {w}; outage min/session {om:4.1f} ({om * 60 / G.SESSION:.3f}); mean regime {sp['dwell']} s; rho {TRUTH[key]['spectral_radius']:.3f}")
print(f"ranges: primary {min(rate[0]):.0f}-{max(rate[0]):.0f}/h, other lit {min(rate[1]):.0f}-{max(rate[1]):.0f}/h, off-exchange {min(rate[2]):.0f}-{max(rate[2]):.0f}/h, all {min(tot):.0f}-{max(tot):.0f}/h, "
      f"off-exchange share {min(share):.3f}-{max(share):.3f}; within 1 s {min(w1)}-{max(w1)}; delay median {min(meds)}-{max(meds)} s, 90 % {min(q90)}-{max(q90)} s, beyond 60 s {min(b60)}-{max(b60)}; "
      f"outage {min(outm):.1f}-{max(outm):.1f} min per session")
d = [s["dwell"] for s in HID.values()]
print(f"activity level: mean regime length {min(d)}-{max(d)} s ({min(d) / 60:.1f}-{max(d) / 60:.1f} min), changes per hour {3600 / max(d):.1f}-{3600 / min(d):.1f}; "
      f"exponential lengths: share under 1 min {1 - np.exp(-60 / max(d)):.3f}-{1 - np.exp(-60 / min(d)):.3f}, under 2 min {1 - np.exp(-120 / max(d)):.3f}-{1 - np.exp(-120 / min(d)):.3f}; "
      f"lognormal log-sd 1.1: sd/mean {np.sqrt(np.exp(1.21) - 1):.3f}, one sd of the change between consecutive regimes a factor {np.exp(1.1 * 2 ** .5):.2f}")
Ad = [s["A"][i][i] for s in HID.values() for i in range(3)]
Ao = [s["A"][i][j] for s in HID.values() for i in range(3) for j in range(3) if i != j]
print(f"A diagonal {min(Ad)}-{max(Ad)}; off-diagonal up to {max(Ao)}; spectral radius {min(t['spectral_radius'] for t in TRUTH.values()):.3f}-"
      f"{max(t['spectral_radius'] for t in TRUTH.values()):.3f}; c {min(x for s in HID.values() for x in s['c'])}-{max(x for s in HID.values() for x in s['c'])} s, "
      f"gamma {min(x for s in HID.values() for x in s['g'])}-{max(x for s in HID.values() for x in s['g'])}; m {min(x for s in HID.values() for x in s['m'])}-"
      f"{max(x for s in HID.values() for x in s['m'])} /s; depth {min(x for s in G.SPECS.values() for x in s['depth'])}-{max(x for s in G.SPECS.values() for x in s['depth'])}, "
      f"skew {min(x for s in G.SPECS.values() for x in s['skew'])}-{max(x for s in G.SPECS.values() for x in s['skew'])}")
print("seeds: development", [G.SPECS[k]["seed"] for k in G.SPECS if k.startswith("dev/")], "hidden", [s["seed"] for s in HID.values()])

dd = TASK / "environment/data/dataset_1"
rows = list(csv.DictReader(open(dd / "events.csv")))
t = np.array([float(r["time"]) for r in rows]); k = np.array([int(r["type"]) for r in rows])
b0 = next(csv.DictReader(open(dd / "sessions.csv")))
t0 = float(b0["start"])
print("\nPLOT 1. Development dataset 1, first session, first 2 hours: recorded trades per 5 minutes (primary, other lit, off-exchange).")
edges = t0 + 300.0 * np.arange(25)
H = np.array([np.histogram(t[k == j], edges)[0] for j in range(3)])
for b in range(24):
    print(f"{(edges[b] - t0) / 3600:4.2f} h |{H[0, b]:3d} {H[1, b]:3d} {H[2, b]:3d} | " + "#" * int(H[:, b].sum()))
print("\nPLOT 2. Same dataset, lit trades only (types 0 and 1, millisecond times): share followed by another such event within the lag, against a")
print("Poisson process of the same mean rate.")
x = np.sort(t[k < 2]); g = np.diff(x); g = g[g < 3600.0]; r = 1.0 / g.mean()
for lag in (1, 3, 10, 30, 100, 300, 600):
    o = float((g <= lag).mean()); p = 1.0 - float(np.exp(-r * lag))
    print(f"{lag:4d} s  observed {o:5.3f} |{'#' * int(round(o * 50)):<50}|")
    print(f"        Poisson  {p:5.3f} |{'.' * int(round(p * 50)):<50}|")
ot = t[k == 2]
print(f"\nOff-exchange trades on whole minutes: {np.mean(np.isclose(ot % 60.0, 0.0)):.3f} of {len(ot)} recorded times are multiples of 60 s.")

print("\nIntraday shape in the hidden data: recorded trades in the first and last 30 minutes per 30 minutes of the middle two hours (11:45-13:45), all types.")
for k in HID:
    key = "hidden_" + k.split("_")[-1]
    tt = np.array([float(r["time"]) for r in csv.DictReader(open(TASK / "tests/data" / key / "hidden_events.csv"))])
    tau = (tt - G.OPEN) % G.DAY
    first = np.sum(tau < 1800); last = np.sum(tau >= G.SESSION - 1800); mid = np.sum((tau >= 8100) & (tau < 15300)) / 4
    print(f"{key}: first 30 min {first / mid:4.2f} x, last 30 min {last / mid:4.2f} x the middle; share of all trades in the first and last 30 min {(first + last) / len(tt):.3f}")
x = np.linspace(-1, 1, 23401)
prof = {dk: (1 + dk[0] * x * x + dk[1] * x) / (1 + dk[0] / 3) for dk in ((3, 0), (8, 0), (8, .9), (8, -.5))}
print("background profile only, (first 30 min, last 30 min) over the middle two hours:",
      {dk: (round(float(v[:1800].mean() / v[8100:15300].mean()), 2), round(float(v[-1800:].mean() / v[8100:15300].mean()), 2)) for dk, v in prof.items()})
print("\nAutocorrelation of 5-minute trade counts (all types, each bin's mean over the 20 sessions removed), lags 1, 2, 3, 6, 12 bins (5-60 min):")
for k in HID:
    key = "hidden_" + k.split("_")[-1]
    tt = np.array([float(r["time"]) for r in csv.DictReader(open(TASK / "tests/data" / key / "hidden_events.csv"))])
    X = np.array([np.histogram(tt, d * G.DAY + G.OPEN + 300.0 * np.arange(79))[0] for d in range(20)], float)
    X = X - X.mean(axis=0)
    print(f"{key}: {[round(float((X[:, :-lag] * X[:, lag:]).mean() / (X * X).mean()), 2) for lag in (1, 2, 3, 6, 12)]}")
print("Day-to-day variation of the daily mean activity level (sd of the session mean of L / its mean), from the generator law (approximation 2 * dwell / session for a jump process):",
      [round(float(np.sqrt((np.exp(1.21) - 1) * 2 * sp["dwell"] / G.SESSION)), 3) for sp in HID.values()])

print("\nPairs of lit trades on different venues (type 0 and type 1) within 5 ms of each other, per hidden set (lit trades in brackets):")
for k in HID:
    key = "hidden_" + k.split("_")[-1]
    rows = list(csv.DictReader(open(TASK / "tests/data" / key / "hidden_events.csv")))
    tt = np.array([float(r["time"]) for r in rows]); ty = np.array([int(r["type"]) for r in rows])
    lit = ty < 2; x, y = tt[lit], ty[lit]; o = np.argsort(x, kind="stable"); x, y = x[o], y[o]
    pairs = sum(int(np.sum((x[j:] - x[:-j] <= 0.005) & (y[j:] != y[:-j]))) for j in range(1, 6))
    print(f"{key}: {pairs} ({int(lit.sum())})")

print("\nOff-exchange share of the trades by half-hour of the session (pooled over the 20 sessions; min-max over the 13 half-hours), and of")
print("5-minute counts with at least 10 trades (5 % and 95 % quantiles), per hidden set:")
for k in HID:
    key = "hidden_" + k.split("_")[-1]
    rows = list(csv.DictReader(open(TASK / "tests/data" / key / "hidden_events.csv")))
    tt = np.array([float(r["time"]) for r in rows]); ty = np.array([int(r["type"]) for r in rows])
    tau = (tt - G.OPEN) % G.DAY; hh = np.minimum((tau // 1800).astype(int), 12)
    sh = [float(np.mean(ty[hh == b] == 2)) for b in range(13)]
    b5 = ((tt - G.OPEN) // 300).astype(int)
    n = np.bincount(b5); n2 = np.bincount(b5, weights=(ty == 2).astype(float))
    ok = n >= 10; q = np.quantile(n2[ok] / n[ok], [0.05, 0.95])
    print(f"{key}: half-hours {min(sh):.3f}-{max(sh):.3f}; 5-min bins {q[0]:.2f}-{q[1]:.2f}")
