"""Numbers behind the README's Physical premise table and data-generation section, and the text plots of the synthetic data.
Computed from the generator's SPECS, ground_truth.json and the data files (no fitting). usage: python premise_facts.py <task_dir>"""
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
SHIFT_H = G.SESSION / 3600.0


def quant(c, g, q):
    z = 1.0 - (1.0 + L / c) ** (-g)
    return c * ((1.0 - q * z) ** (-1.0 / g) - 1.0)


def beyond(c, g, s):
    z = 1.0 - (1.0 + L / c) ** (-g)
    return 1.0 - (1.0 - (1.0 + s / c) ** (-g)) / z


meds, q90s, b100, rec = [], [], [], []
print("Per hidden set: recorded stops, per shift, per hour (line, all stations); outage minutes per shift; delay median and 90 % by station.")
for k, sp in HID.items():
    key = "hidden_" + k.split("_")[-1]
    n = TRUTH[key]["n_recorded"]; rec.append(n)
    rows = (TASK / "tests/data" / key / "hidden_outages.csv").read_text().splitlines()[1:]
    out = sum(float(b) - float(a) for a, b in (r.split(",") for r in rows)) / 20 / 60
    m = [round(quant(c, g, .5), 1) for c, g in zip(sp["c"], sp["g"])]
    q = [round(quant(c, g, .9), 1) for c, g in zip(sp["c"], sp["g"])]
    b = [round(beyond(c, g, 100.0), 3) for c, g in zip(sp["c"], sp["g"])]
    meds += m; q90s += q; b100 += b
    print(f"{key}: recorded {n}; per shift {n / 20:.0f}; per hour {n / 20 / SHIFT_H:.0f}; per station per shift {n / 60:.0f}; outage min/shift {out:.1f} "
          f"({out * 60 / G.SESSION:.3f}); delay median {m}, 90 % {q}, beyond 100 s {b}; dwell {sp['dwell']} s; spectral radius {TRUTH[key]['spectral_radius']:.3f}")
print(f"ranges: delay median {min(meds)}-{max(meds)} s; 90 % {min(q90s)}-{max(q90s)} s; beyond 100 s {min(b100)}-{max(b100)}; recorded per shift {min(rec) / 20:.0f}-{max(rec) / 20:.0f}; "
      f"per hour {min(rec) / 20 / SHIFT_H:.0f}-{max(rec) / 20 / SHIFT_H:.0f}; per station per shift {min(rec) / 60:.0f}-{max(rec) / 60:.0f}")
Ad = [s["A"][i][i] for s in HID.values() for i in range(3)]
Ao = [s["A"][i][j] for s in HID.values() for i in range(3) for j in range(3) if i != j]
print(f"A diagonal {min(Ad)}-{max(Ad)}; off-diagonal {min(Ao)}-{max(Ao)}; m {min(x for s in HID.values() for x in s['m'])}-{max(x for s in HID.values() for x in s['m'])} /s; "
      f"c {min(x for s in HID.values() for x in s['c'])}-{max(x for s in HID.values() for x in s['c'])}; gamma {min(x for s in HID.values() for x in s['g'])}-{max(x for s in HID.values() for x in s['g'])}; "
      f"dwell {min(s['dwell'] for s in HID.values())}-{max(s['dwell'] for s in HID.values())} s; lev_sd {set(s['lev_sd'] for s in HID.values())}; sd/mean {np.sqrt(np.exp(1.1 ** 2) - 1):.3f}; "
      f"depth {min(x for s in HID.values() for x in s['depth'])}-{max(x for s in HID.values() for x in s['depth'])}; skew {min(x for s in HID.values() for x in s['skew'])}-{max(x for s in HID.values() for x in s['skew'])}")
print(f"truth: cascade size {min(x for t in TRUTH.values() for x in t['cascade_size']):.2f}-{max(x for t in TRUTH.values() for x in t['cascade_size']):.2f}; "
      f"load reduction {min(x for t in TRUTH.values() for x in t['load_reduction']):.3f}-{max(x for t in TRUTH.values() for x in t['load_reduction']):.3f}; "
      f"spectral radius {min(t['spectral_radius'] for t in TRUTH.values()):.3f}-{max(t['spectral_radius'] for t in TRUTH.values()):.3f}")
print("regime changes per hour " + ", ".join(f"{3600 / s['dwell']:.1f}" for s in HID.values()) + "; a pallet of 8,169 cans lasting the mean regime means cans per minute "
      + ", ".join(f"{8169 / (s['dwell'] / 60):.0f}" for s in HID.values()) + "; one standard deviation of the log change between consecutive regimes "
      f"{1.1 * 2 ** .5:.3f}, a factor {np.exp(1.1 * 2 ** .5):.2f}")
print("seeds: development", [G.SPECS[k]["seed"] for k in G.SPECS if k.startswith("dev/")], "hidden", [s["seed"] for s in HID.values()])

# ------------------------------------------------------------------ text plots
d = TASK / "environment/data/dataset_1"
st = list(csv.DictReader(open(d / "stops.csv")))
t = np.array([float(r["time"]) for r in st]); s = np.array([int(r["station"]) for r in st])
sh = list(csv.DictReader(open(d / "shifts.csv")))[0]
t0, t1 = float(sh["start"]), float(sh["end"])
print("\nPLOT 1. Development dataset 1, first shift: recorded stops per 5 minutes, one column per station (0, 1, 2). The common abrupt swings are the shared level.")
edges = np.arange(t0, t1 + 1, 300.0)
H = np.array([np.histogram(t[s == j], edges)[0] for j in range(3)])
for k in range(0, H.shape[1], 1):
    print(f"{(edges[k] - t0) / 3600:4.2f} h |{H[0, k]:3d} {H[1, k]:3d} {H[2, k]:3d} | " + "#" * int(H[:, k].sum()))
print("\nPLOT 2. Same dataset, all shifts: share of recorded stops whose next stop on any station comes within the lag (observed), against a Poisson process of the same mean rate.")
gaps = []
for r in csv.DictReader(open(d / "shifts.csv")):
    x = t[(t >= float(r["start"])) & (t < float(r["end"]))]
    gaps.append(np.diff(x))
gaps = np.concatenate(gaps)
rate = 1.0 / gaps.mean()
for lag in (1, 3, 10, 30, 100, 300, 600):
    o = float((gaps <= lag).mean()); p = 1.0 - float(np.exp(-rate * lag))
    print(f"{lag:4d} s  observed {o:5.3f} |{'#' * int(round(o * 50)):<50}|")
    print(f"        Poisson  {p:5.3f} |{'.' * int(round(p * 50)):<50}|")
