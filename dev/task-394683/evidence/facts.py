"""Every stated range of the instruction checked against the generator specifications and the generated
files (development and hidden). usage: python facts.py > ../../../tasks/task-394683/solution/evidence/facts.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-394683"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

h = np.linspace(0, 24, 24 * 600 + 1)


def bvar(b):
    if b["law"] == "poisson":
        return b["nu"]
    if b["law"] == "geom":
        q = 1.0 / b["nmean"]
        return (1.0 - q) / (q * q)
    return (b["nmax"] ** 2 - 1) / 12.0


def gap_range(pl, n=200000):
    x = np.array([G.gap_draw(np.random.default_rng(7), pl)])
    rng = np.random.default_rng(11)
    x = np.array([G.gap_draw(rng, pl) for _ in range(20000)])
    return x.min(), x.mean(), x.max()


print("record.csv start/end:", sorted({tuple(pd.read_csv(p).iloc[0]) for p in list(TASK.rglob("*record.csv"))}))
print("spec | shape max/min within 1 h (<= 1.8) | level CV (<= 0.9) | corr slope*1200 at u=0 | kernel c, gamma (one per dataset) "
      "| trades | burst: p, E[n], variance (<= 10) | plan law: E[K] (<= 3), max K (<= 12) | gaps: min / mean / max of 20000 draws")
sizes = {}
for name, s in G.SPECS.items():
    r1 = 0.0
    for a, p in zip(s["amp"], s["peak"]):
        v = G.shape(np.concatenate([h, h[1:] + 24]), a, p)
        w = 600
        mx = max(v[k:k + w + 1].max() / v[k:k + w + 1].min() for k in range(0, 24 * 600, 10))
        r1 = max(r1, mx)
    sd, tau, form = s["level"]["sd"], s["level"]["tau"], s["level"]["form"]
    cv = np.sqrt(np.exp(sd * sd) - 1)
    kappa = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1) if form == "logou" else 1.0
    kind, ds = name.split("/")
    folder = TASK / (("environment/data/" + ds) if kind == "dev" else ("tests/data/" + ds.replace("dataset_", "hidden_")))
    pre = "" if kind == "dev" else "hidden_"
    n = len(pd.read_csv(folder / f"{pre}trades.csv"))
    sizes[name] = n
    pmf = G.plan_pmf(s["plan"])
    kmax = int(np.flatnonzero(pmf > 0).max() + 1)
    g0, g1, g2 = gap_range(s["plan"])
    assert len(set(s["c"])) == 1 and len(set(s["g"])) == 1
    print(f"{name:17s} | {r1:.3f} | {cv:.3f} | {1200 * kappa / tau:.3f} ({form}) | c {s['c'][0]}, g {s['g'][0]} | {n} | "
          f"{s['burst']['law']} p={s['burst']['p']} E[n]={G.burst_mean(s['burst']):.2f} var={bvar(s['burst']):.2f} | "
          f"{s['plan']['law']} E[K]={G.plan_mean(s['plan']):.3f} maxK={kmax} | {s['plan']['gap']} {g0:.1f} / {g1:.1f} / {g2:.1f}")
gt = json.load(open(TASK / "tests" / "data" / "ground_truth.json"))
dev_max = max(v for k, v in sizes.items() if k.startswith("dev"))
hid = [v for k, v in sizes.items() if k.startswith("hidden")]
print("hidden truth: rho", [round(v["spectral_radius"], 3) for v in gt.values()])
print("hidden truth: endogenous fraction range", round(min(min(v["endogenous_fraction"]) for v in gt.values()), 4),
      round(max(max(v["endogenous_fraction"]) for v in gt.values()), 4))
print("hidden truth: burst-trade share range", round(min(min(v["burst_share"]) for v in gt.values()), 4),
      round(max(max(v["burst_share"]) for v in gt.values()), 4))
print("hidden truth: continuation-decision share range", round(min(min(v["continuation_share"]) for v in gt.values()), 4),
      round(max(max(v["continuation_share"]) for v in gt.values()), 4))
print(f"hidden trades: {hid}; range {min(hid)}-{max(hid)}; largest development dataset {dev_max}; ratio {max(hid) / dev_max:.4f}")
print("burst delays: generator draws BURST_MIN + BURST_SPAN * X with X in [0, 1): delays in [%.2f, %.2f] s" % (G.BURST_MIN, G.W_BURST))
print("gaps: rejection to [%.0f, %.0f] s; plan lengths capped at %d" % (G.GAP_LO, G.GAP_HI, G.KMAX))
