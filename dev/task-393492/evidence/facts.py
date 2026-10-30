"""Every stated range of the instruction checked against the generator specifications and the generated
files (development and hidden). usage: python facts.py > ../../../tasks/task-393492/solution/evidence/facts.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-393492" / "tests"))
import generate_data as G  # noqa: E402

h = np.linspace(0, 24, 24 * 600 + 1)


def bvar(b):
    if b["law"] == "poisson":
        return b["nu"]
    if b["law"] == "geom":
        q = 1.0 / b["nmean"]
        return (1.0 - q) / (q * q)
    return (b["nmax"] ** 2 - 1) / 12.0

print("record.csv start/end:", sorted({tuple(pd.read_csv(p).iloc[0]) for p in list((ROOT / "tasks" / "task-393492").rglob("*record.csv"))}))
print("spec | shape max/min within 1 h | level CV | corr slope*1200 at u=0 (logou: bound holds for u >= 10 s'/(1-s'), <= 30 s required) | kernel c, gamma | trades | burst law (mean later trades per decision) | burst-size variance (<= 10 stated)")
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
    folder = ROOT / "tasks" / "task-393492" / (("environment/data/" + ds) if kind == "dev" else ("tests/data/" + ds.replace("dataset_", "hidden_")))
    pre = "" if kind == "dev" else "hidden_"
    n = len(pd.read_csv(folder / f"{pre}trades.csv"))
    print(f"{name:17s} | {r1:.3f} | {cv:.3f} | {1200 * kappa / tau:.3f} ({form}) | c {min(s['c'])}-{max(s['c'])}, g {min(s['g'])}-{max(s['g'])} | {n} | {s['burst']['law']} p={s['burst']['p']} E[n]={G.burst_mean(s['burst']):.2f} -> {s['burst']['p'] * G.burst_mean(s['burst']):.2f} | {bvar(s['burst']):.2f} |")
gt = json.load(open(ROOT / "tasks" / "task-393492" / "tests" / "data" / "ground_truth.json"))
print("hidden truth: rho", [round(v["spectral_radius"], 3) for v in gt.values()])
print("hidden truth: endogenous fraction range", min(min(v["endogenous_fraction"]) for v in gt.values()), max(max(v["endogenous_fraction"]) for v in gt.values()))
print("hidden truth: burst-trade share range", min(min(v["burst_share"]) for v in gt.values()), max(max(v["burst_share"]) for v in gt.values()))
print("hidden trades:", [v["n_trades"] for v in gt.values()])
print("burst delays: generator draws BURST_MIN + BURST_SPAN * X with X in [0, 1): delays in [%.2f, %.2f] s" % (G.BURST_MIN, G.W_BURST))
