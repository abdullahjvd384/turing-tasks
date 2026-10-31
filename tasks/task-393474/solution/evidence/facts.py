"""Every stated range of the instruction checked against the generator specifications and the generated
files (development and hidden). usage: python facts.py > ../../../tasks/task-393474/solution/evidence/facts.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-393474" / "tests"))
import generate_data as G  # noqa: E402

h = np.linspace(0, 24, 24 * 600 + 1)
print("spec | shape max/min within 1 h | level CV | corr slope*1200 at u=0 (<= 1 required) | kernel c, gamma | calls | max follower delay | min follower delay")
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
    folder = ROOT / "tasks" / "task-393474" / (("environment/data/" + ds) if kind == "dev" else ("tests/data/" + ds.replace("dataset_", "hidden_")))
    pre = "" if kind == "dev" else "hidden_"
    n = len(pd.read_csv(folder / f"{pre}calls.csv"))
    print(f"{name:17s} | {r1:.3f} | {cv:.3f} | {1200 * kappa / tau:.3f} ({form}) | c {min(s['c'])}-{max(s['c'])}, g {min(s['g'])}-{max(s['g'])} | {n} |")
gt = json.load(open(ROOT / "tasks" / "task-393474" / "tests" / "data" / "ground_truth.json"))
print("hidden truth: rho", [round(v["spectral_radius"], 3) for v in gt.values()])
print("hidden truth: response fraction range", min(min(v["response_fraction"]) for v in gt.values()), max(max(v["response_fraction"]) for v in gt.values()))
print("co-evoked delays: generator draws CM_MIN + (W - CM_MIN) * X with X in [0, 1): delays in [%.2f, %.2f] s" % (G.CM_MIN, G.W_CM))
print("salience: spec | form | variance (exact) | largest value (stated support [0, 8]) | mean 1 by construction")
for name, s in G.SPECS.items():
    print(f"  {name:17s} | {s['sal']} | {G.salience_variance(s['sal']):.4f} | {G.salience_max(s['sal']):.3f}")
hv = [G.salience_variance(G.SPECS[f'hidden/dataset_{i}']['sal']) for i in range(1, 7)]
dv = [G.salience_variance(G.SPECS[f'dev/dataset_{i}']['sal']) for i in range(1, 4)]
print("salience variance: hidden", [round(v, 3) for v in hv], "development", [round(v, 3) for v in dv])
print("column sums of A (hidden):", [np.round(np.asarray(G.SPECS[f'hidden/dataset_{i}']['A']).sum(0), 2).tolist() for i in range(1, 7)])
ns_h = [v["n_calls"] for v in gt.values()]
dvt = json.load(open(ROOT / "dev" / "task-393474" / "dev_truth.json"))
ns_d = [v["n_calls"] for v in dvt.values()]
print(f"calls: hidden {min(ns_h)}-{max(ns_h)}, development {min(ns_d)}-{max(ns_d)}, largest hidden / largest development = {max(ns_h) / max(ns_d):.4f}")
