"""Every stated range of the instruction checked against the generator specifications and the generated
files (development and hidden). usage: python facts.py > facts.txt (run from tasks/task-381774/solution/evidence/)"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tasks" / "task-381774" / "tests"))
import generate_data as G  # noqa: E402

h = np.linspace(0, 24, 24 * 600 + 1)
print("spec | shape max/min within 1 h | level CV | corr slope*1200 at u=0 (<= 1 required) | kernel c, gamma | unrecorded rate, A[i][3], c_3, gamma_3 | calls")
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
    folder = ROOT / "tasks" / "task-381774" / (("environment/data/" + ds) if kind == "dev" else ("tests/data/" + ds.replace("dataset_", "hidden_")))
    pre = "" if kind == "dev" else "hidden_"
    n = len(pd.read_csv(folder / f"{pre}calls.csv"))
    print(f"{name:17s} | {r1:.3f} | {cv:.3f} | {1200 * kappa / tau:.3f} ({form}) | c {min(s['c'])}-{max(s['c'])}, g {min(s['g'])}-{max(s['g'])} | mu {s['un']['mu']}, B {min(s['un']['B'])}-{max(s['un']['B'])}, c {s['un']['c']}, g {s['un']['g']} | {n} |")
gt = json.load(open(ROOT / "tasks" / "task-381774" / "tests" / "data" / "ground_truth.json"))
print("hidden truth: rho", [round(v["spectral_radius"], 3) for v in gt.values()])
print("hidden truth: response fraction range", min(min(v["response_fraction"]) for v in gt.values()), max(max(v["response_fraction"]) for v in gt.values()))
print("co-evoked delays: generator draws CM_MIN + (W - CM_MIN) * X with X in [0, 1): delays in [%.2f, %.2f] s" % (G.CM_MIN, G.W_CM))
dev_n = [len(pd.read_csv(ROOT / "tasks" / "task-381774" / "environment" / "data" / f"dataset_{k}" / "calls.csv")) for k in (1, 2, 3)]
hid_n = [v["n_calls"] for v in gt.values()]
print("development calls", dev_n, "hidden calls", hid_n, "max hidden / max development %.4f" % (max(hid_n) / max(dev_n)))
print("hidden truth: share of recorded calls evoked by an unrecorded call", [[round(x, 3) for x in v["unrecorded_child_share"]] for v in gt.values()])
