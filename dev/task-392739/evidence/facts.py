"""Every stated range of the instruction checked against the generator specifications and the generated
files (development and hidden). usage: python facts.py > ../../../tasks/task-392739/solution/evidence/facts.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392739"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

h = np.linspace(0, 24, 24 * 600 + 1)
u = np.arange(30.0, 7200.0, 1.0)
print("spec | shape max/min within 1 h | level CV | min over u >= 30 s of corr(L(t), L(t+u)) - (1 - u/1200) | "
      "kernel c, gamma | calls | record start-end | psi(0+), psi non-decreasing, max psi | times sorted")
counts = {}
for name, s in G.SPECS.items():
    r1 = 0.0
    for a, p in zip(s["amp"], s["peak"]):
        v = G.shape(np.concatenate([h, h[1:] + 24]), a, p)
        w = 600
        r1 = max(r1, max(v[k:k + w + 1].max() / v[k:k + w + 1].min() for k in range(0, 24 * 600, 10)))
    sd, tau, form = s["level"]["sd"], s["level"]["tau"], s["level"]["form"]
    cv = np.sqrt(np.exp(sd * sd) - 1)
    if form == "logou":     # piecewise constant on a 10-s grid: two times u apart are at most u + 10 s apart on it
        corr = (np.exp(sd * sd * np.exp(-(u + 10.0) / tau)) - 1) / (np.exp(sd * sd) - 1)
    elif form == "jump":    # P(no jump in u)
        corr = np.exp(-u / tau)
    else:                   # stationary renewal with gamma(3) regimes of mean tau: P(no renewal in u) >= 1 - u / tau
        corr = 1 - u / tau
    margin = float(np.min(corr - (1 - u / 1200)))
    kind, ds = name.split("/")
    folder = TASK / (("environment/data/" + ds) if kind == "dev" else ("tests/data/" + ds.replace("dataset_", "hidden_")))
    pre = "" if kind == "dev" else "hidden_"
    ev = pd.read_csv(folder / f"{pre}calls.csv")
    rec = pd.read_csv(folder / f"{pre}record.csv")
    counts[name] = len(ev)
    uu = np.linspace(0.001, 599.999, 60000)
    ps = G.psi(uu, s["sil"])
    print(f"{name:17s} | {r1:.3f} | {cv:.3f} | {margin:+.4f} ({form}, tau {tau}) | c {min(s['c'])}-{max(s['c'])}, "
          f"g {min(s['g'])}-{max(s['g'])} | {len(ev)} | record {rec['start'].iloc[0]:.0f}-{rec['end'].iloc[0]:.0f} | "
          f"psi(0+) {ps[0]:.3f}, monotone {bool(np.all(np.diff(ps) >= -1e-12))}, max {ps.max():.4f} ({s['sil']['form']}) | "
          f"sorted {bool(np.all(np.diff(ev['time'].to_numpy()) >= 0))}")
dev_max = max(v for k, v in counts.items() if k.startswith("dev"))
hid = [v for k, v in counts.items() if k.startswith("hidden")]
print(f"hidden calls {min(hid)}-{max(hid)}; largest development dataset {dev_max}; ratio {max(hid) / dev_max:.4f}")
gt = json.load(open(TASK / "tests" / "data" / "ground_truth.json"))
print("hidden truth: rho", [round(v["spectral_radius"], 3) for v in gt.values()])
print("hidden truth: response fraction range", round(min(min(v["response_fraction"]) for v in gt.values()), 4),
      round(max(max(v["response_fraction"]) for v in gt.values()), 4))
print("hidden truth: alarm-call share range", round(min(min(v["coevoked_share"]) for v in gt.values()), 4),
      round(max(max(v["coevoked_share"]) for v in gt.values()), 4))
print("hidden truth: disturbances", [v["n_disturbances"] for v in gt.values()])
print("alarm delays: generator draws CM_MIN + (W - CM_MIN) * X with X in [0, 1): delays in [%.2f, %.2f] s" % (G.CM_MIN, G.W_CM))
print("silence span U = %.0f s; kernel support L = %.0f s" % (G.U_SIL, G.L_CUT))
