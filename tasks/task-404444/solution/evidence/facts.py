"""Every stated range of the instruction checked against the generator specifications and the generated
files (development and hidden). usage: python facts.py > ../../../tasks/task-404444/solution/evidence/facts.txt"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks" / "task-404444" / "tests"))
import generate_data as G  # noqa: E402

LAGS = (60, 120, 300, 600, 900, 1200)


def level_corr(lev, seed, reps=6):
    """Empirical corr(L(t), L(t+u)) of the generated (capped, normalised) level, pooled over reps 30-day paths,
    on a 10-s grid."""
    rng = np.random.default_rng(seed)
    grid = np.arange(0.0, G.T_END, 10.0)
    xs = []
    for _ in range(reps):
        ts, lv = G.level_path(rng, lev)
        xs.append(lv[np.searchsorted(ts, grid, side="right") - 1])
    out = []
    for u in LAGS:
        k = u // 10
        a = np.concatenate([x[:-k] for x in xs]); b = np.concatenate([x[k:] for x in xs])
        out.append(float(np.corrcoef(a, b)[0, 1]))
    return out


h = np.linspace(0, 24, 24 * 600 + 1)
print("spec | shape max/min within 1 h (<= 1.8) | rho(A) (< 0.36) | kernel c, gamma | calls | level: realised CV "
      "(<= 0.9), max (<= 2.5) | corr(L(t), L(t+u)) - (1 - u/1200) at u = " + ", ".join(map(str, LAGS)) + " s (>= 0)")
ns = {"dev": [], "hidden": []}
for idx, (name, s) in enumerate(G.SPECS.items()):
    r1 = 0.0
    for a, p in zip(s["amp"], s["peak"]):
        v = G.shape(np.concatenate([h, h[1:] + 24]), a, p)
        w = 600
        r1 = max(r1, max(v[k:k + w + 1].max() / v[k:k + w + 1].min() for k in range(0, 24 * 600, 10)))
    kind, ds = name.split("/")
    folder = ROOT / "tasks" / "task-404444" / (("environment/data/" + ds) if kind == "dev" else ("tests/data/" + ds.replace("dataset_", "hidden_")))
    pre = "" if kind == "dev" else "hidden_"
    calls = pd.read_csv(folder / f"{pre}calls.csv")
    n = len(calls); ns[kind].append(n)
    assert calls["time"].is_monotonic_increasing and set(calls["species"]) == {0, 1, 2}
    rho = float(max(abs(np.linalg.eigvals(np.asarray(s["A"])))))
    cr = level_corr(s["level"], 7000 + idx)
    margin = [c - (1 - u / 1200) for c, u in zip(cr, LAGS)]
    print(f"{name:17s} | {r1:.3f} | {rho:.3f} | c {min(s['c'])}-{max(s['c'])}, g {min(s['g'])}-{max(s['g'])} | {n} | "
          f"{s['level']['form']} tau {s['level']['tau']} | " + " ".join(f"{m:+.3f}" for m in margin))
for label, path in (("dev", ROOT / "dev" / "task-404444" / "dev_truth.json"),
                    ("hidden", ROOT / "tasks" / "task-404444" / "tests" / "data" / "ground_truth.json")):
    tr = json.load(open(path))
    st = [x for v in tr.values() for x in v["level_stats"]]
    print(f"{label} realised level: CV {min(x['cv'] for x in st):.3f}-{max(x['cv'] for x in st):.3f}, "
          f"max {max(x['max'] for x in st):.3f}, average {min(x['mean'] for x in st):.6f}-{max(x['mean'] for x in st):.6f}; "
          f"largest local branching rho(diag(max L) A) "
          f"{max(max(abs(np.linalg.eigvals(np.diag([x['max'] for x in v['level_stats']]) @ np.asarray(v['response_matrix'])))) for v in tr.values()):.3f}")
    print(f"{label} truth: rho " + str([round(v["spectral_radius"], 3) for v in tr.values()]) +
          ", response fraction %.3f-%.3f" % (min(min(v["response_fraction"]) for v in tr.values()), max(max(v["response_fraction"]) for v in tr.values())))
print(f"calls: dev {min(ns['dev'])}-{max(ns['dev'])}, hidden {min(ns['hidden'])}-{max(ns['hidden'])}, "
      f"largest hidden / largest dev = {max(ns['hidden']) / max(ns['dev']):.4f}")
print("co-evoked delays: generator draws CM_MIN + (W - CM_MIN) * X with X in [0, 1): delays in [%.2f, %.2f] s" % (G.CM_MIN, G.W_CM))
print("co-evoked law per spec (one law per dataset for the count and the delays, used for every species of the exogenous")
print("call; species of the co-evoked calls drawn i.i.d. from row i of the mixing matrix, delays i.i.d., independent of species):")
for name, s in G.SPECS.items():
    cm = s["cm"]
    extra = {k: v for k, v in cm.items() if k not in ("p", "law", "delay", "mix")}
    print(f"  {name:17s} P(cluster) {cm['p']}, count {cm['law']}, delay {cm['delay']} {extra}, mix diagonal {cm['mix'][0][0]} "
          f"(row i has its largest entry at species i), level law {s['level']['form']} shared by the three species")
for kind, sub, pre in (("dev", "environment/data", ""), ("hidden", "tests/data", "hidden_")):
    d = ROOT / "tasks" / "task-404444" / sub
    recs = sorted({(p.read_text().split()[1]) for p in d.glob(f"*/{pre}record.csv")})
    print(f"{kind} record.csv start,end values: {recs}")
