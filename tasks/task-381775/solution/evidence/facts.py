"""Check every stated fact of instruction.md against the generator specifications (tests/generate_data.py) and the
generated files. usage: python facts.py GENERATOR.py STAGE_DIR > facts.txt"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

spec_ = importlib.util.spec_from_file_location("gen", sys.argv[1])
gen = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(gen)
stage = Path(sys.argv[2])
rng = np.random.default_rng(0)

print("epochs:", [(round(a / 3600, 2), round((b - a) / 3600, 2)) for a, b in gen.epochs()][:3], "... (start h, length h)")
rows = []
for name, sp in gen.SPECS.items():
    # time-of-day shape: largest / smallest within any one-hour window
    h = np.linspace(0, 48, 48 * 600 + 1)
    s = gen.shape(h, sp["amp"][0], sp["peak"][0])
    ratio = max(gen.shape(h, a, pk)[np.newaxis].max() for a, pk in zip(sp["amp"], sp["peak"]))
    worst = 0.0
    for a, pk in zip(sp["amp"], sp["peak"]):
        s = gen.shape(h, a, pk)
        w = 600                                   # 1 h = 600 grid steps
        for k in range(0, len(s) - w, 10):
            seg = s[k:k + w + 1]
            worst = max(worst, seg.max() / seg.min())
    lev = sp["level"]
    sc, sdd = lev["common"]["sd"], lev["idio"]["sd"]
    cv = np.sqrt(np.exp(sc * sc + sdd * sdd) - 1.0)            # sd / mean of L_i = C D_i (independent log-normals)
    slope = 0.0
    for f in (lev["common"], lev["idio"]):
        if f["form"] == "logou":
            kappa = f["sd"] ** 2 * np.exp(f["sd"] ** 2) / (np.exp(f["sd"] ** 2) - 1.0)
            slope = max(slope, kappa / f["tau"])          # corr is convex in u, slope at 0
        else:
            slope = max(slope, 1.0 / f["tau"])            # corr = P(no switch in u) >= 1 - u / tau
    ch = sp["audit"]
    d0 = gen.draw_d0(rng, ch, 400000)
    A = np.asarray(sp["A"])
    rows.append(dict(name=name, shape_hour_ratio=round(worst, 3), level_cv=round(cv, 3),
                     corr_slope_x1200=round(slope * 1200, 3), p_d0_le2=round(float(np.mean(d0 <= 2.0)), 3),
                     d0_max=round(float(d0.max()), 1), c=sp["c"], gamma=sp["g"],
                     rho=round(float(max(abs(np.linalg.eigvals(A)))), 3)))
for r in rows:
    print(json.dumps(r))
print("stated: shape ratio <= 1.8; sd of L_i <= 0.9 mean; corr of every factor >= 1 - u/1200 (largest slope x 1200 <= 1); P(D <= 2) >= 0.25;"
      " D <= 300; 1 <= c <= 10; 0.4 <= gamma <= 0.9")
ok = all(r["shape_hour_ratio"] <= 1.8 and r["level_cv"] <= 0.9 and r["corr_slope_x1200"] <= 1.0 and
         r["p_d0_le2"] >= 0.25 and r["d0_max"] <= 300 and all(1 <= c <= 10 for c in r["c"]) and
         all(0.4 <= g <= 0.9 for g in r["gamma"]) for r in rows)
print("all stated restrictions hold:", ok)
counts = {}
for f in sorted(stage.glob("environment/data/dataset_*/events.csv")) + sorted(stage.glob("tests/data/hidden_*/hidden_events.csv")):
    n = sum(1 for _ in open(f)) - 1
    counts[f.parent.name] = n
print("events per dataset:", counts)
dev = [v for k, v in counts.items() if k.startswith("dataset")]; hid = [v for k, v in counts.items() if k.startswith("hidden")]
print("hidden range %d-%d, largest dev %d, ratio %.3f" % (min(hid), max(hid), max(dev), max(hid) / max(dev)))
