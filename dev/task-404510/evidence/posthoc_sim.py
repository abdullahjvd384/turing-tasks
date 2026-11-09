"""Best case of the shortcut 'thinned fit + simulation-calibrated hidden-parent share' (#404510 review, 2026-11-09).

The thinned control gets alpha, b, the triggered fraction and the missed count right but reports a hidden-parent
share of 0. Its strongest cheap repair: forward-simulate the fully stated model at the fitted parameters, read off the
ratio r = h / (missed / N_catalog), and report h = r * missed_hat / N_catalog. Best case here: the simulations use the
TRUE specification of each hidden file (true parameters and true level law), 40 fresh realisations each (seed offsets
1..40, never the shipped seed), and missed_hat is either the truth or the thinned control's own estimate.
Also the unconditional version: h = mean simulated share. usage: python posthoc_sim.py <fits dir with thinned_hidden_k.json>
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404510" / "tests"))
import generate_data as g  # noqa: E402

GT = json.load(open(Path(g.__file__).parent / "data" / "ground_truth.json"))
fits = Path(sys.argv[1])
R = 40
rows = []
for name in sorted(GT):
    spec = g.SPECS["hidden/" + name]
    rs, hs = [], []
    for k in range(1, R + 1):
        t, m, par, rec = g.simulate(spec, spec["seed"] + 1000 * k)
        tr = g.truth_of(spec, t, m, par, rec)
        n_cat = int(rec.sum())
        hs.append(tr["hidden_parent_fraction"])
        rs.append(tr["hidden_parent_fraction"] / (tr["missed_events"] / n_cat) if tr["missed_events"] else np.nan)
    rs, hs = np.array(rs), np.array(hs)
    t0 = GT[name]
    n_ship = sum(1 for _ in open(Path(g.__file__).parent / "data" / name / "hidden_catalog.csv")) - 1
    m_thin = json.load(open(fits / f"thinned_{name}.json"))["missed_events"]
    r_bar = float(np.nanmean(rs))
    h_true_m = r_bar * t0["missed_events"] / n_ship
    h_thin_m = r_bar * m_thin / n_ship
    h_unc = float(hs.mean())
    rows.append((name, t0["hidden_parent_fraction"], r_bar, float(np.nanstd(rs)), h_true_m, h_thin_m, h_unc, float(hs.std())))
print(__doc__.strip().splitlines()[0])
print("%-9s %8s | %6s %6s | %8s %8s %8s %8s | errors (true-M / thinned-M / unconditional)" % (
    "set", "h true", "r mean", "r sd", "h(trueM)", "h(thinM)", "h uncond", "h sd"))
worst = [0, 0, 0]
for name, h, rb, rsd, a, b, c, csd in rows:
    e = (abs(a - h), abs(b - h), abs(c - h))
    worst = [max(w, x) for w, x in zip(worst, e)]
    print("%-9s %8.5f | %6.3f %6.3f | %8.5f %8.5f %8.5f %8.5f | %.5f %.5f %.5f" % (name, h, rb, rsd, a, b, c, csd, *e))
print("worst error: true-M %.5f, thinned-M %.5f, unconditional %.5f" % tuple(worst))
for tol in (0.005, 0.003, 0.002):
    print("TOL_H %.3f: files passed (true-M / thinned-M / unconditional): %d / %d / %d of 6" % (
        tol, *[sum(abs(r[4 + j] - r[1]) <= tol for r in rows) for j in range(3)]))
