"""Design checks of the SPECS in tasks/task-392708/tests/generate_data.py (before any data are generated):
next-generation matrix over decisions by primary instrument (Monte Carlo of the decision law), its spectral radius,
expected trades per instrument over 30 days, the largest within-hour max/min ratio of every daily shape, and the
level correlation bound of the logou forms. usage: python dev/task-392708/design.py"""
import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("gen", ROOT / "tasks/task-392708/tests/generate_data.py")
G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
D = 3


def decision_moments(sp, n=20000, seed=0):
    """E[impact weight on instrument k] and E[# trades on k] for a decision with primary instrument j."""
    rng = np.random.default_rng(seed)
    bl = sp["burst"]; mix = np.asarray(bl["mix"]); al = sp["alpha"]
    Wm = np.zeros((D, D)); Nm = np.zeros((D, D))
    for j in range(D):
        for _ in range(n):
            nl = G.later_count(rng, bl)
            ii = np.r_[j, rng.choice(D, nl, p=mix[j])] if nl else np.array([j])
            vv = G.draw_values(rng, sp["value"], ii)
            w = np.empty(len(vv)); run = np.zeros(D)
            for k in range(len(vv)):
                w[k] = (run[ii[k]] + vv[k]) ** al - run[ii[k]] ** al; run[ii[k]] += vv[k]
            np.add.at(Wm[:, j], ii, w); np.add.at(Nm[:, j], ii, 1.0)
    return Wm / n, Nm / n


def main(names):
    for name, sp in G.SPECS.items():
        if names and name not in names:
            continue
        Wm, Nm = decision_moments(sp)
        B = np.asarray(sp["B"], float)
        K = B @ Wm                                   # decisions on i per decision on j
        rho = max(abs(np.linalg.eigvals(K)))
        lam = np.linalg.solve(np.eye(D) - K, np.asarray(sp["m"]))     # decision rates
        trades = (Nm @ lam) * G.T_END
        hours = np.linspace(0, 24, 24 * 120 + 1)
        ratio = 0.0
        for i in range(D):
            s = G.daily_shape(hours, sp["shape"][i])
            if s.min() <= 0:
                ratio = np.inf
            for a in range(0, 24 * 120, 10):
                seg = s[a:a + 121]
                ratio = max(ratio, seg.max() / seg.min())
        form, sd, tau = sp["level"]
        cv = np.sqrt(np.exp(sd * sd) - 1.0)
        extra = ""
        if form == "logou":
            kap = sd * sd * np.exp(sd * sd) / (np.exp(sd * sd) - 1.0)
            s1 = 1200 * kap / tau
            extra = f" logou slope*1200={s1:.3f} (u from {10 * s1 / (1 - s1):.1f} s)"
        print(f"{name:17s} rho(K)={rho:.3f} trades={trades.round(0).tolist()} total={trades.sum():.0f} "
              f"shape_ratio={ratio:.3f} level_cv={cv:.3f}{extra} trades/dec={Nm.sum(0).round(2).tolist()}")


if __name__ == "__main__":
    main(sys.argv[1:])
