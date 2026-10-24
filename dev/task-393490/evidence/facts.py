"""Facts about every generated dataset (task 393490, two-path version): the disclosed restrictions with their margins,
the convergence of the ground truth under grid refinement, the error of Bell extrapolation on the exact per-force
MFPTs, and the design of each dataset. Writes facts.txt."""
import math
import sys
from pathlib import Path

import numpy as np

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-393490"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402

x = np.linspace(-15, 45, 60001)
lines = ["Restrictions stated in the instruction and their values in every dataset",
         "(|G''| <= 8 /nm^2 on every segment; 1 <= D <= 30 nm^2/ms; |d ln D/dx| <= 0.5 /nm; U_f - min U_f >= 5 for x < -4 or",
         " x > 26 nm at every measured force and at f*; 0.3 <= sigma <= 2 nm; f* outside the measured range by at most 2 pN;",
         " a <= branch start, b >= branch end)", ""]
lines.append(f"{'dataset':10s} {'max|G2|':>7s} {'D min':>6s} {'D max':>6s} {'max|dlnD|':>9s} {'confine':>7s} {'sigma':>5s} "
             f"{'f* beyond':>9s} {'traj':>4s} {'total':>7s} {'truth h/2 rel.diff':>18s}")
for name, s in G.SPECS.items():
    G0, G1, G2, logD = G.model(name)
    g2 = max(np.abs(np.gradient(np.gradient(Gf(x), x), x)).max() for Gf in (G0, G1, G2))
    ld = logD(x); ld1 = np.gradient(ld, x)
    marg = min(min((Gf(x) - f * x / G.KT)[(x < -4) | (x > 26)].min() for Gf in (G0, G1, G2))
               - min((Gf(x) - f * x / G.KT).min() for Gf in (G0, G1, G2)) for f in s["forces"] + [s["target"]])
    beyond = min(abs(s["target"] - min(s["forces"])), abs(s["target"] - max(s["forces"])))
    t1 = G.mfpts(name, s["target"], h=0.025); t2 = G.mfpts(name, s["target"], h=G.H_TRUTH)
    rd = max(abs(a / b - 1) for a, b in zip(t1, t2))
    lines.append(f"{name:10s} {g2:7.2f} {math.exp(ld.min()):6.2f} {math.exp(ld.max()):6.2f} {np.abs(ld1).max():9.2f} "
                 f"{marg:7.1f} {s['sigma']:5.2f} {beyond:9.2f} {len(s['nobs']):4d} {sum(s['nobs']):7d} {rd:18.2e}")
lines += ["", "Bell's law fitted to the EXACT per-force MFPTs (no estimation noise), extrapolated to the target:"]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from naive_methods import bell_extrap_exact  # noqa: E402
for name, s in G.SPECS.items():
    T = np.array([G.mfpts(name, f, h=0.025) for f in s["forces"]])
    Tt = G.mfpts(name, s["target"], h=0.025)
    e = [math.log(bell_extrap_exact(s["forces"], T[:, j], s["target"]) / Tt[j]) for j in range(2)]
    lines.append(f"{name:10s} ln error tau_ab {e[0]:+.2f}  tau_ba {e[1]:+.2f}")
lines += ["", "Design (forces in pN, sampling intervals in ms, target force, a, b and branch interval in nm) and truth (ms)"]
for name, s in G.SPECS.items():
    t = G.truth(name)
    lines.append(f"{name:10s} forces {s['forces']} dt {sorted(set(s['dt']))} f*={s['target']} a={s['a']} b={s['b']} "
                 f"branch=({s['xl']}, {s['xr']}) tau_ab={t['tau_ab_ms']:.4g} tau_ba={t['tau_ba_ms']:.4g}")
(Path(__file__).resolve().parent / "facts.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
