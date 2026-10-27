"""Facts of the generated datasets against the ranges stated in instruction.md (solution/evidence/facts.txt)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-394683"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import generate_data as G  # noqa: E402

rows = ["Generated datasets against the stated class (instruction.md). K = number of internal states.",
        "name       K  velocities            mean dwell times        D      pi (stationary)         L1,L2,L3        Lq   Lq/L3  N      transit Lq/vbar  vbar"]
agg = {"v": [], "dwell": [], "D": [], "L3": [], "Lq": [], "ratio": [], "N": [], "K": [], "rate": []}
for name, seed, v, Q, D, dets, Lq, n in G.SPECS:
    v = np.array(v); Q = np.array(Q)
    pi = G.stationary(Q)
    dwell = 1.0 / (-np.diag(Q))
    vbar = float(pi @ v)
    rows.append(f"{name:9s}  {len(v)}  {str(np.round(v, 2)):21s} {str(np.round(dwell, 2)):23s} {D:<6g} {str(np.round(pi, 3)):23s} "
                f"{str(dets):15s} {Lq:<5g} {Lq / dets[2]:5.1f}  {n:<6d} {Lq / vbar:7.1f}         {vbar:.3f}")
    agg["v"] += list(v); agg["dwell"] += list(dwell); agg["D"].append(D); agg["L3"].append(dets[2]); agg["Lq"].append(Lq)
    agg["ratio"].append(Lq / dets[2]); agg["N"].append(n); agg["K"].append(len(v))
    agg["rate"] += [Q[i][j] for i in range(len(v)) for j in range(len(v)) if i != j]
rows += ["",
         "Stated range                                  generated range",
         f"velocities in [0.1, 2.5]                      [{min(agg['v']):.2f}, {max(agg['v']):.2f}]",
         f"mean dwell time in [0.5, 25]                  [{min(agg['dwell']):.2f}, {max(agg['dwell']):.2f}]",
         f"direct transition rate >= 0.04 (every pair)   [{min(agg['rate']):.2f}, {max(agg['rate']):.2f}]",
         f"diffusivity in [0.002, 0.1]                   [{min(agg['D']):g}, {max(agg['D']):g}]",
         f"at most three states                          K in {sorted(set(agg['K']))}",
         f"L3 <= 10                                      [{min(agg['L3']):g}, {max(agg['L3']):g}]",
         f"5 L3 <= Lq <= 100                             Lq in [{min(agg['Lq']):g}, {max(agg['Lq']):g}], Lq/L3 in [{min(agg['ratio']):.1f}, {max(agg['ratio']):.1f}]",
         f"particles between 10,000 and 30,000           [{min(agg['N'])}, {max(agg['N'])}]",
         "Every particle reaches every detector (all velocities positive); t1 < t2 < t3 for every particle (continuous paths).",
         ]
# per-particle ordering check on the files
bad = 0
for name, *_ in G.SPECS:
    d = os.path.join(TASK, "tests" if name.startswith("hidden") else "environment", "data", name)
    f = os.path.join(d, ("hidden_" if name.startswith("hidden") else "") + "arrivals.csv")
    arr = np.loadtxt(f, delimiter=",", skiprows=1)
    bad += int(np.sum(~((arr[:, 1] < arr[:, 2]) & (arr[:, 2] < arr[:, 3]) & (arr[:, 1] > 0))))
rows.append(f"Files checked: {bad} particle(s) violate 0 < t1 < t2 < t3.")
out = os.path.join(TASK, "solution", "evidence", "facts.txt")
open(out, "w", newline="\n").write("\n".join(rows) + "\n")
print("\n".join(rows))
