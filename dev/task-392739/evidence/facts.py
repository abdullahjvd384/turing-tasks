"""Facts of every shipped dataset (task 392739) behind the instruction's stated ranges: level moments (exact, from the
generator's law), parameters, counts, and the largest additional-to-development size ratio. Writes facts.txt."""
import json
import sys
from pathlib import Path

import numpy as np

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392739"
sys.path.insert(0, str(TASK / "tests"))
import generate_data as G  # noqa: E402


def level_moments(level):
    """Exact SD/mean and lag-7-day correlation of the stationary level law."""
    kind, tau, s = level
    cv = np.sqrt(np.exp(s ** 2) - 1)
    if kind == "switch":               # value unchanged with probability exp(-7/tau), else a fresh independent draw
        corr = np.exp(-7 / tau)
    else:                              # log-Gaussian AR(1) with lag-7 log-correlation exp(-7/tau)
        corr = (np.exp(s ** 2 * np.exp(-7 / tau)) - 1) / (np.exp(s ** 2) - 1)
    return cv, corr


lines = ["dataset   R      pi_symptom pi_trace level            SD/mean lag7corr detected imported"]
sizes = {}
for name in G.DEV + G.HIDDEN:
    sp = G.SPECS[name]
    d = TASK / ("environment/data" if name in G.DEV else "tests/data") / name
    csv = d / ("cases.csv" if name in G.DEV else "hidden_cases.csv")
    rows = csv.read_text().splitlines()[1:]
    n, m = len(rows), sum(r.endswith(",1") for r in rows)
    sizes[name] = n
    cv, corr = level_moments(sp["level"])
    R = float(max(abs(np.linalg.eigvals(G.matrix(sp)))))
    lines.append(f"{name:9s} {R:.4f} {sp['pi_symptom']:<10} {sp['pi_trace']:<8} {str(sp['level']):16s} "
                 f"{cv:.3f}   {corr:.3f}    {n:<8d} {m}")
ratio = max(sizes[h] for h in G.HIDDEN) / max(sizes[d] for d in G.DEV)
lines.append(f"largest additional / largest development dataset (detected cases): {ratio:.3f}")
lines.append("stated bounds: R in [0.4, 0.85]; pi_symptom in [0.2, 0.35]; pi_trace in [0.6, 0.85]; SD/mean <= 0.8; "
             "lag-7 correlation >= 0.75; 7,500-15,000 detected, 1,600-4,800 imported; ratio <= 1.25")
out = TASK / "solution" / "evidence" / "facts.txt"
out.write_text("\n".join(lines) + "\n", newline="\n")
print("\n".join(lines))
