"""Facts of the generated files against the instruction's stated ranges (writes solution/evidence/facts.txt)."""
import os, sys
TASK = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "tasks", "task-393492"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import numpy as np, generate_data as G
lines = ["dataset    n     alpha  b     c       p     Mr    recorded  all     unrecorded_share  max_m  background_share"]
rec = {}
for name in G.DEV + G.HIDDEN:
    s = G.SPECS[name]
    t, m, bg = G.simulate(s)
    r = m >= s["mr"]
    rec[name] = int(r.sum())
    lines.append(f"{name:10s} {s['n']:.2f}  {s['alpha']:.2f}   {s['b']:.2f}  {s['c']:.3f}   {s['p']:.2f}  {s['mr']:.2f}  {r.sum():8d}  {t.size:6d}  {1 - r.mean():.3f}             {m.max():.2f}   {bg[r].mean():.4f}")
dmax = max(rec[k] for k in G.DEV)
hmin, hmax = min(rec[k] for k in G.HIDDEN), max(rec[k] for k in G.HIDDEN)
lines.append(f"hidden recorded {hmin}-{hmax}; largest development {dmax}; ratio {hmax / dmax:.3f}")
lines.append("stated: n 0.45-0.75, alpha 0.3-0.55, b 0.9-1.1, c 0.002-0.01 d, p 1.1-1.25, Mr 2.3-2.6, recorded 6,400-8,500, at most 1.15 x the largest development dataset")
out = "\n".join(lines) + "\n"
open(os.path.join(TASK, "solution", "evidence", "facts.txt"), "w", newline="\n").write(out)
print(out)
