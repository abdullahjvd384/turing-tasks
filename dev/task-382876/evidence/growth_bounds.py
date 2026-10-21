"""Check the stated force-of-infection restrictions on every generated line list: log-growth rate in
[-0.1, +0.3] per day on [0, T_B + 1], and any two growth-rate values at most seven days apart differ by at
most 0.15 per day. usage: python growth_bounds.py"""
import sys
from pathlib import Path
import numpy as np
# the seeded generator: ../provenance in the author's repository, tests/ in the uploaded task
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "provenance"), str(Path(__file__).resolve().parents[2] / "tests")]
import generate_data as G

LO, HI, JUMP, LAG = -0.1, 0.3, 0.15, 7.0
ok, lo_all, hi_all, jump_all = True, np.inf, -np.inf, 0.0
for name, spec in G.SPECS.items():
    t = np.linspace(0.0, spec["TB"] + 1.0, 4001)
    r = G.growth_rate(t, spec["force"])
    k = int(round(LAG / (t[1] - t[0])))
    jump = max(np.abs(r[i + 1:i + k + 1] - r[i]).max() for i in range(len(t) - 1))
    good = r.min() >= LO and r.max() <= HI and jump <= JUMP
    ok &= good
    lo_all, hi_all, jump_all = min(lo_all, r.min()), max(hi_all, r.max()), max(jump_all, jump)
    print(f"{name:10s} growth rate {r.min():+.3f} .. {r.max():+.3f} per day   largest change within 7 days {jump:.3f}"
          f"   {'ok' if good else 'VIOLATED'}")
print(f"all files: {lo_all:+.3f} .. {hi_all:+.3f} (bounds {LO:+} .. {HI:+}); largest 7-day change {jump_all:.3f} (<= {JUMP})"
      f"   {'ALL OK' if ok else 'VIOLATED'}")
