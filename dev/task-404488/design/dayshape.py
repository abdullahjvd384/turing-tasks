"""Checks of the shipped daily shapes: wrapped, inclusive 15-minute max/min on a 1-s grid, night share, mean."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402
from numpy.lib.stride_tricks import sliding_window_view as swv
h = G._HGRID
R, N, Q, M, J = [], [], [], [], []
for name, s in G.SPECS.items():
    for sh in s["shape"]:
        v = G.day_shape(h, sh); lv = np.log(v)
        ext = np.r_[lv, lv[:901]]                     # wrap: windows of 901 one-second samples (15 min inclusive)
        w = swv(ext, 901)[:86400]
        R.append(float(np.exp(w.max(1) - w.min(1)).max()))
        N.append(float(v[(h >= 23) | (h < 3)].mean())); Q.append(float(v[(h >= 4) & (h < 21)].sum() / v.sum()))
        M.append(float(v.mean())); J.append(float(v[0] / v[-1]))
print(f"15-min max/min (wrapped) <= {max(R):.4f}; night (23-03) / mean {min(N):.3f}-{max(N):.3f}; "
      f"share 04-21 {min(Q):.3f}-{max(Q):.3f}; mean {min(M):.6f}-{max(M):.6f}; midnight step {min(J):.6f}-{max(J):.6f}")
