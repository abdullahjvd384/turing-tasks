"""Probe: worst 95th-percentile gap near the previous worst location for tighter curvature bounds
(identifiability.py machinery). Writes logs/curv_probe.log."""
import numpy as np
import identifiability as I

w, gmat, D = I._matrices()
I.D2 = I._curvature_rows()
lines = []
for C in (0.3, 0.25):
    for gap in (0.33, 0.30):
        res = [m for m in np.arange(4.5, 7.01, 0.5) if I.feasible(m, gap, 0.95, w, gmat, D, I.K, True, C)]
        lines.append(f"curvature {C}: q95 gap {gap} feasible at lower-quantile positions {res if res else 'none'}")
        print(lines[-1], flush=True)
(I.HERE / "logs" / "curv_probe.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
