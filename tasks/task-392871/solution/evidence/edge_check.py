"""Edge extension of identifiability.py Part 2: medians below 2 days (0.5-1.75 on a 0.25-day grid),
with all three disclosed restrictions. Writes logs/identifiability_edge.log."""
import numpy as np
import identifiability as I

w, gmat, D = I._matrices()
I.D2 = I._curvature_rows()
gap, at = I.worst_gap(0.5, I.K, True, w, gmat, D, np.arange(0.5, 1.751, 0.25), I.C)
line = (f"all three restrictions, median located in [0.5, 1.75]: worst gap {gap:.3f} d at {at} "
        f"(tolerance 0.35) {'within' if gap < 0.35 else 'EXCEEDS'}; solver unknowns {len(I.UNKNOWN)}")
print(line)
(I.HERE / "logs" / "identifiability_edge.log").write_text(line + "\n", encoding="utf-8")
