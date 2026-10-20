"""Measured facts behind the instruction's quantitative statements (all 9 datasets)."""
import json, sys
import numpy as np
sys.path.insert(0, "tasks/task-393448/tests")
import generate_data as G
tau = np.linspace(0, G.SESSION, 28801)
worst = 0
for name, sp in G.SPECS.items():
    r = 0
    for i in range(3):
        s = G.shape(tau, sp["depth"][i], sp["skew"][i])
        assert s.min() > 0
        for a in range(0, 28800 - 3600 + 1, 60):
            w = s[a:a + 3601]; r = max(r, w.max() / w.min())
    worst = max(worst, r)
    print(f"{name:18s} hour-ratio {r:.3f} lev_sd_ratio {np.sqrt(np.exp(sp['lev_sd']**2)-1):.3f} corr1min {np.exp(-60/sp['dwell']):.3f} c={sp['c']} g={sp['g']} lock={sp['lock']}")
print("worst hour ratio", round(worst, 3))
