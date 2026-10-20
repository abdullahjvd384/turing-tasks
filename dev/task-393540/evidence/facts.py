"""Measured facts behind the instruction's quantitative statements (all 9 datasets).

usage (repo root): python dev/task-393540/evidence/facts.py > dev/task-393540/evidence/logs/facts.txt
"""
import json
import sys

import numpy as np

sys.path.insert(0, "tasks/task-393540/tests")
import generate_data as G  # noqa: E402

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
    print(f"{name:18s} hour-ratio {r:.3f} lev_sd_ratio {np.sqrt(np.exp(sp['lev_sd']**2)-1):.3f} "
          f"corr1min {np.exp(-60/sp['dwell']):.3f} c={sp['c']} g={sp['g']} p={sp['p']} "
          f"rho={np.max(np.abs(np.linalg.eigvals(np.asarray(sp['A'])))):.3f}")
print("worst hour ratio", round(worst, 3))
hid = json.load(open("tasks/task-393540/tests/data/ground_truth.json"))
dev = json.load(open("dev/task-393540/provenance/dev_truth.json"))
print("hidden logged:", {k: v["n_logged"] for k, v in hid.items()})
print("dev logged:", {k: v["n_logged"] for k, v in dev.items()})
print("hidden unlogged (sampled out + outages) per logged:",
      {k: round((v["n_sampled_out"] + v["n_in_outages"]) / v["n_logged"], 3) for k, v in hid.items()})
print("hidden share of logged with an unlogged parent:",
      {k: round(v["n_logged_with_unlogged_parent"] / v["n_logged"], 3) for k, v in hid.items()})
print("hidden logging probabilities:", {k: v["logging_probability"] for k, v in hid.items()})
print("max hidden / max dev: %.3f" % (max(v["n_logged"] for v in hid.values()) / max(v["n_logged"] for v in dev.values())))
