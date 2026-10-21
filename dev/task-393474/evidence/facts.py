"""Measured facts behind the instruction's quantitative statements (all 9 datasets).

usage (repo root): python dev/task-393474/evidence/facts.py > dev/task-393474/evidence/logs/facts.txt
"""
import json
import sys

import numpy as np

sys.path.insert(0, "tasks/task-393474/tests")
import generate_data as G  # noqa: E402

tau = np.linspace(0, G.SESSION, 28801)
worst = 0
lf = {}
for name, sp in G.SPECS.items():
    r = 0
    for i in range(3):
        s = G.shape(tau, sp["depth"][i], sp["skew"][i])
        assert s.min() > 0
        for a in range(0, 28800 - 3600 + 1, 60):
            w = s[a:a + 3601]; r = max(r, w.max() / w.min())
    worst = max(worst, r)
    sd_ratio, corr = G.level_facts(sp)
    lf[name] = (sd_ratio, corr)
    print(f"{name:18s} hour-ratio {r:.3f} level {sp['lev_form']:4s} sd/mean {sd_ratio:.3f} "
          f"corr1min {corr:.3f} c={sp['c']} g={sp['g']} W={sp['W']} K={sp['K']} "
          f"rho={np.max(np.abs(np.linalg.eigvals(np.asarray(sp['A'])))):.3f}")
print("worst hour ratio", round(worst, 3))
print("level sd/mean range %.3f-%.3f (bound 1.6), one-minute corr range %.3f-%.3f (bound 0.8)" % (
    min(v[0] for v in lf.values()), max(v[0] for v in lf.values()),
    min(v[1] for v in lf.values()), max(v[1] for v in lf.values())))
for form in ("jump", "ou", "semi"):
    print(f"  {form}: " + ", ".join(k for k, sp in G.SPECS.items() if sp["lev_form"] == form))
hid = json.load(open("tasks/task-393474/tests/data/ground_truth.json"))
dev = json.load(open("dev/task-393474/provenance/dev_truth.json"))
print("hidden logged:", {k: v["n_logged"] for k, v in hid.items()})
print("dev logged:", {k: v["n_logged"] for k, v in dev.items()})
print("hidden suppressed share of occurred:", {k: round(v["n_suppressed"] / v["n_occurred"], 3) for k, v in hid.items()})
print("hidden unlogged (suppressed + outages) per logged:",
      {k: round((v["n_suppressed"] + v["n_in_outages"]) / v["n_logged"], 3) for k, v in hid.items()})
print("hidden share of logged with an unlogged parent:",
      {k: round(v["n_logged_with_unlogged_parent"] / v["n_logged"], 3) for k, v in hid.items()})
print("hidden suppressed intervals:", {k: v["n_suppressed_intervals"] for k, v in hid.items()})
print("hidden type mix suppressed minus logged:", {k: np.round(np.asarray(v["n_suppressed_by_type"]) / v["n_suppressed"]
      - np.asarray(v["n_logged_by_type"]) / v["n_logged"], 3).tolist() for k, v in hid.items()})
print("hidden rate limiter (interval, burst):", {k: (v["ratelimit_interval_s"], v["ratelimit_burst"]) for k, v in hid.items()})
print("dev rate limiter (interval, burst):", {k: (v["ratelimit_interval_s"], v["ratelimit_burst"]) for k, v in dev.items()})
print("max hidden / max dev: %.3f" % (max(v["n_logged"] for v in hid.values()) / max(v["n_logged"] for v in dev.values())))
