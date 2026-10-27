"""Facts of the generated datasets against the ranges stated in instruction.md (solution/evidence/facts.txt)."""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-392739"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import generate_data as G  # noqa: E402

rows = ["Generated datasets against the stated class (instruction.md). K = number of disease states.",
        "name       K  onset law alpha      entry law beta (length-biased)  stationary pi        h (progression)       d (dropout)           mu                 sigma  W   delta  n"]
agg = {"alpha": [], "rate": [], "dwell": [], "h": [], "d": [], "sep": [], "sigma": [], "W": [], "delta": [], "n": [], "K": [],
       "beta_pi_gap": [], "alpha_pi_gap": []}
for name, seed, alpha, Q, h, d, mu, sigma, W, delta, n in G.SPECS:
    alpha = np.array(alpha); Q = np.array(Q); h = np.array(h); d = np.array(d); mu = np.array(mu)
    beta = G.entry_law(alpha, Q, h)
    pi = G.stationary(Q)
    K = len(h)
    m = G.mean_inc(alpha, Q, h)
    agg.setdefault("mean", []).append(m)
    rows.append(f"{name:9s}  {K}  {str(np.round(alpha, 2)):20s} {str(np.round(beta, 3)):31s} {str(np.round(pi, 3)):20s} "
                f"{str(np.round(h, 3)):21s} {str(np.round(d, 3)):21s} {str(np.round(mu, 2)):18s} {sigma:<6g} {W:<3g} {delta:<6g} {n}")
    agg["alpha"] += list(alpha); agg["h"] += list(h); agg["d"] += list(d); agg["sigma"].append(sigma)
    agg["W"].append(W); agg["delta"].append(delta); agg["n"].append(n); agg["K"].append(K)
    agg["rate"] += [Q[i, j] for i in range(K) for j in range(K) if i != j]
    agg["dwell"] += list(1.0 / (-np.diag(Q)))
    agg["sep"] += [abs(mu[i] - mu[j]) / sigma for i in range(K) for j in range(i + 1, K)]
    agg["beta_pi_gap"].append(float(np.abs(beta - pi).max()))
    agg["alpha_pi_gap"].append(float(np.abs(alpha - pi).max()))
rows += ["",
         "Stated range                                                 generated range",
         f"at most three states                                         K in {sorted(set(agg['K']))}",
         f"onset-law component >= 0.02 (every state)                    [{min(agg['alpha']):.2f}, {max(agg['alpha']):.2f}]",
         f"direct transition rate in [0.004, 0.2] per month (every pair) [{min(agg['rate']):.3f}, {max(agg['rate']):.3f}]",
         f"mean sojourn per state (1/|Q_kk|)                            [{min(agg['dwell']):.1f}, {max(agg['dwell']):.1f}] months",
         f"progression hazard in [0.002, 0.3] per month                 [{min(agg['h']):.3f}, {max(agg['h']):.3f}]",
         f"dropout hazard in [0.002, 0.1] per month                     [{min(agg['d']):.3f}, {max(agg['d']):.3f}]",
         f"marker means of two states differ by >= 1.5 sigma            min separation {min(agg['sep']):.2f} sigma",
         f"marker sd in [0.3, 1.5]                                      [{min(agg['sigma']):g}, {max(agg['sigma']):g}]",
         f"follow-up window in [12, 36] months                          [{min(agg['W']):g}, {max(agg['W']):g}]",
         f"visit interval in [1, 6] months, dividing the window         [{min(agg['delta']):g}, {max(agg['delta']):g}]",
         f"enrolled individuals between 3,000 and 10,000 (target means)  [{min(agg['n'])}, {max(agg['n'])}]",
         f"mean incident progression time (onset rate = target n / mean) [{min(agg['mean']):.1f}, {max(agg['mean']):.1f}] months",
         f"largest |beta - pi| component per dataset (entry vs stationary law): {np.round(agg['beta_pi_gap'], 3).tolist()}",
         f"largest |alpha - pi| component per dataset (onset vs stationary law): {np.round(agg['alpha_pi_gap'], 3).tolist()}",
         ]
# file-level checks
bad = 0
for name, *_ in G.SPECS:
    hid = name.startswith("hidden")
    d = os.path.join(TASK, "tests" if hid else "environment", "data", name)
    pre = "hidden_" if hid else ""
    fu = np.genfromtxt(os.path.join(d, pre + "followup.csv"), delimiter=",", skip_header=1, dtype=None, encoding="utf-8",
                       names=("patient", "exit_time", "exit_type"))
    design = json.load(open(os.path.join(d, pre + "design.json")))
    bad += int(np.sum(fu["exit_time"] <= 0)) + int(np.sum(fu["exit_time"] > design["follow_up_window"] + 1e-9))
    bad += int(np.sum((fu["exit_type"] == "censored") != (np.abs(fu["exit_time"] - design["follow_up_window"]) < 1e-9)))
    rows.append(f"  {name}: enrolled {len(fu)} (onset rate {design['onset_rate']} x mean {G.mean_inc(*[np.array(x) for x in (dict(zip([s[0] for s in G.SPECS], G.SPECS))[name][2:5])]):.2f} = {design['onset_rate'] * G.mean_inc(*[np.array(x) for x in (dict(zip([s[0] for s in G.SPECS], G.SPECS))[name][2:5])]):.0f})")
rows.append(f"Files checked: {bad} record(s) violate 0 < exit_time <= W or (censored <=> exit_time = W).")
out = os.path.join(TASK, "solution", "evidence", "facts.txt")
open(out, "w", newline="\n").write("\n".join(rows) + "\n")
print("\n".join(rows))
