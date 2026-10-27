"""Independent check of the exact (Laplace-domain) truth: Monte Carlo of the generating model at the query distance
(20,000 particles, Euler-Maruyama dt = 2e-3 with exact dwell times and Brownian-bridge crossing correction), compared
with the quantiles in tests/data/ground_truth.json. Writes solution/evidence/truth_mc_check.txt."""
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-394683"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import generate_data as G  # noqa: E402

truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
names = sys.argv[1:] or ["hidden_1", "hidden_4"]
lines = ["Monte Carlo check of the exact quantiles (20,000 particles, dt = 2e-3; sampling error of a quantile at this",
         "size is about 1% relative, the discretisation error about 0.1%); truth from ground_truth.json (Laplace domain).",
         "dataset  level   truth      MC        MC/truth-1"]
for name in names:
    spec = next(s for s in G.SPECS if s[0] == name)
    _, seed, v, Q, D, dets, Lq, n = spec
    v = np.array(v); Q = np.array(Q)
    rng = np.random.default_rng(seed + 1000)
    t0 = time.time()
    sim = G.simulate(20000, [Lq], v, Q, D, rng, dt=2e-3)[:, 0]
    for p, key in zip(G.LEVELS, ("t10", "t50", "t90")):
        q = float(np.quantile(sim, p))
        lines.append(f"{name}  {p:.1f}   {truth[name][key]:9.4f}  {q:9.4f}   {q / truth[name][key] - 1:+.4f}")
    lines.append(f"  ({time.time() - t0:.0f} s)")
    print("\n".join(lines[-4:]), flush=True)
out = os.path.join(TASK, "solution", "evidence", "truth_mc_check.txt")
with open(out, "w", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("written", out)
