"""Independent check of the exact truth and of the entry law: (a) Monte Carlo of the incident progression time
(200,000 simulated individuals started from the onset law, exact Gillespie paths, no dropout) against the quantiles in
tests/data/ground_truth.json; (b) the state law at enrolment obtained by simulating a stationary onset stream over a
long calendar window and keeping the progression-free individuals at the screening date, against the closed-form
entry law alpha (Lambda - Q)^{-1} used by the generator. Writes solution/evidence/truth_mc_check.txt."""
import json
import os
import sys
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.abspath(os.path.join(HERE, "..", "..", "..", "tasks", "task-392739"))
sys.path.insert(0, os.path.join(TASK, "tests"))
import generate_data as G  # noqa: E402

truth = json.load(open(os.path.join(TASK, "tests", "data", "ground_truth.json")))
names = sys.argv[1:] or ["hidden_2", "hidden_5"]
NMC = 200_000
lines = [f"Monte Carlo check of the exact incident quantiles ({NMC:,} simulated individuals per dataset, exact paths; the",
         "sampling error of a quantile at this size is 0.5 to 1.5 % relative (largest for the 0.9 quantile, where the density is smallest)) against ground_truth.json (matrix exponential),",
         "and of the closed-form entry law against a simulated stationary onset stream (20,000 enrolled).",
         "dataset  level   truth      MC        MC/truth-1"]
for name in names:
    spec = next(s for s in G.SPECS if s[0] == name)
    _, seed, alpha, Q, h, d, mu, sigma, W, delta, n = spec
    alpha = np.array(alpha); Q = np.array(Q); h = np.array(h)
    rng = np.random.default_rng(seed + 1000)
    t0 = time.time()
    K = len(h)
    s0 = rng.choice(K, size=NMC, p=alpha)
    T = np.empty(NMC)
    for i in range(NMC):
        segs, te, m = G.sim_path(rng, s0[i], Q, h[:, None], 1e12)
        T[i] = te
    for p, key in zip(G.LEVELS, ("t10", "t50", "t90")):
        q = float(np.quantile(T, p))
        lines.append(f"{name}  {p:.1f}   {truth[name][key]:9.4f}  {q:9.4f}   {q / truth[name][key] - 1:+.4f}")
    # entry law by stream simulation: onsets uniform over a long window before the screening date
    horizon = 40.0 / min(h)            # long enough for the stream to be stationary at the screening date
    kept = []
    while len(kept) < 20000:
        a = rng.uniform(0.0, horizon)
        segs, te, m = G.sim_path(rng, rng.choice(K, p=alpha), Q, h[:, None], a)
        if te is None:
            kept.append(G.state_at(segs, np.array([a]))[0])
    emp = np.bincount(np.array(kept), minlength=K) / len(kept)
    lines.append(f"  entry law: closed form {np.round(G.entry_law(alpha, Q, h), 4).tolist()}, stream simulation "
                 f"{np.round(emp, 4).tolist()} (binomial sd about {np.sqrt(0.25 / 20000):.4f}); {time.time() - t0:.0f} s")
    print("\n".join(lines[-4:]), flush=True)
out = os.path.join(TASK, "solution", "evidence", "truth_mc_check.txt")
with open(out, "w", newline="\n") as fh:
    fh.write("\n".join(lines) + "\n")
print("written", out)
