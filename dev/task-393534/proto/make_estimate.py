src = open('dev/task-393534/proto/sem.py', encoding='utf-8').read()
head, rest = src.split('import json', 1)
doc = '''"""Reference estimator for grid-cascade-common-mode-propagation.

Model (the stated one, with the unstated parts made flexible):
  * propagation: every trip of region j causes Poisson(A[i, j]) trips of region i at delays from the
    stated truncated power law g_j (c_j in [2, 20] s, gamma_j in [0.4, 0.9], support [0, 600] s);
  * weather-driven trips: Cox process L_i(t) * phi_i(hour of day), phi a 24-bin daily profile, L_i a
    hidden level modelled as a Markov jump process on a 41-point log grid (keep with probability 1 - p
    per 60-s step, otherwise redraw from a log-normal prior; p and the log-sd are estimated);
  * common-mode trips: each weather-driven trip leads a cluster of n >= 0 followers at delays in
    (0, 2] s; the count law p_n (n = 0..10), the follower-region matrix q and the delay histogram h
    (8 bins) are unrestricted and estimated.

Fit: stochastic EM. The latent label of every trip (weather-driven leader, common-mode follower of an
earlier leader within 2 s, or propagated child of an earlier trip within 600 s) is updated by a Gibbs
sweep in time order. Adding a follower to a leader with n followers multiplies the likelihood by
(n + 1) p_{n+1} / p_n * q * h (Janossy densities of the cluster), a new leader by p_0. The level paths
are sampled by forward filtering / backward sampling from the weather-driven trips. Every sweep ends
with the M-step (A and the kernel parameters by the exact truncated likelihood with the end-of-record
censoring, p_n, q, h, the profile, the level parameters). Estimates are averaged over the second half
of the sweeps; the propagated fraction is the average label probability (Rao-Blackwellised).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
'''
rest = 'import json' + rest
rest = rest.replace('import os\nimport sys\nimport time\n\nos.environ.setdefault("OPENBLAS_NUM_THREADS", "1")\n', '')
old_load = '''    ev = pd.read_csv(f"{data_dir}/events.csv")
    t = ev["time"].to_numpy(float); c = ev["region"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t)
    T = np.ceil(t.max() / DAY) * DAY'''
assert old_load in rest
rest = rest.replace(old_load, '''    ev = pd.read_csv(f"{data_dir}/trips.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["region"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t)
    T = t1 - t0''')
for a, b in [('binidx = ((t % DAY) / 3600.0)', 'binidx = (((t + t0) % DAY) / 3600.0)'),
             ('sbin = (((np.arange(nsteps) + 0.5) * DT % DAY) / 3600.0)', 'sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0)')]:
    assert a in rest; rest = rest.replace(a, b)
main_old = rest[rest.index('if __name__ == "__main__":'):]
rest = rest.replace(main_old, '''def estimate(data_dir):
    est = fit(data_dir)
    A = np.where(np.asarray(est["A"]) < 1e-4, 0.0, np.asarray(est["A"]))
    f = np.clip(np.asarray(est["f"]), 0.0, 1.0)
    return {"propagation_matrix": [[float(x) for x in row] for row in A.round(6)],
            "propagated_fraction": [float(x) for x in f.round(6)]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
''')
open('tasks/task-393534/solution/estimate.py', 'w', encoding='utf-8', newline='\n').write(doc + rest)
