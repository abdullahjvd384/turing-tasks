"""Calibration chains of the reference inside the agent image (Linux numerics): solution/estimate.py, unchanged, run
with seeds other than its fixed seed 0 on the six hidden files (never the graded oracle run).

usage (inside lpd-env:local, /work holding estimate.py, this file and hidden/hidden_k/{calls,record,census}.csv):
  python3 image_seeds.py SEED [SEED ...]   -> /work/out/ref_seed<SEED>__hidden_<k>.json
"""
import json
import os
import sys

sys.path.insert(0, "/work")
import estimate as R  # noqa: E402

os.makedirs("/work/out", exist_ok=True)
for seed in (int(s) for s in sys.argv[1:]):
    for k in range(1, 7):
        est = R.fit(f"/work/hidden/hidden_{k}", seed=seed)
        A = R.np.where(est["A"] < 1e-4, 0.0, est["A"])
        out = {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
               "response_fraction": [float(x) for x in R.np.clip(est["f"], 0.0, 1.0).round(6)],
               "salience_variance": float(round(max(est["V"], 0.0), 6))}
        json.dump(out, open(f"/work/out/ref_seed{seed}__hidden_{k}.json", "w"))
        print(seed, k, round(est["seconds"]), "s", est["sweeps"], "sweeps", flush=True)
