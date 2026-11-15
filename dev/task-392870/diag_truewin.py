"""Diagnostic: the v2 reference with the boost flags taken from the TRUE news times (labels.npz) instead of the
sampled events. usage: python diag_truewin.py DATA_DIR"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tasks" / "task-392870" / "solution"))
import estimate as R  # noqa: E402

d = sys.argv[1]
z = np.load(Path(d) / "labels.npz")
tau = np.sort(z["tau"])
orig = R.coverage


def true_cov(t, st, nal, cov):
    p = np.searchsorted(tau, t, side="right") - 1
    cov[:] = ((p >= 0) & (t - tau[np.maximum(p, 0)] <= 600.0)).astype(np.int64)


R.coverage = true_cov
est, dg = R.fit(d)
tr = json.loads((Path(d) / "truth.json").read_text())
A = np.asarray(R.answer(est)["branching_matrix"])
rho = float(np.max(np.abs(np.linalg.eigvals(A))))
print(json.dumps(dict(data=d, kappa=dg["kappa"], kappa_true=tr["news_boost"], dA=float(np.abs(A - np.asarray(tr["branching_matrix"])).max()),
                      drho=rho - tr["spectral_radius"])))
