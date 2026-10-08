"""Independent numerical checks of the reference likelihood (solution/estimate.py).

1. longitudinal(): closed-form log p(y_i) against scipy's multivariate normal density.
2. _cumhaz_int(): Gauss-Legendre after s = t x^(2/k) against adaptive scipy quad, k in {0.8, 1.0, 1.6}.
3. Full per-patient log-likelihood (adaptive GH numerator / prior-GH entry denominator) against a
   brute-force dense grid over the random effects (no adaptivity, 300 x 300 points) with an
   independent 64-point hazard rule.

usage: python check_reference.py <repo_root>
"""
import sys
from pathlib import Path

import numpy as np
from scipy.integrate import quad
from scipy.special import roots_legendre
from scipy.stats import multivariate_normal

ROOT = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(ROOT / "tasks" / "task-381775" / "solution"))
import estimate as E  # noqa: E402

data_dir = ROOT / "tasks" / "task-381775" / "environment" / "data" / "cohort_1"
import pandas as pd  # noqa: E402
data = E.load(data_dir)
pat = pd.read_csv(data_dir / "patients.csv").sort_values("id").reset_index(drop=True)
mea = pd.read_csv(data_dir / "measurements.csv")
th = np.array([2.1, 0.28, -0.45, np.log(0.9), np.log(0.45), 0.25, np.log(1.15), np.log(0.012), np.log(1.25), 0.25, 0.85])
b0, b1, b2, D, L, s, lam, k, gam, alpha = E.unpack(th)

# 1 -------------------------------------------------------------------------------------------
logp, m0, m1, c0, c1, c2 = E.longitudinal(D, s, b0, b1, b2, data)
worst = 0.0
for idx in range(0, len(pat), 97):
    pid = pat["id"][idx]
    mm = mea[mea["id"] == pid]
    t = mm["time"].to_numpy()
    X = np.column_stack([np.ones_like(t), t])
    mean = b0 + b2 * pat["treatment"][idx] + b1 * t
    V = X @ D @ X.T + s * s * np.eye(len(t))
    ref = multivariate_normal(mean, V).logpdf(mm["value"].to_numpy())
    worst = max(worst, abs(ref - logp[idx]))
print(f"[1] longitudinal log p(y_i): max |closed form - scipy| = {worst:.2e} over {len(range(0, len(pat), 97))} patients")

# 2 -------------------------------------------------------------------------------------------
glx, glw = roots_legendre(E.GL_N)
glx, glw = 0.5 * (glx + 1.0), 0.5 * glw
worst = 0.0
for kk in (0.8, 1.0, 1.6):
    for t in (0.3, 3.0, 9.0):
        for beta in (-1.5, 0.0, 0.4, 1.5):
            approx = E._cumhaz_int(t, beta, kk, glx ** (2.0 / kk), 2.0 * glx * glw)
            exact = quad(lambda x: kk * x ** (kk - 1) * np.exp(beta * x), 0, t, limit=400)[0]
            worst = max(worst, abs(approx / exact - 1))
print(f"[2] cumulative hazard integral: max relative error = {worst:.2e}")

# 3 -------------------------------------------------------------------------------------------
bx, bw = roots_legendre(64)
bx, bw = 0.5 * (bx + 1.0), 0.5 * bw
G = np.linspace(-6, 6, 300)
du = (G[1] - G[0]) ** 2
U0, U1 = np.meshgrid(G, G, indexing="ij")
Lc = np.linalg.cholesky(D)
u0 = Lc[0, 0] * U0
u1 = Lc[1, 0] * U0 + Lc[1, 1] * U1
prior_w = np.exp(-0.5 * (U0 ** 2 + U1 ** 2)) / (2 * np.pi) * du          # standard-normal mass per cell


def H(t, a, c):
    raise NotImplementedError


worst = 0.0
for idx in range(0, len(pat), 160):
    pid = pat["id"][idx]
    z, e, T, d = pat["treatment"][idx], pat["entry"][idx], pat["time"][idx], pat["event"][idx]
    mm = mea[mea["id"] == pid]
    a = b0 + b2 * z + u0
    c = b1 + u1
    resid = mm["value"].to_numpy()[None, None, :] - (a[..., None] + c[..., None] * mm["time"].to_numpy()[None, None, :])
    lpy = -0.5 * (resid ** 2).sum(-1) / s ** 2 - len(mm) * np.log(np.sqrt(2 * np.pi) * s)
    Hc = lam * np.exp(gam * z + alpha * a) * T ** k * (2 * bx * bw * np.exp(alpha * c[..., None] * T * bx ** (2.0 / k))).sum(-1)
    lf = -Hc + (d * (np.log(lam * k) + (k - 1) * np.log(T) + gam * z + alpha * (a + c * T)) if d else 0.0)
    num = np.sum(np.exp(lpy + lf) * prior_w)
    He = lam * np.exp(gam * z + alpha * a) * e ** k * (2 * bx * bw * np.exp(alpha * c[..., None] * e * bx ** (2.0 / k))).sum(-1)
    den = np.sum(np.exp(-He) * prior_w)
    brute = np.log(num) - np.log(den)
    one = {key: (v[idx:idx + 1] if isinstance(v, np.ndarray) else v) for key, v in data.items() if key != "stats"}
    one["stats"] = {key: v[idx:idx + 1] for key, v in data["stats"].items()}
    one["N"] = 1
    ref = -E.make_nll(one)(th)
    worst = max(worst, abs(ref - brute))
    print(f"    patient {pid}: n_meas={len(mm)} event={d} entry={e:.2f}  reference={ref:.6f}  brute force={brute:.6f}")
print(f"[3] per-patient log-likelihood: max |reference - brute force| = {worst:.2e}")
