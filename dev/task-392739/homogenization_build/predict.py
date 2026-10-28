"""Reference solution: DC effective conductivity at a new phase-2 conductivity from an impedance spectrum,
with the permittivity of phase 1 unknown.

The effective admittivity of any two-component linear composite obeys the Bergman-Milton spectral
representation: with h = gamma2 / gamma1 and s = 1 / (1 - h),
    Y_ee / gamma1 = 1 - F_e(s),   F_e(s) = integral of dmu_e(z) / (s - z) over z in [0, 1],
where mu_e >= 0 depends only on the geometry, not on the phase properties.
1. For a trial eps1, the measures mu_xx, mu_yy are fitted on a grid by weighted non-negative least squares
   (weights from the stated measurement error). Only near the true eps1 can a non-negative measure
   reproduce both spectra, so eps1 is estimated by minimising the joint chi-square over the stated range.
2. The fitted measures are evaluated at the DC contrast of the query. No form of the geometry is assumed.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import lsq_linear, minimize_scalar

NOISE = 1e-4                 # sd of each real and imaginary part of a measured admittivity, relative to its modulus
EPS0 = 8.8541878128e-12      # F/m
EPS1_RANGE = (3.0, 8.0)      # stated range of the relative permittivity of phase 1


def z_grid():
    """Support points of the spectral measure: uniform on [0, 1] plus geometric refinement at both ends."""
    tail = np.geomspace(1e-10, 1e-2, 160)
    return np.unique(np.concatenate([np.linspace(0.0, 1.0, 801), tail, 1.0 - tail]))


def fit_measure(s, A_obs, z):
    """Non-negative weights mu on z with sum mu_j / (s_i - z_j) ~ 1 - A_obs, weighted by the error sd.
    Returns (mu, chi-square)."""
    G = 1.0 / (s[:, None] - z[None, :])
    wt = 1.0 / (NOISE * np.abs(A_obs))
    M = np.vstack([G.real * wt[:, None], G.imag * wt[:, None]])
    b = np.concatenate([(1.0 - A_obs).real * wt, (1.0 - A_obs).imag * wt])
    r = lsq_linear(M, b, bounds=(0.0, np.inf), method="bvls", max_iter=20000)
    return r.x, 2.0 * r.cost


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    d = Path(args.data_dir)
    ph = json.loads((d / "phases.json").read_text())
    query = json.loads((d / "query.json").read_text())
    spec = np.loadtxt(d / "spectrum.csv", delimiter=",", skiprows=1, ndmin=2)
    omega = 2.0 * np.pi * spec[:, 0]
    Y = {"sigma_xx": spec[:, 1] + 1j * spec[:, 2], "sigma_yy": spec[:, 3] + 1j * spec[:, 4]}
    g2 = ph["sigma2"] + 1j * omega * ph["eps2"]
    z = z_grid()

    def fits(eps1_r):
        g1 = ph["sigma1"] + 1j * omega * eps1_r * EPS0
        s = 1.0 / (1.0 - g2 / g1)
        return {k: fit_measure(s, y / g1, z) for k, y in Y.items()}

    def total_chi2(eps1_r):
        return sum(c for _, c in fits(eps1_r).values())

    # coarse scan of the stated range, then a bounded refinement around the best point
    grid = np.geomspace(*EPS1_RANGE, 41)
    chi = np.array([total_chi2(e) for e in grid])
    k = int(np.argmin(chi))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    best = minimize_scalar(total_chi2, bounds=(lo, hi), method="bounded", options={"xatol": 1e-4})
    eps1_r = best.x if best.fun <= chi[k] else grid[k]

    s_dc = 1.0 / (1.0 - query["sigma2_dc"] / ph["sigma1"])
    out = {k: float(ph["sigma1"] * (1.0 - np.sum(mu / (s_dc - z)))) for k, (mu, _) in fits(eps1_r).items()}
    Path(args.output).write_text(json.dumps(out) + "\n")


if __name__ == "__main__":
    main()
