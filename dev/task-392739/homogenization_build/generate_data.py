"""Data generator for dc-conductivity-from-impedance-spectra (deterministic; numpy + scipy only).

Each dataset is one two-component composite: a periodic L x L square-lattice network whose bonds are
admittance elements of phase 1 or phase 2 (geometry hidden from the solver). Phase q has admittivity
gamma_q(omega) = sigma_q + i omega eps_q. For a unit macroscopic field along e, the effective admittivity
Y_ee = gamma_1 * A_ee(h), h = gamma_2 / gamma_1, where A is the effective tensor of the network with bond
conductances 1 (phase 1) and h (phase 2), normalised so that a homogeneous network has A = I.

Inputs written for the solver: phases.json (sigma1, sigma2, eps2; eps1 is withheld, its range is stated), spectrum.csv (Y_xx, Y_yy at 40
frequencies over three decades, each real and imaginary part with independent Gaussian error of sd
1e-4 |Y|), query.json (sigma2_dc: the conductivity of phase 2 at the target condition, phase 1 unchanged).
Truth (ground_truth.json): the DC effective conductivities sigma1 * A_ee(sigma2_dc / sigma1), computed by a
direct sparse solve of the network (exact up to rounding; nothing is fitted).

Usage: python generate_data.py <task dir>   (writes environment/data and tests/data)
"""
import json
import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

EPS0 = 8.8541878128e-12          # vacuum permittivity, F/m
NOISE = 1e-4                     # sd of each real and imaginary part, relative to |Y|
N_FREQ = 40
DECADES = 3

# One specification per dataset (chosen before generating the files; seeds pre-registered).
#   eps1_r: relative permittivity of phase 1 (not given to the solver); L: lattice size; px, py: probability that a horizontal / vertical bond is phase 2;
#   contrast: sigma2 / sigma1 during the measurement; eps_ratio: eps2 / eps1; wmin: lowest
#   omega in units of sigma1 / eps1; target: sigma2_dc / sigma1.
SPECS = {
    "dataset_1": dict(eps1_r=4.0, seed=101, L=20, px=0.50, py=0.50, contrast=1.0e4, eps_ratio=3.0, wmin=30.0, target=1000.0),
    "dataset_2": dict(eps1_r=6.0, seed=102, L=24, px=0.47, py=0.47, contrast=5.0e3, eps_ratio=4.0, wmin=28.0, target=700.0),
    "dataset_3": dict(eps1_r=3.5, seed=103, L=24, px=0.53, py=0.53, contrast=2.0e4, eps_ratio=2.5, wmin=35.0, target=1500.0),
    # below the percolation threshold of phase 2
    "hidden_1": dict(eps1_r=3.4, seed=201, L=24, px=0.46, py=0.46, contrast=1.0e4, eps_ratio=3.0, wmin=30.0, target=1000.0),
    # at the threshold (bond percolation on the square lattice: 1/2)
    "hidden_2": dict(eps1_r=7.2, seed=202, L=24, px=0.50, py=0.50, contrast=8.0e3, eps_ratio=3.5, wmin=32.0, target=800.0),
    # above the threshold
    "hidden_3": dict(eps1_r=5.0, seed=203, L=24, px=0.54, py=0.54, contrast=1.5e4, eps_ratio=2.5, wmin=27.0, target=1200.0),
    # strongly anisotropic: phase 2 percolates along x only
    "hidden_4": dict(eps1_r=6.5, seed=204, L=24, px=0.56, py=0.44, contrast=1.0e4, eps_ratio=4.5, wmin=30.0, target=600.0),
    # largest network and the largest change of phase-2 conductivity
    "hidden_5": dict(eps1_r=4.3, seed=205, L=28, px=0.50, py=0.50, contrast=3.0e4, eps_ratio=2.0, wmin=38.0, target=2000.0),
}
DEV = ("dataset_1", "dataset_2", "dataset_3")
HIDDEN = ("hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5")


def bond_types(spec):
    """(2, L, L) array: [0] horizontal bond (i,j)-(i+1,j), [1] vertical bond (i,j)-(i,j+1); 1 = phase 2."""
    rng = np.random.default_rng(spec["seed"])
    u = rng.random((2, spec["L"], spec["L"]))
    return np.stack([u[0] < spec["px"], u[1] < spec["py"]]).astype(np.int8)


class Network:
    """Periodic bond network; A(h) is its effective tensor for bond conductances 1 (phase 1), h (phase 2)."""

    def __init__(self, types):
        L = types.shape[1]
        self.N = N = L * L
        I, J = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
        a = (I * L + J).ravel()
        rows, cols, vals = [[], []], [[], []], [[], []]
        F, cnt = [np.zeros((N, 2)), np.zeros((N, 2))], [np.zeros(2), np.zeros(2)]
        for d, (di, dj) in enumerate(((1, 0), (0, 1))):
            b = (((I + di) % L) * L + (J + dj) % L).ravel()
            e = np.array([di, dj], float)
            t = types[d].ravel()
            for q in (0, 1):
                s = t == q
                aa, bb = a[s], b[s]
                rows[q] += [aa, bb, aa, bb]
                cols[q] += [aa, bb, bb, aa]
                vals[q] += [np.ones(aa.size), np.ones(aa.size), -np.ones(aa.size), -np.ones(aa.size)]
                for k in (0, 1):                     # energy sum g (u_b - u_a + e.d)^2
                    np.add.at(F[q][:, k], bb, -e[k])
                    np.add.at(F[q][:, k], aa, e[k])
                cnt[q] += s.sum() * e ** 2
        self.K = []
        for q in (0, 1):
            K = sp.csr_matrix((np.concatenate(vals[q]), (np.concatenate(rows[q]), np.concatenate(cols[q]))),
                              shape=(N, N))
            self.K.append(K[1:, 1:])                       # node 0 pinned (potentials defined up to a constant)
        self.F = [F[0][1:], F[1][1:]]
        self.c = [np.diag(cnt[0]) / N, np.diag(cnt[1]) / N]

    def A(self, h):
        K = (self.K[0] + h * self.K[1]).tocsc()
        F = self.F[0] + h * self.F[1]
        X = spl.splu(K).solve(F.astype(complex) if np.iscomplexobj(h) else F)
        return self.c[0] + h * self.c[1] - (F.T @ X) / self.N


def make(name):
    spec = SPECS[name]
    rng = np.random.default_rng(spec["seed"] + 50_000)     # measurement noise, separate stream
    net = Network(bond_types(spec))
    sigma1 = 1.0e-3                                        # S/m
    eps1 = spec["eps1_r"] * EPS0                            # F/m (not written for the solver)
    sigma2, eps2 = spec["contrast"] * sigma1, spec["eps_ratio"] * eps1
    omega = np.geomspace(spec["wmin"], spec["wmin"] * 10 ** DECADES, N_FREQ) * sigma1 / eps1
    g1, g2 = sigma1 + 1j * omega * eps1, sigma2 + 1j * omega * eps2
    Y = np.array([g * np.diag(net.A(h2)) for g, h2 in zip(g1, g2 / g1)])          # (N_FREQ, 2): xx, yy
    Yobs = Y + NOISE * np.abs(Y) * (rng.normal(size=Y.shape) + 1j * rng.normal(size=Y.shape))
    sigma2_dc = spec["target"] * sigma1
    truth = sigma1 * np.diag(net.A(sigma2_dc / sigma1)).real
    phases = {"sigma1": sigma1, "sigma2": sigma2, "eps2": eps2}
    rows = ["frequency_hz,re_xx,im_xx,re_yy,im_yy"] + [
        f"{w / (2 * np.pi):.10e},{y[0].real:.10e},{y[0].imag:.10e},{y[1].real:.10e},{y[1].imag:.10e}"
        for w, y in zip(omega, Yobs)]
    return phases, "\n".join(rows) + "\n", {"sigma2_dc": sigma2_dc}, {"sigma_xx": truth[0], "sigma_yy": truth[1]}


def main(task_dir):
    task_dir = Path(task_dir)
    truth = {}
    for name in DEV + HIDDEN:
        phases, csv, query, t = make(name)
        if name in DEV:
            d, prefix = task_dir / "environment" / "data" / name, ""
        else:
            d, prefix = task_dir / "tests" / "data" / name, "hidden_"
            truth[name] = t
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{prefix}phases.json").write_text(json.dumps(phases, indent=1) + "\n")
        (d / f"{prefix}spectrum.csv").write_text(csv)
        (d / f"{prefix}query.json").write_text(json.dumps(query, indent=1) + "\n")
    (task_dir / "tests" / "data" / "ground_truth.json").write_text(json.dumps(truth, indent=1) + "\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
