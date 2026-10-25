"""Generator of every dataset of this task (development and hidden) and of the hidden truth.

Each dataset is n = 400,000 i.i.d. snapshots x_t = A s_t + n_t of a 5-sensor array:
  * A: 5 x r, unit-norm columns, every pair of column lines at least MIN_ANGLE_DEG apart (rejection sampling;
    sets marked `tight` also have one pair within 3 degrees of the floor);
  * s_t: r independent sources, each a unit-variance law of one family below (two with exactly zero fourth
    cumulant: `zkmix`, symmetric, whose sixth moment is infinite, and `skew0`; `impulsive` with infinite eighth
    moment), optionally blurred by a Gaussian component (atomic laws only), times a scale in [1.0, 1.25];
  * n_t: Gaussian, mean 0, covariance Q diag(lam) Q' with lam uniform in NOISE_EIG and Q a random rotation.
The truth of a dataset is A itself (known by construction; nothing is estimated). Every number is drawn from
numpy's PCG64 with the dataset's own seed, so the files are reproduced byte for byte.

usage: python generate_data.py <task dir>     writes environment/data/dataset_k/snapshots.npy,
                                               tests/data/hidden_k/hidden_snapshots.npy, tests/data/ground_truth.json
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 5
N_SNAPSHOTS = 400_000
MIN_ANGLE_DEG = 25.0
SCALE = (1.0, 1.25)
NOISE_EIG = (0.02, 0.15)
BLUR_MAX = 0.15
ATOMIC = ("bpsk", "pam4", "zkmix", "skew0", "sparse", "impulsive")
OTHERS = ("bpsk", "pam4", "uniform", "arcsine", "laplace", "sparse", "impulsive", "gamma")

# name: (seed, r, forced families, tight angle pair)
DATASETS = {
    "dataset_1": (2026102501, 6, ("zkmix",), False),
    "dataset_2": (2026102502, 5, ("skew0",), False),
    "dataset_3": (2026102503, 6, ("impulsive", "zkmix"), False),
    "hidden_1": (2026102511, 5, ("zkmix",), False),
    "hidden_2": (2026102512, 6, ("zkmix", "skew0", "impulsive"), False),
    "hidden_3": (2026102513, 6, ("skew0", "impulsive"), True),
    "hidden_4": (2026102514, 5, ("impulsive", "impulsive"), False),
    "hidden_5": (2026102515, 6, ("zkmix", "zkmix"), False),
    "hidden_6": (2026102516, 6, ("skew0", "impulsive", "gamma"), True),
}


def base(kind, n, g, par):
    """Unit-variance, mean-zero draws of one source family."""
    if kind == "bpsk":
        return g.choice([-1.0, 1.0], n)
    if kind == "pam4":
        return g.choice([-3.0, -1.0, 1.0, 3.0], n) / np.sqrt(5.0)
    if kind == "uniform":
        return g.uniform(-np.sqrt(3.0), np.sqrt(3.0), n)
    if kind == "arcsine":
        return np.sqrt(2.0) * np.sin(g.uniform(0.0, 2.0 * np.pi, n))
    if kind == "laplace":
        return g.laplace(size=n) / np.sqrt(2.0)
    if kind == "sparse":                         # Bernoulli(q) x Gaussian
        return g.standard_normal(n) * (g.random(n) < par["q"]) / np.sqrt(par["q"])
    if kind == "impulsive":                      # Bernoulli(q) x Student t(nu), nu in [6, 8]
        q, nu = par["q"], par["nu"]
        return g.standard_t(nu, n) * (g.random(n) < q) / np.sqrt(q * nu / (nu - 2.0))
    if kind == "gamma":                          # skewed
        k = par["k"]
        return (g.gamma(k, size=n) - k) / np.sqrt(k)
    if kind == "zkmix":                          # symmetric; third and fourth cumulants zero, sixth moment infinite
        c, tau = zkmix_shape(par["w"], par["nu"])
        two_point = c * g.choice([-1.0, 1.0], n)
        return np.where(g.random(n) < par["w"], two_point, tau * g.standard_t(par["nu"], n))
    if kind == "skew0":                          # two-point law with p(1-p) = 1/6: fourth cumulant zero
        p = (1.0 - np.sqrt(1.0 / 3.0)) / 2.0
        return np.where(g.random(n) < p, np.sqrt((1.0 - p) / p), -np.sqrt(p / (1.0 - p)))
    raise ValueError(kind)


def zkmix_shape(w, nu):
    """(c, tau) of the mixture  w x (two-point law at +-c) + (1 - w) x (tau times Student t(nu))  with variance 1
    and fourth cumulant exactly 0 (fourth moment 3): the root in (0, 1 / ((1 - w) m2)) of the quadratic for
    y = tau^2, with m2, m4 the second and fourth moments of Student t(nu) (nu > 4)."""
    m2 = nu / (nu - 2.0)
    m4 = 3.0 * nu * nu / ((nu - 2.0) * (nu - 4.0))
    a = (1 - w) ** 2 * m2 * m2 / w + (1 - w) * m4
    b = -2.0 * (1 - w) * m2 / w
    c0 = 1.0 / w - 3.0
    y = (-b + np.sqrt(b * b - 4 * a * c0)) / (2 * a)
    x = (1.0 - (1 - w) * m2 * y) / w
    assert 0 < y < 1 / ((1 - w) * m2) and x > 0, (w, nu)
    return float(np.sqrt(x)), float(np.sqrt(y))


def draw_params(kind, g):
    par = {"kind": kind}
    if kind == "sparse":
        par["q"] = float(g.uniform(0.1, 0.3))
    if kind == "impulsive":
        par["q"] = float(g.uniform(0.1, 0.3))
        par["nu"] = float(g.uniform(6.0, 8.0))
    if kind == "gamma":
        par["k"] = float(g.uniform(1.0, 2.5))
    if kind == "zkmix":
        par["w"] = float(g.uniform(0.5, 0.6))
        par["nu"] = float(g.uniform(4.5, 5.5))
    par["blur"] = float(g.uniform(0.0, BLUR_MAX)) if kind in ATOMIC and g.random() < 0.6 else 0.0
    par["scale"] = float(g.uniform(*SCALE))
    return par


def source(n, g, par):
    b = par["blur"]
    s = np.sqrt(1.0 - b * b) * base(par["kind"], n, g, par) + b * g.standard_normal(n)
    return par["scale"] * s


def line_angles(A):
    G = np.clip(np.abs(A.T @ A), 0.0, 1.0)
    np.fill_diagonal(G, 0.0)
    return np.degrees(np.arccos(G))


def mixing(r, g, tight):
    while True:
        A = g.standard_normal((D, r))
        A /= np.linalg.norm(A, axis=0)
        ang = line_angles(A)[np.triu_indices(r, 1)]
        if ang.min() >= MIN_ANGLE_DEG and (not tight or ang.min() <= MIN_ANGLE_DEG + 3.0):
            return A


def make(name):
    seed, r, forced, tight = DATASETS[name]
    g = np.random.default_rng(seed)
    A = mixing(r, g, tight)
    kinds = list(forced) + [str(k) for k in g.choice(OTHERS, r - len(forced))]
    kinds = [kinds[i] for i in g.permutation(r)]
    pars = [draw_params(k, g) for k in kinds]
    S = np.stack([source(N_SNAPSHOTS, g, p) for p in pars])
    Q, _ = np.linalg.qr(g.standard_normal((D, D)))
    lam = g.uniform(*NOISE_EIG, D)
    N = (Q * np.sqrt(lam)) @ g.standard_normal((D, N_SNAPSHOTS))
    X = (A @ S + N).T.astype(np.float32)
    meta = {"r": r, "sources": pars, "noise_eigenvalues": sorted(float(v) for v in lam),
            "min_line_angle_deg": float(line_angles(A)[np.triu_indices(r, 1)].min())}
    return X, A, meta


def main(task_dir):
    task = Path(task_dir)
    truth = {}
    for name in DATASETS:
        X, A, meta = make(name)
        if name.startswith("hidden_"):
            out = task / "tests" / "data" / name
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "hidden_snapshots.npy", X)
            truth[name] = {"num_sources": meta["r"], "mixing_columns": [[float(v) for v in A[:, i]]
                                                                          for i in range(A.shape[1])]}
        else:
            out = task / "environment" / "data" / name
            out.mkdir(parents=True, exist_ok=True)
            np.save(out / "snapshots.npy", X)
        print(name, meta["r"], [p["kind"] for p in meta["sources"]], round(meta["min_line_angle_deg"], 2), flush=True)
    with open(task / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        json.dump(truth, fh, indent=1, sort_keys=True)
        fh.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
