"""Data generator for swarm-catalogue-unrecorded-triggering (deterministic; numpy only).

Each dataset is the earthquake catalogue of one swarm region over 3650 days. The complete seismicity is a temporal
ETAS process of every earthquake with magnitude at least M0 = 2.0: background earthquakes arrive at a constant rate mu;
an earthquake of magnitude m triggers direct aftershocks at rate K 10^(alpha (m - M0)) f(s) at lag s, where f is the
Omori-Utsu density (p - 1)/c (1 + s/c)^(-p) truncated to 0 < s <= 30 days and renormalised; magnitudes are
Gutenberg-Richter (exponential above M0 with b-value b), independent of everything else. No earthquake exists before
day 0, and aftershocks after day 3650 are not simulated.

The seismic network records an earthquake if and only if its magnitude is at least the recording magnitude Mr > M0
(given per dataset). Unrecorded earthquakes still trigger aftershocks. Recorded times are written to 1e-5 day and
magnitudes to 0.01.

Truth (ground_truth.json), known by construction (nothing is fitted):
  branching_ratio      n = K b / (b - alpha), the mean number of direct aftershocks (M >= M0) of one earthquake;
  background_fraction  the share of the recorded earthquakes that are background earthquakes (not triggered by any
                       earlier earthquake, recorded or not), counted in the simulation.

Usage: python generate_data.py [task dir]   (writes environment/data and tests/data)
"""
import json
import sys
from pathlib import Path

import numpy as np

DAYS = 3650.0
M0 = 2.0
H = 30.0        # support of the Omori-Utsu density, days
LN10 = np.log(10.0)

# One specification per dataset, fixed before generating the files; seeds pre-registered.
#   b: Gutenberg-Richter b-value; alpha: productivity exponent; n: branching ratio (sets K); c (days), p: Omori-Utsu;
#   mr: recording magnitude; rec: expected number of recorded earthquakes (sets mu).
SPECS = {
    "dataset_1": dict(seed=501, b=1.00, alpha=0.45, n=0.60, c=0.005, p=1.15, mr=2.4, rec=7000),
    "dataset_2": dict(seed=502, b=0.95, alpha=0.35, n=0.50, c=0.003, p=1.20, mr=2.5, rec=6500),
    "dataset_3": dict(seed=503, b=1.05, alpha=0.50, n=0.70, c=0.008, p=1.12, mr=2.3, rec=7500),
    # productive small earthquakes, wide unrecorded band
    "hidden_1": dict(seed=601, b=1.00, alpha=0.50, n=0.65, c=0.004, p=1.18, mr=2.45, rec=7500),
    # weakly magnitude-dependent productivity, low branching
    "hidden_2": dict(seed=602, b=0.92, alpha=0.30, n=0.48, c=0.006, p=1.25, mr=2.55, rec=6500),
    # near the upper end of alpha and n, narrow unrecorded band
    "hidden_3": dict(seed=603, b=1.08, alpha=0.55, n=0.72, c=0.003, p=1.10, mr=2.35, rec=8000),
    # widest unrecorded band
    "hidden_4": dict(seed=604, b=0.98, alpha=0.40, n=0.55, c=0.008, p=1.15, mr=2.6, rec=6500),
    # short Omori-Utsu c, moderate everything else
    "hidden_5": dict(seed=605, b=1.03, alpha=0.45, n=0.62, c=0.002, p=1.22, mr=2.4, rec=7000),
}
DEV = ("dataset_1", "dataset_2", "dataset_3")
HIDDEN = ("hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5")


def params(spec):
    b, alpha, n = spec["b"], spec["alpha"], spec["n"]
    K = n * (b - alpha) / b
    q = 10.0 ** (-b * (spec["mr"] - M0))                       # share of earthquakes that are recorded
    mu = spec["rec"] * (1.0 - n) / (DAYS * q)
    return mu, K


def simulate(spec, seed=None):
    """Every earthquake (time, magnitude, is_background) of one catalogue, generation by generation."""
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)
    mu, K = params(spec)
    beta = spec["b"] * LN10
    c, p, alpha = spec["c"], spec["p"], spec["alpha"]
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    nb = rng.poisson(mu * DAYS)
    gt = np.sort(rng.uniform(0.0, DAYS, nb))
    gm = M0 + rng.exponential(1.0 / beta, nb)
    ts, ms, bg = [gt], [gm], [np.ones(nb, bool)]
    while gt.size:
        k = rng.poisson(K * 10.0 ** (alpha * (gm - M0)))
        parent = np.repeat(np.arange(gt.size), k)
        if parent.size == 0:
            break
        u = rng.random(parent.size) * Z                         # inverse CDF of the truncated Omori-Utsu law
        t_new = gt[parent] + c * ((1.0 - u) ** (-1.0 / (p - 1.0)) - 1.0)
        gt = t_new[t_new < DAYS]
        gm = M0 + rng.exponential(1.0 / beta, gt.size)
        ts.append(gt); ms.append(gm); bg.append(np.zeros(gt.size, bool))
    t, m, b_ = np.concatenate(ts), np.concatenate(ms), np.concatenate(bg)
    o = np.argsort(t, kind="stable")
    return t[o], m[o], b_[o]


def make(name, seed=None):
    spec = SPECS[name]
    t, m, is_bg = simulate(spec, seed)
    rec = m >= spec["mr"]
    rows = ["time,magnitude"] + [f"{x:.5f},{y:.2f}" for x, y in zip(t[rec], m[rec])]
    network = {"days": DAYS, "triggering_magnitude": M0, "recording_magnitude": spec["mr"]}
    truth = {"branching_ratio": float(spec["n"]), "background_fraction": float(is_bg[rec].mean())}
    info = {"earthquakes": int(t.size), "recorded": int(rec.sum()), "max_magnitude": float(m.max())}
    return "\n".join(rows) + "\n", network, truth, info


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    truth = {}
    for name in DEV + HIDDEN:
        csv, network, t, _ = make(name)
        if name in DEV:
            d, prefix = task_dir / "environment" / "data" / name, ""
        else:
            d, prefix = task_dir / "tests" / "data" / name, "hidden_"
            truth[name] = t
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{prefix}catalog.csv").write_text(csv, newline="\n")    # LF on every platform (byte-exact regeneration)
        (d / f"{prefix}network.json").write_text(json.dumps(network, indent=1) + "\n", newline="\n")
    (task_dir / "tests" / "data" / "ground_truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
