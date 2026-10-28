"""Data generator for traced-outbreak-reproduction-number (deterministic; numpy only).

Each dataset is one outbreak line list. Infections form a three-type branching process in continuous time
(age groups 0, 1, 2): an infection of group j causes infections of group i at rate A[i][j] g(s) at lag s, with
g the gamma serial-interval density (shape 3, mean 6 days). Importations of group i arrive at rate mu_i L(t),
where L is a random persistent level shared by the three groups (its form differs between datasets: Markov
regime switching or a log-Gaussian autoregression on daily steps). No infection exists before day 0.

Detection depends on the genealogy: an infection whose infector was detected is found by contact tracing with
probability pi_trace; an infection not found by tracing (every importation included) is detected through symptoms
with probability pi_symptom; undetected infections still transmit. Only detected cases are written (onset time to
the hour, age group, and whether the case is an importation: detected importations are flagged, as travel-associated
cases are in real line lists). Truth (ground_truth.json): the reproduction number, i.e. the spectral radius of A, known by
construction (nothing is fitted).

Usage: python generate_data.py [task dir]   (writes environment/data and tests/data)
"""
import json
import sys
from pathlib import Path

import numpy as np

K = 3
SERIAL_SHAPE, SERIAL_MEAN = 3.0, 6.0
DAYS = 1460.0

# One specification per dataset, fixed before generating the files; seeds pre-registered.
#   rho: spectral radius of A; shape: relative pattern of A (scaled to rho); mu: importations per day at L = 1;
#   level: ("switch", mean dwell days, log-sd) or ("ar", correlation time days, log-sd);
#   pi_symptom, pi_trace: detection probabilities.
SPECS = {
    "dataset_1": dict(seed=301, rho=0.60, shape="mixed", mu=(2.40, 3.30, 1.50), level=("switch", 35.0, 0.55),
                      pi_symptom=0.25, pi_trace=0.75),
    "dataset_2": dict(seed=302, rho=0.72, shape="adult", mu=(1.65, 2.40, 1.20), level=("ar", 30.0, 0.50),
                      pi_symptom=0.30, pi_trace=0.70),
    "dataset_3": dict(seed=303, rho=0.50, shape="child", mu=(3.30, 3.90, 1.80), level=("switch", 45.0, 0.60),
                      pi_symptom=0.20, pi_trace=0.80),
    # low transmission, driven by school-age mixing
    "hidden_1": dict(seed=401, rho=0.45, shape="child", mu=(3.60, 4.20, 2.10), level=("switch", 40.0, 0.55),
                     pi_symptom=0.25, pi_trace=0.75),
    # near-critical transmission
    "hidden_2": dict(seed=402, rho=0.80, shape="mixed", mu=(1.35, 1.80, 0.90), level=("ar", 35.0, 0.50),
                     pi_symptom=0.30, pi_trace=0.70),
    # very effective tracing: the strongest ascertainment clustering
    "hidden_3": dict(seed=403, rho=0.65, shape="adult", mu=(2.10, 3.00, 1.35), level=("switch", 30.0, 0.60),
                     pi_symptom=0.20, pi_trace=0.85),
    # weak symptom detection, weak tracing
    "hidden_4": dict(seed=404, rho=0.70, shape="elderly", mu=(1.80, 2.55, 1.80), level=("ar", 45.0, 0.55),
                     pi_symptom=0.20, pi_trace=0.60),
    # moderate transmission, strong cross-group mixing, slow level
    "hidden_5": dict(seed=405, rho=0.55, shape="mixed", mu=(2.70, 3.60, 1.65), level=("switch", 60.0, 0.60),
                     pi_symptom=0.35, pi_trace=0.80),
}
DEV = ("dataset_1", "dataset_2", "dataset_3")
HIDDEN = ("hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5")

# Relative patterns of A[i][j] (row = infected group, column = infector's group); each is scaled to rho.
SHAPES = {
    "mixed":   [[1.0, 0.6, 0.3], [0.7, 1.0, 0.6], [0.3, 0.6, 0.9]],
    "child":   [[1.6, 0.5, 0.2], [0.8, 0.7, 0.4], [0.2, 0.4, 0.6]],
    "adult":   [[0.6, 0.5, 0.2], [0.7, 1.5, 0.7], [0.2, 0.6, 0.7]],
    "elderly": [[0.5, 0.3, 0.3], [0.5, 0.8, 0.7], [0.3, 0.7, 1.4]],
}


def matrix(spec):
    M = np.asarray(SHAPES[spec["shape"]], float)
    return M * spec["rho"] / max(abs(np.linalg.eigvals(M)))


def level_path(rng, level):
    """Piecewise-constant level with mean 1 on [0, DAYS): list of (start, end, value)."""
    kind, tau, sd = level
    if kind == "switch":                   # regime switching: exponential dwell, fresh lognormal value
        t, seg = 0.0, []
        while t < DAYS:
            d = rng.exponential(tau)
            seg.append((t, min(t + d, DAYS), rng.lognormal(-sd ** 2 / 2, sd)))
            t += d
        return seg
    phi = np.exp(-1.0 / tau)                # log-Gaussian AR(1) on daily steps
    n = int(np.ceil(DAYS))
    x = np.empty(n)
    x[0] = rng.normal(0.0, sd)
    eps = rng.normal(0.0, sd * np.sqrt(1 - phi ** 2), n)
    for k in range(1, n):
        x[k] = phi * x[k - 1] + eps[k]
    return [(k, min(k + 1.0, DAYS), float(np.exp(x[k] - sd ** 2 / 2))) for k in range(n)]


def simulate(spec):
    """All infections (time, group, detected, imported) of one outbreak, generation by generation."""
    rng = np.random.default_rng(spec["seed"])
    A = matrix(spec)
    tim, grp = [], []
    for a, b, lev in level_path(rng, spec["level"]):
        for i in range(K):
            n = rng.poisson(spec["mu"][i] * lev * (b - a))
            tim.extend(rng.uniform(a, b, n))
            grp.extend([i] * n)
    n_imported = len(tim)
    det = list(rng.random(len(tim)) < spec["pi_symptom"])
    p_traced = spec["pi_trace"] + (1 - spec["pi_trace"]) * spec["pi_symptom"]
    frontier = list(range(len(tim)))
    scale = SERIAL_MEAN / SERIAL_SHAPE
    while frontier:
        nxt = []
        for p in frontier:
            for i in range(K):
                m = rng.poisson(A[i, grp[p]])
                if not m:
                    continue
                for tc in tim[p] + rng.gamma(SERIAL_SHAPE, scale, m):
                    if tc < DAYS:
                        tim.append(float(tc))
                        grp.append(i)
                        det.append(bool(rng.random() < (p_traced if det[p] else spec["pi_symptom"])))
                        nxt.append(len(tim) - 1)
        frontier = nxt
    tim, grp, det = np.asarray(tim), np.asarray(grp), np.asarray(det)
    imp = np.arange(len(tim)) < n_imported
    o = np.argsort(tim, kind="stable")
    return tim[o], grp[o], det[o], imp[o], A


def make(name):
    spec = SPECS[name]
    tim, grp, det, imp, A = simulate(spec)
    onset = np.round(tim[det] * 24.0) / 24.0              # recorded to the hour
    rows = ["onset,age_group,imported"] + [f"{t:.4f},{g},{int(m)}" for t, g, m in zip(onset, grp[det], imp[det])]
    surv = {"days": DAYS, "pi_symptom": spec["pi_symptom"], "pi_trace": spec["pi_trace"]}
    truth = {"reproduction_number": float(max(abs(np.linalg.eigvals(A))))}
    info = {"infections": int(len(tim)), "detected": int(det.sum())}
    return "\n".join(rows) + "\n", surv, truth, info


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    truth = {}
    for name in DEV + HIDDEN:
        csv, surv, t, _ = make(name)
        if name in DEV:
            d, prefix = task_dir / "environment" / "data" / name, ""
        else:
            d, prefix = task_dir / "tests" / "data" / name, "hidden_"
            truth[name] = t
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{prefix}cases.csv").write_text(csv, newline="\n")    # LF on every platform (byte-exact regeneration)
        (d / f"{prefix}surveillance.json").write_text(json.dumps(surv, indent=1) + "\n", newline="\n")
    (task_dir / "tests" / "data" / "ground_truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
