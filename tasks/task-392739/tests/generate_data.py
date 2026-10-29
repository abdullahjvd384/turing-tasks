"""Data generator for traced-outbreak-reproduction-number, v2 (deterministic; numpy only).

Each dataset is one outbreak line list. Infections form a three-type branching process in continuous time
(age groups 0, 1, 2): an infection of group j causes infections of group i at rate A[i][j] g(s) at lag s, with
g the gamma serial-interval density (shape 3, mean 6 days). No infection exists before day 0.

Importations (infections acquired abroad) of group i arrive at rate mu_i V(t) eta(t): V is the published daily
travel volume (seasonal cycle, weekly cycle, holiday peaks; written to travel.csv), mu is unknown, and eta is a hidden
positive factor with mean 1, independent of V, of transmission and of detection. eta moves on the time scale of days
(groups of infected travellers arriving together): Markov regime switching with fresh lognormal values or a
log-Gaussian autoregression on daily steps, depending on the dataset. The line list does not say which cases were
infected abroad.

Detection depends on the genealogy: an infection whose infector was detected is found by contact tracing with
probability pi_trace; an infection not found by tracing (every importation included) is detected through symptoms
with probability pi_symptom; undetected infections still transmit. Only detected cases are written (onset time to the
hour, age group). Truth (ground_truth.json): the reproduction number, the spectral radius of A, known by construction
(nothing is fitted).

Usage: python generate_data.py [task dir]   (writes environment/data and tests/data)
"""
import json
import sys
from pathlib import Path

import numpy as np

K = 3
SERIAL_SHAPE, SERIAL_MEAN = 3.0, 6.0
DAYS = 1460

# One specification per dataset, fixed before generating the files; seeds pre-registered.
#   rho: spectral radius of A; shape: relative pattern of A (scaled to rho); mu: importations per day at V = eta = 1;
#   eta: ("switch", mean dwell days, log-sd) or ("ar", correlation time days, log-sd);
#   travel: (seasonal amplitude, weekend factor, weekday factor, holidays per year, holiday factor);
#   pi_symptom, pi_trace: detection probabilities.
SPECS = {
    "dataset_1": dict(seed=501, rho=0.55, shape="mixed", mu=(4.0, 5.0, 2.4), eta=("switch", 5.0, 0.60),
                      travel=(0.35, 1.6, 0.6, 3, 2.0), pi_symptom=0.25, pi_trace=0.75),
    "dataset_2": dict(seed=502, rho=0.70, shape="adult", mu=(4.2, 6.0, 3.0), eta=("ar", 4.0, 0.55),
                      travel=(0.30, 1.5, 0.7, 2, 2.2), pi_symptom=0.30, pi_trace=0.70),
    "dataset_3": dict(seed=503, rho=0.45, shape="child", mu=(4.5, 5.0, 2.5), eta=("switch", 7.0, 0.65),
                      travel=(0.40, 1.7, 0.5, 4, 1.8), pi_symptom=0.20, pi_trace=0.80),
    # low transmission driven by school-age mixing, short importation bursts
    "hidden_1": dict(seed=601, rho=0.45, shape="child", mu=(10.5, 12.0, 6.0), eta=("switch", 4.0, 0.60),
                     travel=(0.35, 1.6, 0.6, 3, 2.0), pi_symptom=0.25, pi_trace=0.75),
    # the highest transmission
    "hidden_2": dict(seed=602, rho=0.75, shape="mixed", mu=(3.6, 4.5, 2.4), eta=("ar", 5.0, 0.70),
                     travel=(0.25, 1.5, 0.7, 2, 2.4), pi_symptom=0.30, pi_trace=0.70),
    # very effective tracing
    "hidden_3": dict(seed=603, rho=0.65, shape="adult", mu=(4.8, 6.7, 3.2), eta=("switch", 6.0, 0.70),
                     travel=(0.45, 1.7, 0.5, 3, 1.8), pi_symptom=0.20, pi_trace=0.85),
    # weak detection, the fastest importation factor
    "hidden_4": dict(seed=604, rho=0.70, shape="elderly", mu=(4.3, 5.8, 4.3), eta=("ar", 3.0, 0.70),
                     travel=(0.30, 1.6, 0.6, 4, 2.0), pi_symptom=0.20, pi_trace=0.60),
    # strong cross-group mixing, strong symptom detection
    "hidden_5": dict(seed=605, rho=0.55, shape="mixed", mu=(3.6, 4.8, 2.2), eta=("switch", 8.0, 0.60),
                     travel=(0.40, 1.5, 0.7, 3, 2.2), pi_symptom=0.35, pi_trace=0.80),
}
DEV = ("dataset_1", "dataset_2", "dataset_3")
HIDDEN = ("hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5")

# Relative patterns of A[i][j] (row = infected group, column = infector's group), all clearly full rank; scaled to rho.
SHAPES = {
    "mixed":   [[1.0, 0.6, 0.3], [0.7, 1.0, 0.6], [0.3, 0.6, 0.9]],
    "child":   [[1.6, 0.5, 0.2], [0.8, 0.7, 0.4], [0.2, 0.4, 0.6]],
    "adult":   [[0.6, 0.5, 0.2], [0.7, 1.5, 0.7], [0.2, 0.6, 0.7]],
    "elderly": [[0.5, 0.3, 0.3], [0.5, 0.8, 0.7], [0.3, 0.7, 1.4]],
}


def matrix(spec):
    M = np.asarray(SHAPES[spec["shape"]], float)
    return M * spec["rho"] / max(abs(np.linalg.eigvals(M)))


def travel(rng, params):
    """Published daily travel volume, mean 1: seasonal cycle x weekly cycle x holiday peaks."""
    amp, weekend, weekday, n_hol, hol = params
    d = np.arange(DAYS)
    season = 1 + amp * np.sin(2 * np.pi * d / 365.25 + rng.uniform(0, 2 * np.pi))
    week = np.where((d + rng.integers(7)) % 7 >= 5, weekend, weekday)
    peaks = np.ones(DAYS)
    for y in range(DAYS // 365 + 1):
        for _ in range(n_hol):
            s = int(y * 365 + rng.uniform(0, 355))
            peaks[s:s + 10] *= hol
    v = season * week * peaks
    return np.round(v / v.mean(), 4)


def eta_path(rng, eta):
    """Hidden importation factor per day, mean 1 (stationary law)."""
    kind, tau, sd = eta
    out = np.empty(DAYS)
    if kind == "switch":                   # regime switching: exponential dwell, fresh lognormal value
        t = 0.0
        while t < DAYS:
            d = rng.exponential(tau)
            out[int(t):int(np.ceil(min(t + d, DAYS)))] = rng.lognormal(-sd ** 2 / 2, sd)
            t += d
        return out
    phi = np.exp(-1.0 / tau)                # log-Gaussian AR(1) on daily steps
    x = np.empty(DAYS)
    x[0] = rng.normal(0.0, sd)
    eps = rng.normal(0.0, sd * np.sqrt(1 - phi ** 2), DAYS)
    for k in range(1, DAYS):
        x[k] = phi * x[k - 1] + eps[k]
    return np.exp(x - sd ** 2 / 2)


def simulate(spec):
    """All infections (time, group, detected, imported) of one outbreak, generation by generation, and V."""
    rng = np.random.default_rng(spec["seed"])
    A = matrix(spec)
    V = travel(rng, spec["travel"])
    eta = eta_path(rng, spec["eta"])
    tim, grp = [], []
    for day in range(DAYS):
        for i in range(K):
            n = rng.poisson(spec["mu"][i] * V[day] * eta[day])
            tim.extend(day + rng.uniform(0.0, 1.0, n))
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
    return tim[o], grp[o], det[o], imp[o], A, V, eta


def make(name):
    spec = SPECS[name]
    tim, grp, det, imp, A, V, eta = simulate(spec)
    onset = np.round(tim[det] * 24.0) / 24.0              # recorded to the hour
    cases = "onset,age_group\n" + "".join(f"{t:.4f},{g}\n" for t, g in zip(onset, grp[det]))
    trav = "day,volume\n" + "".join(f"{k},{v:.4f}\n" for k, v in enumerate(V))
    surv = {"days": DAYS, "pi_symptom": spec["pi_symptom"], "pi_trace": spec["pi_trace"]}
    truth = {"reproduction_number": float(max(abs(np.linalg.eigvals(A))))}
    info = {"infections": int(len(tim)), "detected": int(det.sum()), "detected_imported": int((det & imp).sum()),
            "eta_sd": float(eta.std()), "eta_mean": float(eta.mean())}
    return cases, trav, surv, truth, info


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    truth = {}
    for name in DEV + HIDDEN:
        cases, trav, surv, t, _ = make(name)
        if name in DEV:
            d, prefix = task_dir / "environment" / "data" / name, ""
        else:
            d, prefix = task_dir / "tests" / "data" / name, "hidden_"
            truth[name] = t
        d.mkdir(parents=True, exist_ok=True)
        (d / f"{prefix}cases.csv").write_text(cases, newline="\n")      # LF on every platform (byte-exact)
        (d / f"{prefix}travel.csv").write_text(trav, newline="\n")
        (d / f"{prefix}surveillance.json").write_text(json.dumps(surv, indent=1) + "\n", newline="\n")
    (task_dir / "tests" / "data" / "ground_truth.json").write_text(json.dumps(truth, indent=1) + "\n", newline="\n")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1])
