"""Generator for rainfall-tail-shape-hidden-scale (task #382828).

Writes the three development gauge records and the six hidden records with their ground truth.

    python3 generate_data.py <out_dir>       # writes <out_dir>/dev/gauge_k/depths.csv,
                                             #        <out_dir>/hidden/hidden_k/hidden_depths.csv, truth

Each record is the sequence of consecutive wet hours of one rain gauge (dry hours removed):
    depth_t = s_t * W_t,   t = 1..n
  * W_t are independent generalized Pareto variables with unit scale and the record's shape xi:
    P(W > w) = (1 + xi w)^(-1/xi).  The truth is the planted xi (a constant of this file).
  * log s_t = mu + sum of factors.  Every factor is piecewise constant in t: it holds a value for a
    run of at least MIN_RUN consecutive wet hours (run length = MIN_RUN - 1 + geometric), then takes
    a new value, independently of W.  The factors of a record are
      - a storm-type regime (each type has its own level; the type changes only when a new fast run
        starts) and a fast within-storm factor whose law and run length depend on the current type
        (convective types: wide and fast; stratiform types: narrow and slow);
      - one or more slow season / year factors (independent runs of hundreds to thousands of hours).
  The form of this structure (number of factors, time scales, laws, and that the fast factor is
  coupled to the storm type) is what the instruction withholds.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

MIN_RUN = 3


# ------------------------------------------------------------------------- building blocks
def law(kind, sd, rng, m):
    if kind == "normal":
        return rng.normal(0.0, sd, m)
    if kind == "two":                       # two-point law, mean 0, sd as given, P(high) = 0.3
        p = 0.3
        a = sd / np.sqrt(p * (1 - p))
        return np.where(rng.random(m) < p, a * (1 - p), -a * p)
    if kind == "exp":                       # right-skewed: shifted exponential, mean 0
        return sd * (rng.exponential(1.0, m) - 1.0)
    if kind == "unif":
        return rng.uniform(-sd * 3 ** 0.5, sd * 3 ** 0.5, m)
    if kind == "four":                      # symmetric 4-point law, mean 0, sd as given
        c = sd / np.sqrt(1.05)
        return c * rng.choice(np.array([-1.5, -0.5, 0.5, 1.5]), m, p=[0.2, 0.3, 0.3, 0.2])
    raise ValueError(kind)


def change_mask(n, dwell, rng):
    """runs of length MIN_RUN - 1 + Geom(p) with mean dwell; the first hour starts a run"""
    p = 1.0 / max(dwell - MIN_RUN + 1, 1.0001)
    change = np.zeros(n, dtype=bool)
    t = 0
    while t < n:
        change[t] = True
        t += MIN_RUN - 1 + rng.geometric(p)
    return change


def slow_factor(n, dwell, kind, sd, rng):
    change = change_mask(n, dwell, rng)
    idx = np.cumsum(change) - 1
    return law(kind, sd, rng, int(idx[-1]) + 1)[idx]


def coupled_factor(n, spec, rng):
    """storm-type regime + type-coupled fast factor.  The type can only change when a new fast run
    starts (a storm type is a run of fast runs): a visit of type j lasts a geometric number of fast
    runs with mean type_runs[j]; each fast run lasts MIN_RUN - 1 + geometric intervals with mean
    fast_dwell[j] and carries levels[j] + a value from that type's fast law.  Both factors therefore
    hold every value for at least MIN_RUN intervals.  Returns (log-scale contribution, type path)."""
    probs = np.asarray(spec["type_probs"], float)
    levels = np.asarray(spec["levels"], float)
    out = np.empty(n)
    types = np.empty(n, dtype=np.int64)
    t = 0
    j = int(rng.choice(len(levels), p=probs))
    runs_left = int(rng.geometric(1.0 / spec["type_runs"][j]))
    while t < n:
        if runs_left == 0:
            j = int(rng.choice(len(levels), p=probs))
            runs_left = int(rng.geometric(1.0 / spec["type_runs"][j]))
        d = spec["fast_dwell"][j]
        L = MIN_RUN - 1 + int(rng.geometric(1.0 / max(d - MIN_RUN + 1, 1.0001)))
        v = levels[j] + law(spec["fast_kind"][j], spec["fast_sd"][j], rng, 1)[0]
        out[t:t + L] = v
        types[t:t + L] = j
        t += L
        runs_left -= 1
    return out - out.mean(), types


def gpd(n, xi, rng):
    u = rng.random(n)
    return np.expm1(-xi * np.log(u)) / xi


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    n = spec["n"]
    ls = np.full(n, spec["mu"])
    ls = ls + coupled_factor(n, spec["storm"], rng)[0]
    for dwell, kind, sd in spec["slow"]:
        ls = ls + slow_factor(n, dwell, kind, sd, rng)
    return np.exp(ls) * gpd(n, spec["xi"], rng)


# ------------------------------------------------------------------------- the datasets
def storm(type_runs, levels, fast_dwell, fast_sd, fast_kind, type_probs):
    return dict(type_runs=list(type_runs), levels=list(levels), fast_dwell=list(fast_dwell),
                fast_sd=list(fast_sd), fast_kind=list(fast_kind), type_probs=list(type_probs))


# PROVISIONAL (session 2, 2026-10-14): to be settled by the width sweep and the calibration.
SPECS = {
    # development records
    "gauge_1": dict(seed=382828101, xi=0.11, n=28000, mu=0.3,
                    storm=storm([22, 6], [0.4, -0.4], [5, 25], [0.55, 0.15], ["normal", "normal"], [0.5, 0.5]),
                    slow=[(400, "normal", 0.30), (3000, "normal", 0.30)]),
    "gauge_2": dict(seed=382828102, xi=0.07, n=24000, mu=0.5,
                    storm=storm([30, 5], [0.5, -0.33], [4.5, 30], [0.65, 0.12], ["normal", "normal"], [0.4, 0.6]),
                    slow=[(250, "two", 0.25), (2500, "normal", 0.30)]),
    "gauge_3": dict(seed=382828103, xi=0.15, n=32000, mu=0.2,
                    storm=storm([15, 15], [0.0, 0.0], [8, 8], [0.40, 0.40], ["normal", "normal"], [0.5, 0.5]),
                    slow=[(500, "normal", 0.30), (4000, "normal", 0.25)]),
    # hidden records
    "hidden_1": dict(seed=382828201, xi=0.09, n=42000, mu=0.3,
                     storm=storm([25, 6], [0.4, -0.4], [4.5, 25], [0.60, 0.15], ["normal", "normal"], [0.5, 0.5]),
                     slow=[(400, "normal", 0.30), (3000, "normal", 0.30)]),
    "hidden_2": dict(seed=382828202, xi=0.13, n=40000, mu=0.4,
                     storm=storm([35, 5], [0.5, -0.33], [4, 30], [0.65, 0.10], ["normal", "normal"], [0.4, 0.6]),
                     slow=[(300, "normal", 0.25), (2500, "two", 0.30)]),
    "hidden_3": dict(seed=382828203, xi=0.06, n=46000, mu=0.5,
                     storm=storm([30, 14, 4], [0.5, 0.0, -0.5], [4.5, 10, 40], [0.60, 0.35, 0.10], ["normal", "normal", "normal"], [0.3, 0.4, 0.3]),
                     slow=[(600, "normal", 0.30), (4000, "normal", 0.30)]),
    "hidden_4": dict(seed=382828204, xi=0.17, n=38000, mu=0.2,
                     storm=storm([25, 5], [-0.4, 0.4], [4.5, 25], [0.60, 0.15], ["normal", "normal"], [0.5, 0.5]),
                     slow=[(350, "exp", 0.30), (3500, "normal", 0.30)]),
    "hidden_5": dict(seed=382828205, xi=0.11, n=44000, mu=0.3,
                     storm=storm([15, 15], [0.0, 0.0], [8, 8], [0.40, 0.40], ["normal", "normal"], [0.5, 0.5]),
                     slow=[(200, "normal", 0.25), (900, "normal", 0.25), (5000, "normal", 0.25)]),
    "hidden_6": dict(seed=382828206, xi=0.20, n=40000, mu=0.4,
                     storm=storm([30, 10], [0.3, -0.3], [4, 12], [0.60, 0.40], ["two", "normal"], [0.5, 0.5]),
                     slow=[(450, "normal", 0.30), (3000, "normal", 0.30)]),
}
DEV = ["gauge_1", "gauge_2", "gauge_3"]
HIDDEN = ["hidden_1", "hidden_2", "hidden_3", "hidden_4", "hidden_5", "hidden_6"]


def write_record(path, x, prefix=""):
    path.mkdir(parents=True, exist_ok=True)
    with open(path / f"{prefix}depths.csv", "w", newline="\n") as fh:
        fh.write("interval,depth_mm\n")
        for i, v in enumerate(x, start=1):
            fh.write(f"{i},{v:.4f}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    out = Path(ap.parse_args().out_dir)
    gt, dev_truth = {}, {}
    for name in DEV:
        x = simulate(SPECS[name], SPECS[name]["seed"])
        write_record(out / "dev" / name, x)
        dev_truth[name] = {"xi": SPECS[name]["xi"], "n": int(x.size)}
    for name in HIDDEN:
        x = simulate(SPECS[name], SPECS[name]["seed"])
        write_record(out / "hidden" / name, x, prefix="hidden_")
        gt[name] = {"xi": SPECS[name]["xi"]}
    with open(out / "hidden" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(gt, indent=1, sort_keys=True) + "\n")
    with open(out / "dev_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(dev_truth, indent=1, sort_keys=True) + "\n")
    print(json.dumps(gt, indent=1))


if __name__ == "__main__":
    sys.exit(main())
