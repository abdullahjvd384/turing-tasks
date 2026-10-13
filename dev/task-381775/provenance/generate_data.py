#!/usr/bin/env python3
"""Generator of every dataset of selective-publication-mean-effect, and of the ground truth.

One dataset is one literature: the published studies of a research field, each with its estimate
and its standard error. Latent studies are simulated until the stated number are published:

    s      ~ the dataset's own distribution of standard errors on [0.1, 0.5]
    theta  ~ G                     (true effect; independent of s)
    y      ~ N(theta, s^2)         (reported estimate)
    published with probability p(y / s)

The ground truth of a dataset is the mean of its G, known in closed form from the parameters
below. Nothing is estimated and no solution code is involved.

Usage: python3 generate_data.py OUTDIR
Writes OUTDIR/dev/literature_k/studies.csv, OUTDIR/hidden/hidden_k/hidden_studies.csv,
OUTDIR/hidden/ground_truth.json and OUTDIR/dev_truth.json. Seeds are fixed, line endings are LF,
so the files are reproduced byte for byte.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.special import ndtr, ndtri

# ---------------------------------------------------------------------------------------------
# Distributions of true effects G
#   ("normal", mean, sd)
#   ("gamma", shape, mean, sd, sign)   sign +1: right-skewed, mean - shape*scale + Gamma;
#                                      sign -1: mirrored (left-skewed)
#   ("mix", [(weight, mean, sd), ...]) mixture of normals
# Publication probabilities p(t), t = estimate / standard error (maximum 1, minimum >= 0.1)
#   ("flat",)
#   ("steps", cuts, levels)            levels[k] on [cuts[k-1], cuts[k])
#   ("ramps", base, [(height, centre, width, direction), ...])
#                                      base + sum height * Phi(direction * (t - centre) / width)
# Distributions of the standard error among all studies run, on S_RANGE (study sizes cluster,
# differently in every field)
#   (uniform_weight, [(weight, centre, sd_log), ...])
#                                      log s is uniform on the range with probability
#                                      uniform_weight, otherwise normal around log(centre) with
#                                      standard deviation sd_log, truncated to the range
# ---------------------------------------------------------------------------------------------
S_RANGE = (0.10, 0.5)
SHOULDER = ("mix", [(0.7, 0.10, 0.14), (0.3, 0.55, 0.18)])
SPECS = {
    # development literatures (shipped to the agent, without their truth)
    "literature_1": dict(seed=381775101, K=11000, s_range=S_RANGE,
                         s_law=(0.30, [(0.40, 0.16, 0.15), (0.30, 0.35, 0.20)]),
                         G=("gamma", 2.5, 0.22, 0.26, +1),
                         p=("steps", [0.0, 1.3], [0.12, 0.45, 1.0])),
    "literature_2": dict(seed=381775102, K=10000, s_range=S_RANGE,
                         s_law=(0.25, [(0.75, 0.28, 0.35)]),
                         G=("normal", 0.18, 0.24),
                         p=("ramps", 0.15, [(0.85, 1.9, 0.8, +1)])),
    "literature_3": dict(seed=381775103, K=12000, s_range=S_RANGE,
                         s_law=(0.30, [(0.35, 0.12, 0.10), (0.35, 0.42, 0.12)]),
                         G=("gamma", 3.0, 0.30, 0.28, -1),
                         p=("steps", [2.8], [0.25, 1.0])),
    # hidden literatures (verifier only)
    "hidden_1": dict(seed=381775201, K=12000, s_range=S_RANGE,
                     s_law=(0.30, [(0.40, 0.13, 0.15), (0.30, 0.33, 0.20)]),
                     G=("gamma", 2.0, 0.20, 0.25, +1),
                     p=("steps", [0.0, 1.96], [0.15, 0.40, 1.0])),
    "hidden_2": dict(seed=381775202, K=11000, s_range=S_RANGE,
                     s_law=(0.30, [(0.70, 0.14, 0.20)]),
                     G=("normal", 0.12, 0.22),
                     p=("ramps", 0.10, [(0.90, 2.2, 1.0, +1)])),
    "hidden_3": dict(seed=381775203, K=10000, s_range=S_RANGE,
                     s_law=(0.30, [(0.40, 0.12, 0.12), (0.30, 0.40, 0.15)]),
                     G=SHOULDER,
                     p=("steps", [-1.5, 1.5], [0.50, 1.0, 0.35])),
    "hidden_4": dict(seed=381775204, K=12000, s_range=S_RANGE,
                     s_law=(0.30, [(0.35, 0.13, 0.12), (0.35, 0.30, 0.15)]),
                     G=("normal", 0.25, 0.25),
                     p=("ramps", 0.12, [(0.23, 0.0, 0.001, +1), (0.65, 2.0, 0.6, +1)])),
    "hidden_5": dict(seed=381775205, K=10500, s_range=S_RANGE,
                     s_law=(0.35, [(0.40, 0.14, 0.15), (0.25, 0.42, 0.12)]),
                     G=("normal", 0.30, 0.30),
                     p=("ramps", 0.10, [(0.90, 1.6, 0.7, +1)])),
    "hidden_6": dict(seed=381775206, K=11500, s_range=S_RANGE,
                     s_law=(0.40, [(0.35, 0.12, 0.10), (0.25, 0.28, 0.20)]),
                     G=("gamma", 3.0, 0.16, 0.28, +1),
                     p=("flat",)),
}


def g_mean(g):
    if g[0] == "normal":
        return float(g[1])
    if g[0] == "gamma":
        return float(g[2])
    return float(sum(w * m for w, m, _ in g[1]))


def g_draw(g, n, rng):
    if g[0] == "normal":
        return rng.normal(g[1], g[2], n)
    if g[0] == "gamma":
        shape, mean, sd, sign = g[1], g[2], g[3], g[4]
        scale = sd / np.sqrt(shape)
        x = rng.gamma(shape, scale, n)
        return mean - shape * scale + x if sign > 0 else mean + shape * scale - x
    comp = rng.choice(len(g[1]), size=n, p=[c[0] for c in g[1]])
    return rng.normal(np.array([c[1] for c in g[1]])[comp], np.array([c[2] for c in g[1]])[comp])


def p_eval(p, t):
    t = np.asarray(t, float)
    if p[0] == "flat":
        return np.ones_like(t)
    if p[0] == "steps":
        return np.asarray(p[2], float)[np.searchsorted(np.asarray(p[1], float), t, side="right")]
    out = np.full_like(t, p[1])
    for height, centre, width, direction in p[2]:
        out = out + height * ndtr(direction * (t - centre) / width)
    return out


def s_draw(spec, n, rng):
    lo, hi = np.log(spec["s_range"][0]), np.log(spec["s_range"][1])
    u_weight, bumps = spec["s_law"]
    comp = rng.choice(len(bumps) + 1, size=n, p=[u_weight] + [b[0] for b in bumps])
    u = rng.random(n)
    out = lo + (hi - lo) * u                                  # the uniform part
    for j, (_, centre, sd) in enumerate(bumps, start=1):      # truncated normals by inverse CDF
        a, b = ndtr((lo - np.log(centre)) / sd), ndtr((hi - np.log(centre)) / sd)
        z = np.log(centre) + sd * ndtri(a + (b - a) * u)
        out = np.where(comp == j, z, out)
    return np.exp(np.clip(out, lo, hi))


def truth(spec):
    return {"mean_effect": g_mean(spec["G"])}


def simulate(spec, seed):
    """(estimates, standard errors) of the K published studies, in the order they were run."""
    rng = np.random.default_rng(seed)
    K = spec["K"]
    ys, ss, n_pub = [], [], 0
    while n_pub < K:
        n = 4 * K
        s = s_draw(spec, n, rng)
        theta = g_draw(spec["G"], n, rng)
        y = theta + s * rng.standard_normal(n)
        idx = np.flatnonzero(rng.random(n) < p_eval(spec["p"], y / s))[:K - n_pub]
        ys.append(y[idx]); ss.append(s[idx]); n_pub += len(idx)
    return np.concatenate(ys), np.concatenate(ss)


def write_dataset(path, spec, seed=None, hidden=False):
    """Write studies.csv (hidden_studies.csv for a hidden literature) into the directory path."""
    y, s = simulate(spec, spec["seed"] if seed is None else seed)
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    name = "hidden_studies.csv" if hidden else "studies.csv"
    lines = ["estimate,std_error"] + ["%.6f,%.6f" % (a, b) for a, b in zip(y, s)]
    (path / name).write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


def main(out):
    out = Path(out)
    truths = {"dev": {}, "hidden": {}}
    for name, spec in SPECS.items():
        kind = "hidden" if name.startswith("hidden_") else "dev"
        write_dataset(out / kind / name, spec, hidden=(kind == "hidden"))
        truths[kind][name] = truth(spec)
        print(name, json.dumps(truths[kind][name]))
    (out / "hidden" / "ground_truth.json").write_text(
        json.dumps(truths["hidden"], indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    (out / "dev_truth.json").write_text(
        json.dumps(truths["dev"], indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1])
