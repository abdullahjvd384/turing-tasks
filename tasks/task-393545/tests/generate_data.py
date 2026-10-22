"""Synthetic collar-record generator for collar-records-behavioural-bout-lengths (v4: heterogeneous animals).

Generative model (per dataset: 200 animals, each tracked for 60 to 200 consecutive hours):

  * behaviour: two states, encamped (E) and travelling (T), that alternate. Animal a has a tempo factor
    theta_a in [0.5, 2], drawn independently per animal from a law whose FORM differs between datasets
    (TEMPO below: truncated lognormal, two- and three-point, log-uniform). Given theta_a, each bout of state s
    lasts D = round(theta_a * X) hours (halves rounded up), with X drawn independently from the state's
    continuous base law F_s, supported in [3, 60] for E and [3, 20] for T (FORM varies: truncated lognormal,
    truncated Weibull, uniform, two-component mixtures). Hence E bouts last 2..120 h and T bouts 2..40 h, and
    animal a's bout-length pmf is p_s(d | theta_a) = F_s((d + 0.5) / theta_a) - F_s((d - 0.5) / theta_a).
  * equilibrium start: each animal's behaviour has run for a long time when tracking starts (stationary
    alternating renewal process given theta_a: the first state is s with probability mu_s(a) / (mu_E(a) + mu_T(a))
    and the bout in progress is length-biased, with a uniform position inside it). Tracking stops after T_a
    hours, T_a uniform on 60..200, independent of theta_a and of the behaviour.
  * hourly record: lost with probability miss_s (state-dependent); otherwise the step is c_a * X with X from
    the state's step-length law and c_a the animal's step-scale factor (independent of theta_a; always in
    [0.5, 2]), and the turning angle comes from the state's angle law. Given the states, records are independent.

Scored (ground truth computed exactly from the generating laws and the dataset's own tempo factors; nothing
is fitted): with mu_s(a) = sum_d d p_s(d | theta_a) the mean bout length of animal a in state s (A animals),
    mean_encamped   = (1/A) sum_a mu_E(a)                         (hours)
    mean_travelling = (1/A) sum_a mu_T(a)                         (hours)
    sd_encamped     = sqrt((1/A) sum_a (mu_E(a) - mean_encamped)^2)   (between-animal SD, hours)

This file is the source of every expected value the verifier uses: tests/data/ground_truth.json is written
by main() below, together with the hidden and development datasets. With numpy 1.26.4 (the version in both
images) a run reproduces every file byte for byte (fixed per-dataset seeds, LF line endings).

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/records.csv,
      <out_dir>/tests/data/hidden_{1..6}/hidden_records.csv and <out_dir>/tests/data/ground_truth.json;
      --dev-truth also writes the development truth.
  Reproduce the shipped files (e.g. in the verifier image):
      python3 /tests/generate_data.py /tmp/regen && diff -r /tmp/regen/tests/data /tests/data
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

DMIN, DMAX = 2, 120
N_ANIMALS = 200
T_LO, T_HI = 60, 200
D = np.arange(DMIN, DMAX + 1)


# ----------------------------------------------------------------------------- bout-length laws
BASE_SUPPORT = {"encamped": (3.0, 60.0), "travelling": (3.0, 20.0)}


def _norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def _raw_cdf(spec, x):
    """Untruncated CDF of a base-law component at x (array)."""
    kind = spec[0]
    x = np.asarray(x, float)
    if kind == "tln":                       # ("tln", median, sigma): lognormal
        return _norm_cdf((np.log(np.maximum(x, 1e-300)) - math.log(spec[1])) / spec[2])
    if kind == "tweib":                     # ("tweib", shape, scale): Weibull
        return 1.0 - np.exp(-(np.maximum(x, 0.0) / spec[2]) ** spec[1])
    if kind == "unif":                      # ("unif",): uniform (truncation gives the support)
        return x
    raise ValueError(kind)


def base_cdf(spec, x, lo, hi):
    """CDF of the base law: the spec truncated to [lo, hi] (mixtures: each component truncated)."""
    x = np.clip(np.asarray(x, float), lo, hi)
    if spec[0] == "mix":                    # ("mix", weight, specA, specB)
        return spec[1] * base_cdf(spec[2], x, lo, hi) + (1.0 - spec[1]) * base_cdf(spec[3], x, lo, hi)
    g_lo, g_hi = _raw_cdf(spec, lo), _raw_cdf(spec, hi)
    return (_raw_cdf(spec, x) - g_lo) / (g_hi - g_lo)


def animal_pmf(spec, state, theta):
    """p_s(d | theta) on d = DMIN..DMAX (aligned with D): P(round(theta X) = d), halves rounded up."""
    lo, hi = BASE_SUPPORT[state]
    F = lambda x: base_cdf(spec["base"][state], x, lo, hi)
    w = F((D + 0.5) / theta) - F((D - 0.5) / theta)
    w = np.maximum(w, 0.0)
    return w / w.sum()


def dwell_truth(pmf):
    mu = float(np.sum(D * pmf))
    return mu, float(np.sum(D * D * pmf) / mu)


def draw_tempo(spec, n, rng):
    kind = spec[0]
    if kind == "lnorm":                     # lognormal(0, sd) restricted to [0.5, 2] by rejection
        out = np.empty(n)
        for i in range(n):
            while True:
                x = math.exp(spec[1] * rng.standard_normal())
                if 0.5 <= x <= 2.0:
                    out[i] = x
                    break
        return out
    if kind == "points":                    # ("points", values, probabilities)
        return np.asarray(spec[1], float)[rng.choice(len(spec[1]), size=n, p=np.asarray(spec[2], float))]
    if kind == "logunif":                   # log-uniform on [0.5, 2]
        return np.exp(rng.uniform(math.log(0.5), math.log(2.0), n))
    raise ValueError(kind)


# ----------------------------------------------------------------------------- record laws
def draw_step(spec, n, rng):
    kind = spec[0]
    if kind == "ln":                        # ("ln", median, sigma)
        return spec[1] * np.exp(spec[2] * rng.standard_normal(n))
    if kind == "gamma":                     # ("gamma", shape, mean)
        return rng.gamma(spec[1], spec[2] / spec[1], n)
    if kind == "weib":                      # ("weib", shape, scale)
        return spec[2] * rng.weibull(spec[1], n)
    if kind == "mix":                       # ("mix", weight, specA, specB)
        a = rng.random(n) < spec[1]
        out = draw_step(spec[3], n, rng)
        out[a] = draw_step(spec[2], int(a.sum()), rng)
        return out
    raise ValueError(kind)


def _wrap(x):
    return np.angle(np.exp(1j * x))


def draw_angle(spec, n, rng):
    kind = spec[0]
    if kind == "vm":                        # ("vm", centre, kappa)
        return _wrap(rng.vonmises(spec[1], spec[2], n))
    if kind == "wc":                        # ("wc", centre, rho): wrapped Cauchy
        rho = spec[2]
        u = rng.random(n)
        return _wrap(spec[1] + 2.0 * np.arctan((1.0 - rho) / (1.0 + rho) * np.tan(np.pi * (u - 0.5))))
    if kind == "unif":
        return _wrap(rng.uniform(-np.pi, np.pi, n))
    if kind == "mix":
        a = rng.random(n) < spec[1]
        out = draw_angle(spec[3], n, rng)
        out[a] = draw_angle(spec[2], int(a.sum()), rng)
        return out
    raise ValueError(kind)


def draw_factors(spec, n, rng):
    kind = spec[0]
    if kind == "none":
        return np.ones(n)
    if kind == "lognorm":                   # lognormal(0, sd) restricted to [0.5, 2] by rejection
        out = np.empty(n)
        for i in range(n):
            while True:
                x = math.exp(spec[1] * rng.standard_normal())
                if 0.5 <= x <= 2.0:
                    out[i] = x
                    break
        return out
    if kind == "unif":
        return rng.uniform(spec[1], spec[2], n)
    if kind == "two":
        return np.where(rng.random(n) < 0.5, spec[1], spec[2])
    raise ValueError(kind)


# ----------------------------------------------------------------------------- dataset specs
PI = math.pi
SPECS = {
    "dataset_1": dict(seed=393545001,
                      base={"encamped": ("tln", 14.0, 0.5), "travelling": ("tweib", 2.0, 6.0)},
                      tempo=("lnorm", 0.4),
                      step={"encamped": ("ln", 40.0, 0.8), "travelling": ("gamma", 3.0, 550.0)},
                      angle={"encamped": ("wc", PI, 0.35), "travelling": ("vm", 0.0, 4.0)},
                      factors=("lognorm", 0.25), miss={"encamped": 0.25, "travelling": 0.05}),
    "dataset_2": dict(seed=393545002,
                      base={"encamped": ("mix", 0.6, ("tln", 6.0, 0.4), ("tln", 28.0, 0.3)), "travelling": ("tln", 5.0, 0.5)},
                      tempo=("points", (0.6, 1.7), (0.5, 0.5)),
                      step={"encamped": ("mix", 0.85, ("ln", 30.0, 0.7), ("ln", 150.0, 0.5)),
                            "travelling": ("weib", 2.2, 650.0)},
                      angle={"encamped": ("mix", 0.5, ("unif",), ("vm", PI, 2.0)), "travelling": ("wc", 0.0, 0.7)},
                      factors=("unif", 0.6, 1.6), miss={"encamped": 0.30, "travelling": 0.03}),
    "dataset_3": dict(seed=393545003,
                      base={"encamped": ("tweib", 3.0, 20.0), "travelling": ("unif",)},
                      tempo=("logunif",),
                      step={"encamped": ("gamma", 1.3, 55.0), "travelling": ("ln", 500.0, 0.45)},
                      angle={"encamped": ("unif",), "travelling": ("vm", 0.0, 6.0)},
                      factors=("two", 0.7, 1.4), miss={"encamped": 0.10, "travelling": 0.10}),
    "hidden_1": dict(seed=393545101,
                     base={"encamped": ("tln", 14.0, 0.6), "travelling": ("mix", 0.7, ("tln", 4.0, 0.3), ("tweib", 3.0, 12.0))},
                     tempo=("points", (0.55, 1.6), (0.5, 0.5)),
                     step={"encamped": ("weib", 0.9, 45.0), "travelling": ("gamma", 4.0, 700.0)},
                     angle={"encamped": ("wc", PI, 0.45), "travelling": ("vm", 0.0, 3.0)},
                     factors=("lognorm", 0.3), miss={"encamped": 0.30, "travelling": 0.04}),
    "hidden_2": dict(seed=393545102,
                     base={"encamped": ("tweib", 1.2, 15.0), "travelling": ("tweib", 3.5, 7.0)},
                     tempo=("lnorm", 0.45),
                     step={"encamped": ("ln", 35.0, 0.9), "travelling": ("weib", 2.0, 600.0)},
                     angle={"encamped": ("mix", 0.6, ("unif",), ("vm", PI, 3.0)), "travelling": ("wc", 0.0, 0.65)},
                     factors=("none",), miss={"encamped": 0.35, "travelling": 0.04}),
    "hidden_3": dict(seed=393545103,
                     base={"encamped": ("tln", 20.0, 0.4), "travelling": ("unif",)},
                     tempo=("points", (0.5, 1.0, 2.0), (0.3, 0.4, 0.3)),
                     step={"encamped": ("gamma", 1.1, 50.0), "travelling": ("mix", 0.8, ("gamma", 4.0, 800.0),
                                                                            ("ln", 220.0, 0.5))},
                     angle={"encamped": ("unif",), "travelling": ("vm", 0.0, 5.0)},
                     factors=("lognorm", 0.3), miss={"encamped": 0.15, "travelling": 0.15}),
    "hidden_4": dict(seed=393545104,
                     base={"encamped": ("mix", 0.5, ("tweib", 2.0, 5.0), ("tweib", 3.0, 35.0)), "travelling": ("tln", 4.5, 0.6)},
                     tempo=("logunif",),
                     step={"encamped": ("mix", 0.9, ("ln", 30.0, 0.6), ("ln", 170.0, 0.4)),
                           "travelling": ("ln", 550.0, 0.5)},
                     angle={"encamped": ("wc", PI, 0.3), "travelling": ("vm", 0.0, 4.0)},
                     factors=("unif", 0.5, 2.0), miss={"encamped": 0.40, "travelling": 0.05}),
    "hidden_5": dict(seed=393545105,
                     base={"encamped": ("tweib", 4.0, 18.0), "travelling": ("mix", 0.5, ("tln", 3.5, 0.2), ("tweib", 4.0, 10.0))},
                     tempo=("points", (0.7, 1.9), (0.6, 0.4)),
                     step={"encamped": ("ln", 50.0, 0.75), "travelling": ("gamma", 3.0, 600.0)},
                     angle={"encamped": ("mix", 0.5, ("unif",), ("wc", PI, 0.5)), "travelling": ("vm", 0.0, 3.5)},
                     factors=("two", 0.6, 1.5), miss={"encamped": 0.25, "travelling": 0.06}),
    "hidden_6": dict(seed=393545106,
                     base={"encamped": ("tln", 12.0, 0.6), "travelling": ("tweib", 1.3, 6.0)},
                     tempo=("lnorm", 0.55),
                     step={"encamped": ("gamma", 1.4, 60.0), "travelling": ("weib", 2.5, 700.0)},
                     angle={"encamped": ("wc", PI, 0.4), "travelling": ("wc", 0.0, 0.75)},
                     factors=("lognorm", 0.2), miss={"encamped": 0.35, "travelling": 0.02}),
}
STATES = ("encamped", "travelling")


def simulate(spec):
    rng = np.random.default_rng(spec["seed"])
    tempo = draw_tempo(spec["tempo"], N_ANIMALS, rng)
    factors = draw_factors(spec["factors"], N_ANIMALS, rng)
    lengths = rng.integers(T_LO, T_HI + 1, N_ANIMALS)
    rows = []
    moments = {s: [] for s in STATES}
    for a in range(N_ANIMALS):
        pmf = {s: animal_pmf(spec, s, tempo[a]) for s in STATES}
        mu = {s: float(np.sum(D * pmf[s])) for s in STATES}
        for st in STATES:
            moments[st].append(dwell_truth(pmf[st]))
        T = int(lengths[a])
        s = 0 if rng.random() < mu[STATES[0]] / (mu[STATES[0]] + mu[STATES[1]]) else 1
        full = int(rng.choice(D, p=D * pmf[STATES[s]] / mu[STATES[s]]))   # length-biased bout in progress
        pos = int(rng.integers(1, full + 1))          # current hour is the pos-th hour of the bout
        remaining = full - pos + 1
        states = []
        while len(states) < T:
            states.extend([s] * remaining)
            s = 1 - s
            remaining = int(rng.choice(D, p=pmf[STATES[s]]))
        states = np.array(states[:T])
        steps = np.empty(T)
        angles = np.empty(T)
        lost = np.empty(T, bool)
        for k, name in enumerate(STATES):
            idx = np.flatnonzero(states == k)
            n = idx.size
            steps[idx] = factors[a] * draw_step(spec["step"][name], n, rng)
            angles[idx] = draw_angle(spec["angle"][name], n, rng)
            lost[idx] = rng.random(n) < spec["miss"][name]
        for t in range(T):
            if lost[t]:
                rows.append(f"{a + 1},{t},,")
            else:
                rows.append(f"{a + 1},{t},{max(steps[t], 0.1):.1f},{angles[t]:.3f}")
    text = "animal,hour,step,angle\n" + "\n".join(rows) + "\n"
    mE = np.array(moments["encamped"])[:, 0]
    mT = np.array(moments["travelling"])[:, 0]
    truth = {"mean_encamped": round(float(mE.mean()), 6),        # average over the dataset's animals
             "mean_travelling": round(float(mT.mean()), 6),
             "sd_encamped": round(float(mE.std()), 6)}            # SD over the animals (divisor A)
    return text, truth, tempo


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def main(argv):
    out = Path(argv[1])
    dev_truth_file = None
    if "--dev-truth" in argv:
        dev_truth_file = Path(argv[argv.index("--dev-truth") + 1])
    truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        text, tr, _ = simulate(spec)
        if name.startswith("dataset_"):
            _write(out / "environment" / "data" / name / "records.csv", text)
            dev_truth[name] = tr
        else:
            _write(out / "tests" / "data" / name / "hidden_records.csv", text)
            truth[name] = tr
    _write(out / "tests" / "data" / "ground_truth.json", json.dumps(truth, indent=2, sort_keys=True) + "\n")
    if dev_truth_file is not None:
        _write(dev_truth_file, json.dumps(dev_truth, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main(sys.argv)
