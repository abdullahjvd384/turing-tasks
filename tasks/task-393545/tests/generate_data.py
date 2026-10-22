"""Synthetic collar-record generator for collar-records-behavioural-bout-lengths.

Generative model (per dataset: 200 animals, each tracked for 60 to 200 consecutive hours):

  * behaviour: two states, encamped (E) and travelling (T), that alternate. Each bout of a state lasts an
    integer number of hours D drawn independently from that state's bout-length distribution p_s(d),
    d = 2..120 for encamped and d = 2..40 for travelling (each law truncated there); the FORM of p_s differs between datasets (DWELL_FORMS below: geometric, negative binomial,
    discretised Weibull / lognormal, discrete uniform and two-component mixtures of these).
  * equilibrium start: the behaviour process has run for a long time when tracking starts, so the hour
    at which tracking starts is a uniformly chosen hour of a stationary alternating renewal process:
    the first state is s with probability mu_s / (mu_E + mu_T) and the first bout has
    P(remaining length = r) = P(D_s >= r) / mu_s, r >= 1 (exact; sampled below by drawing a length-biased
    full bout length and a uniform position inside it). Tracking stops after T_a hours, T_a uniform on
    60..200 and independent of the behaviour.
  * hourly record: lost with probability miss_s (state-dependent); otherwise it gives the distance
    moved during the hour, step = c_a * X with X from the state's step-length law (FORM varies: lognormal,
    gamma, Weibull, mixtures) and c_a the animal's step-scale factor (law varies; always in [0.5, 2]),
    and the turning angle from the state's angle law (von Mises, wrapped Cauchy, uniform, mixtures).
    Given the states, records are independent.

Scored (ground truth computed exactly from the generating p_s, nothing is fitted):
    mean_<s>    = mu_s     = sum_d d p_s(d)            (mean bout length, hours)
    tw_mean_<s> = lambda_s = sum_d d^2 p_s(d) / mu_s   (time-weighted mean bout length, hours)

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
SUPPORT = {"encamped": 120, "travelling": 40}   # largest bout length of each state
N_ANIMALS = 200
T_LO, T_HI = 60, 200
D = np.arange(DMIN, DMAX + 1)


# ----------------------------------------------------------------------------- bout-length laws
def _norm_cdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x, float) / math.sqrt(2.0)))


def dwell_pmf(spec):
    """pmf over d = DMIN..DMAX (array aligned with D) for a bout-length spec (truncated, renormalised)."""
    kind = spec[0]
    if kind == "geom":                      # 2 + Geometric, mean m before truncation
        m = spec[1]
        q = 1.0 / (m - DMIN + 1.0)
        w = q * (1.0 - q) ** (D - DMIN)
    elif kind == "nb":                      # 2 + NegBin(r), mean m before truncation
        r, m = spec[1], spec[2]
        mean0 = m - DMIN
        pp = r / (r + mean0)
        k = D - DMIN
        logw = (np.vectorize(math.lgamma)(k + r) - math.lgamma(r) - np.vectorize(math.lgamma)(k + 1.0)
                + r * math.log(pp) + k * math.log1p(-pp))
        w = np.exp(logw)
    elif kind == "weib":                    # Weibull(shape k, scale lam) discretised on [d-0.5, d+0.5)
        k, lam = spec[1], spec[2]
        cdf = lambda x: 1.0 - np.exp(-(np.maximum(x, 0.0) / lam) ** k)
        w = cdf(D + 0.5) - cdf(D - 0.5)
    elif kind == "lnorm":                   # lognormal(log median, sigma) discretised
        med, s = spec[1], spec[2]
        cdf = lambda x: _norm_cdf((np.log(np.maximum(x, 1e-300)) - math.log(med)) / s)
        w = cdf(D + 0.5) - cdf(D - 0.5)
    elif kind == "unif":                    # discrete uniform on a..b
        a, b = spec[1], spec[2]
        w = ((D >= a) & (D <= b)).astype(float)
    elif kind == "mix":                     # ("mix", weight, specA, specB)
        wt = spec[1]
        w = wt * dwell_pmf(spec[2]) + (1.0 - wt) * dwell_pmf(spec[3])
    else:
        raise ValueError(kind)
    w = np.asarray(w, float)
    return w / w.sum()


def state_pmf(spec, state):
    """The bout-length pmf of a state: the spec's law truncated to the state's support and renormalised."""
    w = dwell_pmf(spec["dwell"][state]) * (D <= SUPPORT[state])
    return w / w.sum()


def dwell_truth(pmf):
    mu = float(np.sum(D * pmf))
    return mu, float(np.sum(D * D * pmf) / mu)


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
                      dwell={"encamped": ("nb", 2.0, 14.0), "travelling": ("weib", 2.0, 6.5)},
                      step={"encamped": ("ln", 40.0, 0.8), "travelling": ("gamma", 3.0, 550.0)},
                      angle={"encamped": ("wc", PI, 0.35), "travelling": ("vm", 0.0, 4.0)},
                      factors=("lognorm", 0.25), miss={"encamped": 0.25, "travelling": 0.05}),
    "dataset_2": dict(seed=393545002,
                      dwell={"encamped": ("mix", 0.6, ("geom", 5.0), ("lnorm", 28.0, 0.35)),
                             "travelling": ("geom", 5.0)},
                      step={"encamped": ("mix", 0.85, ("ln", 30.0, 0.7), ("ln", 150.0, 0.5)),
                            "travelling": ("weib", 2.2, 650.0)},
                      angle={"encamped": ("mix", 0.5, ("unif",), ("vm", PI, 2.0)), "travelling": ("wc", 0.0, 0.7)},
                      factors=("unif", 0.6, 1.6), miss={"encamped": 0.30, "travelling": 0.03}),
    "dataset_3": dict(seed=393545003,
                      dwell={"encamped": ("weib", 3.0, 22.0), "travelling": ("nb", 4.0, 8.0)},
                      step={"encamped": ("gamma", 1.3, 55.0), "travelling": ("ln", 500.0, 0.45)},
                      angle={"encamped": ("unif",), "travelling": ("vm", 0.0, 6.0)},
                      factors=("two", 0.7, 1.4), miss={"encamped": 0.10, "travelling": 0.10}),
    "hidden_1": dict(seed=393545101,
                     dwell={"encamped": ("lnorm", 16.0, 0.6),
                            "travelling": ("mix", 0.7, ("nb", 3.0, 3.0), ("weib", 3.0, 15.0))},
                     step={"encamped": ("weib", 0.9, 45.0), "travelling": ("gamma", 4.0, 700.0)},
                     angle={"encamped": ("wc", PI, 0.45), "travelling": ("vm", 0.0, 3.0)},
                     factors=("lognorm", 0.3), miss={"encamped": 0.30, "travelling": 0.04}),
    "hidden_2": dict(seed=393545102,
                     dwell={"encamped": ("geom", 12.0), "travelling": ("weib", 3.5, 7.5)},
                     step={"encamped": ("ln", 35.0, 0.9), "travelling": ("weib", 2.0, 600.0)},
                     angle={"encamped": ("mix", 0.6, ("unif",), ("vm", PI, 3.0)), "travelling": ("wc", 0.0, 0.65)},
                     factors=("none",), miss={"encamped": 0.35, "travelling": 0.04}),
    "hidden_3": dict(seed=393545103,
                     dwell={"encamped": ("unif", 10, 40), "travelling": ("lnorm", 4.5, 0.7)},
                     step={"encamped": ("gamma", 1.1, 50.0), "travelling": ("mix", 0.8, ("gamma", 4.0, 800.0),
                                                                            ("ln", 220.0, 0.5))},
                     angle={"encamped": ("unif",), "travelling": ("vm", 0.0, 5.0)},
                     factors=("lognorm", 0.3), miss={"encamped": 0.15, "travelling": 0.15}),
    "hidden_4": dict(seed=393545104,
                     dwell={"encamped": ("mix", 0.5, ("weib", 2.0, 6.5), ("weib", 3.0, 50.0)),
                            "travelling": ("nb", 2.0, 5.0)},
                     step={"encamped": ("mix", 0.9, ("ln", 30.0, 0.6), ("ln", 170.0, 0.4)),
                           "travelling": ("ln", 550.0, 0.5)},
                     angle={"encamped": ("wc", PI, 0.3), "travelling": ("vm", 0.0, 4.0)},
                     factors=("unif", 0.5, 2.0), miss={"encamped": 0.40, "travelling": 0.05}),
    "hidden_5": dict(seed=393545105,
                     dwell={"encamped": ("nb", 6.0, 25.0),
                            "travelling": ("mix", 0.5, ("geom", 3.0), ("weib", 4.0, 13.0))},
                     step={"encamped": ("ln", 50.0, 0.75), "travelling": ("gamma", 3.0, 600.0)},
                     angle={"encamped": ("mix", 0.5, ("unif",), ("wc", PI, 0.5)), "travelling": ("vm", 0.0, 3.5)},
                     factors=("two", 0.6, 1.5), miss={"encamped": 0.25, "travelling": 0.06}),
    "hidden_6": dict(seed=393545106,
                     dwell={"encamped": ("lnorm", 20.0, 1.0), "travelling": ("geom", 8.0)},
                     step={"encamped": ("gamma", 1.4, 60.0), "travelling": ("weib", 2.5, 700.0)},
                     angle={"encamped": ("wc", PI, 0.4), "travelling": ("wc", 0.0, 0.75)},
                     factors=("lognorm", 0.2), miss={"encamped": 0.35, "travelling": 0.02}),
}
STATES = ("encamped", "travelling")


def simulate(spec):
    rng = np.random.default_rng(spec["seed"])
    pmf = {s: state_pmf(spec, s) for s in STATES}
    mu = {s: float(np.sum(D * pmf[s])) for s in STATES}
    # length-biased full-bout law for the bout in progress at the start
    lb = {s: D * pmf[s] / mu[s] for s in STATES}
    factors = draw_factors(spec["factors"], N_ANIMALS, rng)
    lengths = rng.integers(T_LO, T_HI + 1, N_ANIMALS)
    rows = []
    for a in range(N_ANIMALS):
        T = int(lengths[a])
        s = 0 if rng.random() < mu[STATES[0]] / (mu[STATES[0]] + mu[STATES[1]]) else 1
        full = int(rng.choice(D, p=lb[STATES[s]]))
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
    truth = {}
    for s in STATES:
        m, lam = dwell_truth(pmf[s])
        truth[f"mean_{s}"] = round(m, 6)
        truth[f"tw_mean_{s}"] = round(lam, 6)
    return text, truth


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
        text, tr = simulate(spec)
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
