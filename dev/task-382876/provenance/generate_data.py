"""Generator for incubation-period-truncated-linelist (task #382876).

Writes the three development line lists and the six hidden line lists with their ground truth.

    python3 generate_data.py <out_dir>            # writes <out_dir>/{dev,hidden}/...
    python3 generate_data.py <out_dir> --spec S --seed N --replicate-dir D   # calibration replicate

Each line list is one simulated outbreak:
  * infections happen at times drawn from the epidemic curve h(t) = exp(int_0^t r(u) du) on
    [0, T + 1), where the growth rate r(t) is a sum of logistic steps (smooth changes);
  * every infected person has an incubation period drawn independently from the dataset's
    incubation distribution (a closed-form family conditioned on at most 21 days, so its
    quantiles are known exactly);
  * onset day = floor(infection time + incubation period); the person can enter the line list
    only if onset day <= T (right truncation at the study end); the list is a uniformly random
    sample of those persons (constant ascertainment);
  * the exposure window is coarsened at random: a width W (days) is drawn from the dataset's
    window-width distribution and the window is [floor(e) - K, floor(e) - K + W - 1] with K
    uniform on 0..W-1, independent of everything else; it is then clipped to start no earlier
    than day 0 and end no later than the onset day. The probability of a recorded window is
    the same for every infection time inside it.
Ground truth = the exact median and 95th percentile of the incubation distribution (not of the
sample, not of any estimate).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

GRID = 400_001          # infection-time grid for inverse-CDF sampling (step < 2e-4 day)
MAX_INCUBATION = 21.0   # every incubation distribution is conditioned on (0, 21] days


# ---------------------------------------------------------------- incubation distributions
def _lognormal(med, sig):
    return stats.lognorm(s=sig, scale=med)


def family(spec):
    """The spec's incubation distribution conditioned on (0, MAX_INCUBATION]: .cdf(x), .rvs(rng, n)."""
    return _Conditioned(_base_family(spec), MAX_INCUBATION)


class _Conditioned:
    def __init__(self, base, top):
        self.base, self.top = base, top
        self.ftop = float(base.cdf(top))

    def cdf(self, x):
        x = np.minimum(np.asarray(x, float), self.top)
        return self.base.cdf(x) / self.ftop

    def rvs(self, rng, n):
        return self.base.ppf(rng.random(n) * self.ftop)


def _base_family(spec):
    """Unconditioned distribution with .cdf(x) and .ppf(u)."""
    kind, p = spec["kind"], spec["params"]
    if kind == "lognormal":
        d = _lognormal(p["median"], p["sigma"])
        return _Single(d)
    if kind == "gamma":
        return _Single(stats.gamma(a=p["shape"], scale=p["scale"]))
    if kind == "weibull":
        return _Single(stats.weibull_min(c=p["shape"], scale=p["scale"]))
    if kind == "loglogistic":
        return _Single(stats.fisk(c=p["shape"], scale=p["median"]))
    if kind == "gengamma":
        return _Single(stats.gengamma(a=p["a"], c=p["c"], scale=p["scale"]))
    if kind == "lognormal_mixture":
        comps = [(w, _lognormal(m, s)) for w, m, s in p["components"]]
        return _Mixture(comps)
    if kind == "gamma_mixture":
        comps = [(w, stats.gamma(a=k, scale=th)) for w, k, th in p["components"]]
        return _Mixture(comps)
    raise ValueError(kind)


class _Single:
    def __init__(self, d):
        self.d = d

    def cdf(self, x):
        return self.d.cdf(x)

    def ppf(self, u):
        return self.d.ppf(u)


class _Mixture:
    def __init__(self, comps):
        w = np.array([c[0] for c in comps], float)
        self.w = w / w.sum()
        self.ds = [c[1] for c in comps]

    def cdf(self, x):
        return sum(w * d.cdf(x) for w, d in zip(self.w, self.ds))

    def ppf(self, u):
        u = np.atleast_1d(np.asarray(u, float))
        lo, hi = np.full(u.shape, 1e-9), np.full(u.shape, 1e3)
        for _ in range(80):                       # bisection on the exact mixture CDF
            mid = 0.5 * (lo + hi)
            below = self.cdf(mid) < u
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        return 0.5 * (lo + hi)


def true_quantile(spec, q):
    f = family(spec)
    return float(optimize.brentq(lambda s: f.cdf(s) - q, 1e-9, MAX_INCUBATION, xtol=1e-12, rtol=1e-14))


# ---------------------------------------------------------------- epidemic curve
def growth_rate(t, curve):
    """r(t) = r0 + sum_k (r_k - r_{k-1}) * expit((t - t_k) / w_k)."""
    r = np.full_like(t, curve["r0"], dtype=float)
    prev = curve["r0"]
    for step in curve.get("steps", []):
        r += (step["r"] - prev) * special.expit((t - step["t"]) / step["w"])
        prev = step["r"]
    return r


def log_incidence(t, curve):
    r = growth_rate(t, curve)
    return np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])


# ---------------------------------------------------------------- simulation
def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    T, n = spec["T"], spec["n"]
    t = np.linspace(0.0, T + 1.0, GRID)
    lh = log_incidence(t, spec["curve"])
    dens = np.exp(lh - lh.max())
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (dens[1:] + dens[:-1]) * np.diff(t))])
    cdf /= cdf[-1]
    inc = family(spec["incubation"])
    e_all, o_all = [], []
    have = 0
    while have < n:
        m = 4 * (n - have) + 2000
        e = np.interp(rng.random(m), cdf, t)
        onset = np.floor(e + inc.rvs(rng, m)).astype(np.int64)
        keep = onset <= T                                  # right truncation at the study end
        e_all.append(e[keep])
        o_all.append(onset[keep])
        have += int(keep.sum())
    e = np.concatenate(e_all)[:n]                          # a uniformly random sample of the
    onset = np.concatenate(o_all)[:n]                      # cases with onset day <= T
    probs = np.asarray(spec["window_width_probs"], float)
    width = rng.choice(np.arange(1, len(probs) + 1), size=n, p=probs / probs.sum())
    shift = np.floor(rng.random(n) * width).astype(np.int64)
    start = np.floor(e).astype(np.int64) - shift
    end = start + width - 1
    start = np.maximum(start, 0)
    end = np.minimum(end, onset)
    order = np.lexsort((start, onset))                     # line list ordered by onset day
    return start[order], end[order], onset[order], e[order]


def write_dataset(dirpath, spec, seed, prefix=""):
    dirpath.mkdir(parents=True, exist_ok=True)
    start, end, onset, _ = simulate(spec, seed)
    lines = ["case_id,exposure_start,exposure_end,onset"]
    lines += [f"{i + 1},{a},{b},{c}" for i, (a, b, c) in enumerate(zip(start, end, onset))]
    with open(dirpath / f"{prefix}cases.csv", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(dirpath / f"{prefix}study.json", "w", newline="\n") as fh:
        fh.write(json.dumps({"study_end_day": spec["T"]}, indent=1) + "\n")
    return len(onset)


def truth(spec):
    return {"median": round(true_quantile(spec["incubation"], 0.5), 6),
            "q95": round(true_quantile(spec["incubation"], 0.95), 6)}


# ---------------------------------------------------------------- dataset specifications
def W(*p):
    return list(p)


MIXED = W(10, 8, 8, 8, 8, 7, 7, 6, 5, 5, 4, 4, 3, 3)                      # 1-14 days
WIDE = W(3, 4, 5, 6, 7, 7, 7, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2)    # 1-21 days
SHORT = W(14, 12, 11, 10, 9, 8, 7, 6, 5, 4)                                 # 1-10 days
MIXED_H = W(3, 4, 8, 9, 9, 9, 8, 8, 7, 6, 5, 4, 3, 3)                       # 1-14 days, few 1-2 day
WIDE_H = W(1, 2, 4, 6, 7, 7, 7, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2)   # 1-21 days, few 1-2 day

SPECS = {
    # ---- development line lists (shipped to the agent, no truth shipped)
    "outbreak_1": dict(seed=382876101, n=1500, T=48, window_width_probs=MIXED,
                       curve=dict(r0=0.06, steps=[dict(t=32.0, r=0.22, w=3.0)]),
                       incubation=dict(kind="weibull", params=dict(shape=2.4, scale=6.3))),
    "outbreak_2": dict(seed=382876102, n=1900, T=58, window_width_probs=WIDE,
                       curve=dict(r0=0.26, steps=[dict(t=34.0, r=-0.10, w=3.0)]),
                       incubation=dict(kind="lognormal_mixture",
                                       params=dict(components=[(0.88, 4.2, 0.33), (0.12, 9.0, 0.28)]))),
    "outbreak_3": dict(seed=382876103, n=1200, T=50, window_width_probs=SHORT,
                       curve=dict(r0=0.12),
                       incubation=dict(kind="gamma", params=dict(shape=4.5, scale=1.15))),
    # ---- hidden line lists (verifier only)
    "hidden_1": dict(seed=382876201, n=4000, T=52, window_width_probs=MIXED_H,
                     curve=dict(r0=0.05, steps=[dict(t=33.0, r=0.20, w=3.0)]),
                     incubation=dict(kind="lognormal_mixture",
                                     params=dict(components=[(0.82, 4.3, 0.30), (0.18, 9.5, 0.25)]))),
    "hidden_2": dict(seed=382876202, n=3500, T=55, window_width_probs=WIDE_H,
                     curve=dict(r0=0.25, steps=[dict(t=37.0, r=-0.12, w=3.0)]),
                     incubation=dict(kind="weibull", params=dict(shape=2.2, scale=6.2))),
    "hidden_3": dict(seed=382876203, n=3000, T=52, window_width_probs=MIXED_H,
                     curve=dict(r0=0.16, steps=[dict(t=30.0, r=0.08, w=4.0)]),
                     incubation=dict(kind="gengamma", params=dict(a=2.2, c=1.6, scale=3.1))),
    "hidden_4": dict(seed=382876204, n=4500, T=50, window_width_probs=MIXED_H,
                     curve=dict(r0=0.12),
                     incubation=dict(kind="loglogistic", params=dict(median=5.6, shape=5.0))),
    "hidden_5": dict(seed=382876205, n=3500, T=58, window_width_probs=WIDE_H,
                     curve=dict(r0=0.22, steps=[dict(t=33.0, r=-0.08, w=3.0)]),
                     incubation=dict(kind="gamma_mixture",
                                     params=dict(components=[(0.8, 6.0, 0.75), (0.2, 7.0, 1.6)]))),
    "hidden_6": dict(seed=382876206, n=3000, T=50, window_width_probs=MIXED_H,
                     curve=dict(r0=0.08, steps=[dict(t=30.0, r=0.25, w=2.5), dict(t=42.0, r=0.12, w=2.5)]),
                     incubation=dict(kind="lognormal", params=dict(median=5.6, sigma=0.36))),
}
DEV = [k for k in SPECS if k.startswith("outbreak_")]
HIDDEN = [k for k in SPECS if k.startswith("hidden_")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--spec")
    ap.add_argument("--seed", type=int)
    ap.add_argument("--replicate-dir")
    a = ap.parse_args()
    out = Path(a.out_dir)
    if a.spec:                                            # one calibration replicate
        d = Path(a.replicate_dir)
        write_dataset(d, SPECS[a.spec], a.seed)
        print(json.dumps(truth(SPECS[a.spec])))
        return
    gt, dev_truth = {}, {}
    for name in DEV:
        n = write_dataset(out / "dev" / name, SPECS[name], SPECS[name]["seed"])
        dev_truth[name] = truth(SPECS[name]) | {"n_cases": n}
    for name in HIDDEN:
        n = write_dataset(out / "hidden" / name, SPECS[name], SPECS[name]["seed"], prefix="hidden_")
        gt[name] = truth(SPECS[name])
    with open(out / "hidden" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(gt, indent=1, sort_keys=True) + "\n")
    with open(out / "dev_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(dev_truth, indent=1, sort_keys=True) + "\n")
    print(json.dumps(gt, indent=1))


if __name__ == "__main__":
    sys.exit(main())
