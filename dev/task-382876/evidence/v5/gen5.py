"""Generator for incubation-period-truncated-linelist (task #382876), traveller design (v3).

Writes the three development line lists and the six hidden line lists with their ground truth.

    python3 generate_data.py <out_dir>       # writes <out_dir>/dev/..., <out_dir>/hidden/..., truth

Each line list holds the cases exported from one outbreak city X:
  * visitors arrive in X on day a at a daily arrival rate A(a) that changes over time (log A has a
    growth rate made of logistic steps) and stay W days, W drawn from the dataset's stay-length
    distribution independently of everything else; the stay covers days a .. a + W - 1;
  * departures stop after day TB (a travel ban): a visitor whose stay would end after TB is never
    exported, whatever happens to them;
  * while in X a visitor is infected at rate lam(t) * kappa(day), where lam is the city's force of
    infection (log lam has a growth rate made of logistic steps) and kappa is a relative risk that
    depends only on the day's position in the visit (arrival day, second day, ..., day before
    departure, departure day; the dataset's "exposure" factors, 1 elsewhere), the same for all
    visitors; the risk is small, so the probability of infection is proportional to the integral
    of lam * kappa over the stay, and the infection time has density proportional to lam * kappa;
  * every infected visitor has an incubation period drawn independently from the dataset's
    incubation distribution (a closed-form family conditioned on at most 21 days, so its quantiles
    are known exactly); onset day = floor(infection time + incubation period);
  * an infected visitor is listed if the onset day is <= T (the study end); the onset may fall
    before or after the departure.
The file holds arrival day, departure day and onset day. Ground truth = the exact median and 95th
percentile of the incubation distribution (not of the sample, not of any estimate).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

GRID = 400_001          # infection-time grid for inverse-CDF sampling (step < 2e-4 day)
MAX_INCUBATION = 21.0   # every incubation distribution is conditioned on (0, 21] days
BATCH = 200_000         # candidate visitors simulated per batch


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
        return _Single(_lognormal(p["median"], p["sigma"]))
    if kind == "gamma":
        return _Single(stats.gamma(a=p["shape"], scale=p["scale"]))
    if kind == "weibull":
        return _Single(stats.weibull_min(c=p["shape"], scale=p["scale"]))
    if kind == "loglogistic":
        return _Single(stats.fisk(c=p["shape"], scale=p["median"]))
    if kind == "gengamma":
        return _Single(stats.gengamma(a=p["a"], c=p["c"], scale=p["scale"]))
    if kind == "lognormal_mixture":
        return _Mixture([(w, _lognormal(m, s)) for w, m, s in p["components"]])
    if kind == "gamma_mixture":
        return _Mixture([(w, stats.gamma(a=k, scale=th)) for w, k, th in p["components"]])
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


# ---------------------------------------------------------------- city epidemic and travel
def growth_rate(t, curve):
    """r(t) = r0 + sum_k (r_k - r_{k-1}) * expit((t - t_k) / w_k)."""
    t = np.asarray(t, float)
    r = np.full_like(t, curve["r0"])
    prev = curve["r0"]
    for step in curve.get("steps", []):
        r += (step["r"] - prev) * special.expit((t - step["t"]) / step["w"])
        prev = step["r"]
    return r


def log_curve(t, curve):
    r = growth_rate(t, curve)
    return np.concatenate([[0.0], np.cumsum(0.5 * (r[1:] + r[:-1]) * np.diff(t))])


def _profile(knots, k):
    """Piecewise-linear log relative risk through (day, factor) knots, flat beyond the last knot."""
    days = [float(d) for d, _ in knots]
    logs = [np.log(c) for _, c in knots]
    return np.exp(np.interp(np.asarray(k, float), days, logs))


def exposure_factor(spec, since_arrival, to_departure):
    """Relative risk of a day by its position in the visit, the product of
      * day factors for the first days counted from arrival ("arrival", index 0 = arrival day) and
        the last days counted back from departure ("departure", index 0 = departure day), 1 elsewhere;
      * smooth profiles over the whole visit ("since": log-linear through (days since arrival,
        factor) knots; "until": the same in days until departure), 1 if absent.
    A day can get several (short stays)."""
    ex = spec["exposure"]
    f = np.ones(np.broadcast(since_arrival, to_departure).shape)
    for i, c in enumerate(ex.get("arrival", [])):
        f = f * np.where(since_arrival == i, c, 1.0)
    for i, c in enumerate(ex.get("departure", [])):
        f = f * np.where(to_departure == i, c, 1.0)
    if ex.get("since"):
        f = f * _profile(ex["since"], since_arrival)
    if ex.get("until"):
        f = f * _profile(ex["until"], to_departure)
    return f


MAX_STAY = 21


def position_factors(spec):
    """Relative risk of every (day since arrival, day until departure) position of every possible
    stay (1-21 days)."""
    i, j = np.meshgrid(np.arange(MAX_STAY), np.arange(MAX_STAY), indexing="ij")
    ok = i + j <= MAX_STAY - 1
    return exposure_factor(spec, i[ok], j[ok])


def max_factor(spec):
    return float(position_factors(spec).max())


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    T, TB, n = spec["T"], spec["TB"], spec["n"]
    t = np.linspace(0.0, TB + 1.0, GRID)                   # infection only while in X (<= day TB)
    ll = log_curve(t, spec["force"])
    lam = np.exp(ll - ll.max())
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(t))])
    scale = 1.0 / (cum[-1] * max_factor(spec))             # small-risk constant: p(infected) <= 1
    days = np.arange(TB + 1, dtype=float)
    arr = np.exp(log_curve(days, spec["arrivals"]))
    arr /= arr.sum()
    stay_p = np.asarray(spec["stay_probs"], float)
    stay_p /= stay_p.sum()
    inc = family(spec["incubation"])
    out, have = [], 0
    while have < n:
        a = rng.choice(TB + 1, size=BATCH, p=arr)
        b = a + rng.choice(np.arange(1, len(stay_p) + 1), size=BATCH, p=stay_p) - 1
        ok = b <= TB                                       # departures stop after day TB
        a, b = a[ok], b[ok]
        day = a[:, None] + np.arange(len(stay_p))[None, :]
        inside = day <= b[:, None]
        dlo = np.interp(day.astype(float), t, cum)
        dmass = np.interp(day + 1.0, t, cum) - dlo          # lam integrated over each day of the stay
        w = np.where(inside, dmass * exposure_factor(spec, day - a[:, None], b[:, None] - day), 0.0)
        mass = w.sum(axis=1)
        infected = rng.random(len(a)) < mass * scale
        a, b, w, dlo, dmass, mass = a[infected], b[infected], w[infected], dlo[infected], dmass[infected], mass[infected]
        k = (np.cumsum(w, axis=1) < (rng.random(len(a)) * mass)[:, None]).sum(axis=1)   # day of infection
        rows = np.arange(len(a))
        e = np.interp(dlo[rows, k] + rng.random(len(a)) * dmass[rows, k], cum, t)    # lam within that day
        onset = np.floor(e + inc.rvs(rng, len(e))).astype(np.int64)
        keep = onset <= T                                  # right truncation at the study end
        out.append((a[keep], b[keep], onset[keep]))
        have += int(keep.sum())
    a, b, onset = (np.concatenate([o[k] for o in out])[:n].astype(np.int64) for k in range(3))
    order = np.lexsort((a, onset))                         # line list ordered by onset day
    return a[order], b[order], onset[order]


def write_dataset(dirpath, spec, seed, prefix=""):
    dirpath.mkdir(parents=True, exist_ok=True)
    a, b, onset = simulate(spec, seed)
    lines = ["case_id,arrival,departure,onset"]
    lines += [f"{i + 1},{x},{y},{z}" for i, (x, y, z) in enumerate(zip(a, b, onset))]
    with open(dirpath / f"{prefix}cases.csv", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(dirpath / f"{prefix}study.json", "w", newline="\n") as fh:
        fh.write(json.dumps({"study_end_day": spec["T"], "last_departure_day": spec["TB"]}, indent=1) + "\n")
    return len(onset)


def truth(spec):
    return {"median": round(true_quantile(spec["incubation"], 0.5), 6),
            "q95": round(true_quantile(spec["incubation"], 0.95), 6)}


# ---------------------------------------------------------------- dataset specifications
def S(*p):
    return list(p)


LONG = S(2, 3, 5, 7, 8, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2)    # stays 1-21 days
MID = S(2, 4, 8, 10, 11, 11, 10, 9, 8, 7, 6, 5, 4, 3)                      # stays 1-14 days

SPECS = {
    # ---- development line lists (shipped to the agent, no truth shipped)
    "outbreak_1": dict(seed=382876301, n=1500, T=50, TB=40, stay_probs=LONG,
                       force=dict(r0=0.22),
                       arrivals=dict(r0=0.0, steps=[dict(t=26.0, r=-0.15, w=3.0)]),
                       exposure=dict(departure=[6.0]),
                       incubation=dict(kind="weibull", params=dict(shape=2.4, scale=6.3))),
    "outbreak_2": dict(seed=382876302, n=1900, T=54, TB=42, stay_probs=MID,
                       force=dict(r0=0.28, steps=[dict(t=30.0, r=0.08, w=3.0)]),
                       arrivals=dict(r0=0.0, steps=[dict(t=18.0, r=0.10, w=3.0)]),
                       exposure=dict(arrival=[4.0]),
                       incubation=dict(kind="lognormal_mixture",
                                       params=dict(components=[(0.88, 4.2, 0.33), (0.12, 9.0, 0.28)]))),
    "outbreak_3": dict(seed=382876303, n=1200, T=48, TB=38, stay_probs=LONG,
                       force=dict(r0=0.15),
                       arrivals=dict(r0=0.0),
                       exposure=dict(arrival=[3.0], departure=[3.0]),
                       incubation=dict(kind="gamma", params=dict(shape=4.5, scale=1.15))),
    # ---- hidden line lists (verifier only)
    "hidden_1": dict(seed=382876401, n=12000, T=52, TB=41, stay_probs=LONG,
                     force=dict(r0=0.25, steps=[dict(t=32.0, r=0.05, w=3.0)]),
                     arrivals=dict(r0=0.0, steps=[dict(t=26.0, r=-0.15, w=3.0)]),
                     exposure=dict(departure=[8.0]),
                     incubation=dict(kind="lognormal_mixture",
                                     params=dict(components=[(0.82, 4.3, 0.30), (0.18, 9.5, 0.25)]))),
    "hidden_2": dict(seed=382876402, n=12000, T=55, TB=43, stay_probs=LONG,
                     force=dict(r0=0.18),
                     arrivals=dict(r0=0.0, steps=[dict(t=20.0, r=0.12, w=3.0), dict(t=34.0, r=-0.20, w=3.0)]),
                     exposure=dict(arrival=[0.4], departure=[6.0]),
                     incubation=dict(kind="weibull", params=dict(shape=2.2, scale=6.2))),
    "hidden_3": dict(seed=382876403, n=10000, T=52, TB=40, stay_probs=LONG,
                     force=dict(r0=0.30, steps=[dict(t=28.0, r=0.10, w=3.0)]),
                     arrivals=dict(r0=0.0),
                     exposure=dict(arrival=[3.0], departure=[3.0]),
                     incubation=dict(kind="gengamma", params=dict(a=2.2, c=1.6, scale=3.1))),
    "hidden_4": dict(seed=382876404, n=12000, T=50, TB=40, stay_probs=LONG,
                     force=dict(r0=0.20),
                     arrivals=dict(r0=0.0, steps=[dict(t=24.0, r=-0.12, w=3.0)]),
                     exposure=dict(arrival=[0.5], departure=[6.0]),
                     incubation=dict(kind="loglogistic", params=dict(median=5.6, shape=5.0))),
    "hidden_5": dict(seed=382876405, n=10000, T=58, TB=44, stay_probs=LONG,
                     force=dict(r0=0.22, steps=[dict(t=33.0, r=-0.05, w=3.0)]),
                     arrivals=dict(r0=0.0, steps=[dict(t=15.0, r=0.08, w=3.0)]),
                     exposure=dict(arrival=[2.5], departure=[2.0]),
                     incubation=dict(kind="gamma_mixture",
                                     params=dict(components=[(0.8, 6.0, 0.75), (0.2, 7.0, 1.6)]))),
    "hidden_6": dict(seed=382876406, n=10000, T=50, TB=40, stay_probs=LONG,
                     force=dict(r0=0.12, steps=[dict(t=26.0, r=0.28, w=2.5)]),
                     arrivals=dict(r0=0.0, steps=[dict(t=28.0, r=-0.20, w=3.0)]),
                     exposure=dict(),
                     incubation=dict(kind="lognormal", params=dict(median=5.6, sigma=0.36))),
}
DEV = [k for k in SPECS if k.startswith("outbreak_")]
HIDDEN = [k for k in SPECS if k.startswith("hidden_")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    out = Path(ap.parse_args().out_dir)
    gt, dev_truth = {}, {}
    for name in DEV:
        n = write_dataset(out / "dev" / name, SPECS[name], SPECS[name]["seed"])
        dev_truth[name] = truth(SPECS[name]) | {"n_cases": n}
    for name in HIDDEN:
        write_dataset(out / "hidden" / name, SPECS[name], SPECS[name]["seed"], prefix="hidden_")
        gt[name] = truth(SPECS[name])
    with open(out / "hidden" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(gt, indent=1, sort_keys=True) + "\n")
    with open(out / "dev_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(dev_truth, indent=1, sort_keys=True) + "\n")
    print(json.dumps(gt, indent=1))


if __name__ == "__main__":
    sys.exit(main())
