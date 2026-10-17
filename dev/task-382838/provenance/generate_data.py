"""Generator for spoilage-latency-truncated-reports (task #382838).

Writes the three development report files and the six hidden report files with their ground truth.

    python3 generate_data.py <out_dir>       # writes <out_dir>/dev/..., <out_dir>/hidden/..., truth

Each dataset holds the spoilage reports traced back to one contaminated cold store:
  * product lots enter the store on intake day a at a daily intake rate A(a) that changes over time
    (log A has a growth rate made of logistic steps) and stay W days, W drawn from the dataset's
    dwell-time distribution independently of everything else; the stay covers days a .. a + W - 1;
  * dispatch stops after day TB (a recall order): a lot whose stay would end after TB is destroyed
    in the store and never reported, whatever happens to it;
  * while in the store a lot is contaminated at rate lam(t) * kappa(day), where lam is the store's
    contamination intensity (log lam has a growth rate made of logistic steps) and kappa is a
    relative risk that depends only on the day's position in the stay (intake day, second day, ...,
    day before dispatch, dispatch day; the dataset's "exposure" factors, 1 elsewhere), the same for
    all lots; the risk is small, so the probability of contamination is proportional to the integral
    of lam * kappa over the stay, and the contamination time has density proportional to
    lam * kappa;
  * every contaminated lot has a latent period drawn independently from the dataset's latency
    distribution (a closed-form family conditioned on at most 21 days, so its quantiles are known
    exactly); spoilage day = floor(contamination time + latent period);
  * a contaminated lot is reported if the spoilage day is <= T (the data cutoff); spoilage may fall
    before or after the dispatch.
The file holds intake day, dispatch day and spoilage day. Ground truth = the exact median and 95th
percentile of the latency distribution (not of the sample, not of any estimate).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

GRID = 400_001          # contamination-time grid for inverse-CDF sampling (step < 2e-4 day)
MAX_LATENCY = 21.0   # every latency distribution is conditioned on (0, 21] days
BATCH = 200_000         # candidate lots simulated per batch


# ---------------------------------------------------------------- latency distributions
def _lognormal(med, sig):
    return stats.lognorm(s=sig, scale=med)


def family(spec):
    """The spec's latency distribution conditioned on (0, MAX_LATENCY]: .cdf(x), .rvs(rng, n)."""
    return _Conditioned(_base_family(spec), MAX_LATENCY)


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
    return float(optimize.brentq(lambda s: f.cdf(s) - q, 1e-9, MAX_LATENCY, xtol=1e-12, rtol=1e-14))


# ---------------------------------------------------------------- store contamination and stays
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


def exposure_factor(spec, since_intake, to_dispatch):
    """Relative risk of a day by its position in the stay: factors for the first days counted
    from intake (index 0 = intake day) and the last days counted back from dispatch (index 0 =
    dispatch day); 1 elsewhere. A day can get both (short stays)."""
    f = np.ones(np.broadcast(since_intake, to_dispatch).shape)
    for i, c in enumerate(spec["exposure"].get("intake", [])):
        f = f * np.where(since_intake == i, c, 1.0)
    for i, c in enumerate(spec["exposure"].get("dispatch", [])):
        f = f * np.where(to_dispatch == i, c, 1.0)
    return f


def max_factor(spec):
    ex = spec["exposure"]
    return max(ex.get("intake", [1.0]) + [1.0]) * max(ex.get("dispatch", [1.0]) + [1.0])


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    T, TB, n = spec["T"], spec["TB"], spec["n"]
    t = np.linspace(0.0, TB + 1.0, GRID)                   # contamination only in the store (<= day TB)
    ll = log_curve(t, spec["force"])
    lam = np.exp(ll - ll.max())
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(t))])
    scale = 1.0 / (cum[-1] * max_factor(spec))             # small-risk constant: p(contaminated) <= 1
    days = np.arange(TB + 1, dtype=float)
    arr = np.exp(log_curve(days, spec["intakes"]))
    arr /= arr.sum()
    stay_p = np.asarray(spec["stay_probs"], float)
    stay_p /= stay_p.sum()
    inc = family(spec["latency"])
    out, have = [], 0
    while have < n:
        a = rng.choice(TB + 1, size=BATCH, p=arr)
        b = a + rng.choice(np.arange(1, len(stay_p) + 1), size=BATCH, p=stay_p) - 1
        ok = b <= TB                                       # dispatch stops after day TB
        a, b = a[ok], b[ok]
        day = a[:, None] + np.arange(len(stay_p))[None, :]
        inside = day <= b[:, None]
        dlo = np.interp(day.astype(float), t, cum)
        dmass = np.interp(day + 1.0, t, cum) - dlo          # lam integrated over each day of the stay
        w = np.where(inside, dmass * exposure_factor(spec, day - a[:, None], b[:, None] - day), 0.0)
        mass = w.sum(axis=1)
        contaminated = rng.random(len(a)) < mass * scale
        a, b, w, dlo, dmass, mass = a[contaminated], b[contaminated], w[contaminated], dlo[contaminated], dmass[contaminated], mass[contaminated]
        k = (np.cumsum(w, axis=1) < (rng.random(len(a)) * mass)[:, None]).sum(axis=1)   # day of contamination
        rows = np.arange(len(a))
        e = np.interp(dlo[rows, k] + rng.random(len(a)) * dmass[rows, k], cum, t)    # lam within that day
        spoil = np.floor(e + inc.rvs(rng, len(e))).astype(np.int64)
        keep = spoil <= T                                  # right truncation at the data cutoff
        out.append((a[keep], b[keep], spoil[keep]))
        have += int(keep.sum())
    a, b, spoil = (np.concatenate([o[k] for o in out])[:n].astype(np.int64) for k in range(3))
    order = np.lexsort((a, spoil))                         # reports ordered by spoilage day
    return a[order], b[order], spoil[order]


def write_dataset(dirpath, spec, seed, prefix=""):
    dirpath.mkdir(parents=True, exist_ok=True)
    a, b, spoil = simulate(spec, seed)
    lines = ["report_id,intake,dispatch,spoilage"]
    lines += [f"{i + 1},{x},{y},{z}" for i, (x, y, z) in enumerate(zip(a, b, spoil))]
    with open(dirpath / f"{prefix}reports.csv", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(dirpath / f"{prefix}store.json", "w", newline="\n") as fh:
        fh.write(json.dumps({"data_cutoff_day": spec["T"], "last_dispatch_day": spec["TB"]}, indent=1) + "\n")
    return len(spoil)


def truth(spec):
    return {"median": round(true_quantile(spec["latency"], 0.5), 6),
            "q95": round(true_quantile(spec["latency"], 0.95), 6)}


# ---------------------------------------------------------------- dataset specifications
def S(*p):
    return list(p)


LONG = S(2, 3, 5, 7, 8, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2)    # stays 1-21 days
MID = S(2, 4, 8, 10, 11, 11, 10, 9, 8, 7, 6, 5, 4, 3)                      # stays 1-14 days

SPECS = {
    # ---- development report files (shipped to the agent, no truth shipped)
    "store_1": dict(seed=382838301, n=1500, T=51, TB=41, stay_probs=LONG,
                    force=dict(r0=0.20),
                    intakes=dict(r0=0.0, steps=[dict(t=25.0, r=-0.14, w=3.0)]),
                    exposure=dict(intake=[5.0]),
                    latency=dict(kind="gamma", params=dict(shape=5.0, scale=1.1))),
    "store_2": dict(seed=382838302, n=1800, T=53, TB=42, stay_probs=MID,
                    force=dict(r0=0.26, steps=[dict(t=29.0, r=0.07, w=3.0)]),
                    intakes=dict(r0=0.0, steps=[dict(t=17.0, r=0.10, w=3.0)]),
                    exposure=dict(dispatch=[4.0]),
                    latency=dict(kind="lognormal_mixture",
                                    params=dict(components=[(0.85, 4.6, 0.30), (0.15, 9.5, 0.25)]))),
    "store_3": dict(seed=382838303, n=1300, T=49, TB=39, stay_probs=LONG,
                    force=dict(r0=0.16),
                    intakes=dict(r0=0.0),
                    exposure=dict(intake=[2.5], dispatch=[3.5]),
                    latency=dict(kind="weibull", params=dict(shape=2.6, scale=6.0))),
    # ---- hidden report files (verifier only)
    "hidden_1": dict(seed=382838401, n=12000, T=53, TB=42, stay_probs=LONG,
                     force=dict(r0=0.24, steps=[dict(t=31.0, r=0.06, w=3.0)]),
                     intakes=dict(r0=0.0, steps=[dict(t=25.0, r=-0.14, w=3.0)]),
                     exposure=dict(intake=[7.0]),
                     latency=dict(kind="lognormal_mixture",
                                  params=dict(components=[(0.84, 4.6, 0.30), (0.16, 9.2, 0.26)]))),
    "hidden_2": dict(seed=382838402, n=12000, T=56, TB=44, stay_probs=LONG,
                     force=dict(r0=0.19),
                     intakes=dict(r0=0.0, steps=[dict(t=19.0, r=0.10, w=3.0), dict(t=35.0, r=-0.18, w=3.0)]),
                     exposure=dict(intake=[5.0], dispatch=[0.45]),
                     latency=dict(kind="loglogistic", params=dict(median=5.3, shape=4.5))),
    "hidden_3": dict(seed=382838403, n=10000, T=51, TB=40, stay_probs=LONG,
                     force=dict(r0=0.29, steps=[dict(t=27.0, r=0.09, w=3.0)]),
                     intakes=dict(r0=0.0),
                     exposure=dict(intake=[2.0], dispatch=[4.0]),
                     latency=dict(kind="lognormal_mixture",
                                     params=dict(components=[(0.85, 4.4, 0.28), (0.15, 8.8, 0.28)]))),
    "hidden_4": dict(seed=382838404, n=12000, T=50, TB=40, stay_probs=LONG,
                     force=dict(r0=0.21),
                     intakes=dict(r0=0.0, steps=[dict(t=23.0, r=-0.12, w=3.0)]),
                     exposure=dict(dispatch=[7.0]),
                     latency=dict(kind="weibull", params=dict(shape=2.3, scale=6.4))),
    "hidden_5": dict(seed=382838405, n=10000, T=57, TB=43, stay_probs=LONG,
                     force=dict(r0=0.23, steps=[dict(t=32.0, r=-0.04, w=3.0)]),
                     intakes=dict(r0=0.0, steps=[dict(t=16.0, r=0.09, w=3.0)]),
                     exposure=dict(intake=[0.5], dispatch=[5.0]),
                     latency=dict(kind="gengamma", params=dict(a=2.0, c=1.7, scale=3.3))),
    "hidden_6": dict(seed=382838406, n=10000, T=50, TB=40, stay_probs=LONG,
                     force=dict(r0=0.13, steps=[dict(t=27.0, r=0.27, w=2.5)]),
                     intakes=dict(r0=0.0, steps=[dict(t=27.0, r=-0.20, w=3.0)]),
                     exposure=dict(),
                     latency=dict(kind="lognormal", params=dict(median=5.4, sigma=0.38))),
}
DEV = [k for k in SPECS if k.startswith("store_")]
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
