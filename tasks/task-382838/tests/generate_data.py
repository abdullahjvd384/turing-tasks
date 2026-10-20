"""Generator for spoilage-latency-two-route-window (task #382838, v5).

Writes the three development report files and the six hidden report files with their ground truth.

    python3 generate_data.py <out_dir>       # writes <out_dir>/dev/..., <out_dir>/hidden/..., truth

Each dataset holds the spoilage reports traced back to one contaminated cold store:
  * lots are taken in on day a at a daily intake rate A(a) that changes over time (log A has a growth
    rate made of logistic steps) and stay W days, W drawn from the dataset's stay-length distribution
    independently of everything else; the stay covers days a .. a + W - 1;
  * dispatches stop after day TB (recall order): a lot whose stay would end after TB is destroyed on site
    and never reported, whatever happens to it;
  * while in the store a lot is contaminated at rate lam(t) * kappa(day), where lam is the store's
    contamination intensity (log lam has a growth rate made of logistic steps) and kappa is a relative
    risk that may differ from 1 only on the intake day and the dispatch day (the dataset's "exposure"
    factors; on a one-day stay both apply), the same for all lots; the risk is small, so the probability
    of contamination is proportional to the integral of lam * kappa over the stay, and the contamination
    time has density proportional to lam * kappa;
  * every contaminated lot has a latent period drawn independently from the dataset's latency
    distribution (a closed-form family conditioned on at most 21 days, so its quantiles are known
    exactly); spoilage day = floor(contamination time + latent period);
  * a report is filed K whole days after the spoilage day, K in 0..14 drawn independently from the
    distribution of the lot's reporting route: store staff if spoilage began on or before the dispatch
    day (delay_probs), the customer otherwise (customer_delay_probs);
  * a lot appears in the report file only if its report day lies in the reporting window [S, T]
    (S = first_report_day, T = data_cutoff_day).
The file holds intake day, dispatch day, spoilage day and report day. Ground truth = the exact median and
95th percentile of the latency distribution (not of the sample, not of any estimate).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

GRID = 400_001          # contamination-time grid for inverse-CDF sampling (step < 2e-4 day)
MAX_LATENCY = 21.0   # every latency distribution is conditioned on (0, 21] days
MAX_DELAY = 14       # report delays are whole days in 0..14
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


# ---------------------------------------------------------------- store attack and stays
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
    from connection (index 0 = intake day) and the last days counted back from dispatch
    (index 0 = dispatch day); 1 elsewhere. A day can get both (short stays)."""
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
    t = np.linspace(0.0, TB + 1.0, GRID)                   # contamination only while in the store (<= day TB)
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
    delay_p = np.asarray(spec["delay_probs"], float)
    delay_p /= delay_p.sum()
    owner_p = np.asarray(spec["customer_delay_probs"], float)
    owner_p /= owner_p.sum()
    out, have = [], 0
    while have < n:
        a = rng.choice(TB + 1, size=BATCH, p=arr)
        b = a + rng.choice(np.arange(1, len(stay_p) + 1), size=BATCH, p=stay_p) - 1
        ok = b <= TB                                       # dispatches stop after day TB (recall)
        a, b = a[ok], b[ok]
        day = a[:, None] + np.arange(len(stay_p))[None, :]
        inside = day <= b[:, None]
        h0, h1 = spec["washdown"]                          # contamination only during the daily washdown
        dlo = np.interp(day + h0 / 24.0, t, cum)
        dmass = np.interp(day + h1 / 24.0, t, cum) - dlo    # lam integrated over each day's washdown window
        w = np.where(inside, dmass * exposure_factor(spec, day - a[:, None], b[:, None] - day), 0.0)
        mass = w.sum(axis=1)
        contaminated = rng.random(len(a)) < mass * scale
        a, b, w, dlo, dmass, mass = a[contaminated], b[contaminated], w[contaminated], dlo[contaminated], dmass[contaminated], mass[contaminated]
        k = (np.cumsum(w, axis=1) < (rng.random(len(a)) * mass)[:, None]).sum(axis=1)   # day of contamination
        rows = np.arange(len(a))
        e = np.interp(dlo[rows, k] + rng.random(len(a)) * dmass[rows, k], cum, t)    # lam within that window
        act = np.floor(e + inc.rvs(rng, len(e))).astype(np.int64)
        k_mon = rng.choice(MAX_DELAY + 1, size=len(act), p=delay_p)        # staff route
        k_own = rng.choice(MAX_DELAY + 1, size=len(act), p=owner_p)        # customer route
        tick = act + np.where(act <= b, k_mon, k_own)       # report filed K days after spoilage
        keep = (tick >= spec["S"]) & (tick <= T)            # reporting window [S, T] on the report day
        out.append((a[keep], b[keep], act[keep], tick[keep]))
        have += int(keep.sum())
    a, b, act, tick = (np.concatenate([o[k] for o in out])[:n].astype(np.int64) for k in range(4))
    order = np.lexsort((a, act, tick))                     # export ordered by report day
    return a[order], b[order], act[order], tick[order]


def write_dataset(dirpath, spec, seed, prefix=""):
    dirpath.mkdir(parents=True, exist_ok=True)
    a, b, act, tick = simulate(spec, seed)
    lines = ["report_id,intake,dispatch,spoilage,report"]
    lines += [f"{i + 1},{x},{y},{z},{q}" for i, (x, y, z, q) in enumerate(zip(a, b, act, tick))]
    with open(dirpath / f"{prefix}reports.csv", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(dirpath / f"{prefix}store.json", "w", newline="\n") as fh:
        fh.write(json.dumps({"first_report_day": spec["S"], "data_cutoff_day": spec["T"], "last_dispatch_day": spec["TB"],
                             "washdown_start_hour": spec["washdown"][0], "washdown_end_hour": spec["washdown"][1]},
                            indent=1) + "\n")
    return len(act)


def truth(spec):
    return {"median": round(true_quantile(spec["latency"], 0.5), 6),
            "q95": round(true_quantile(spec["latency"], 0.95), 6)}


# ---------------------------------------------------------------- dataset specifications
def S(*p):
    return list(p)


LONG = S(2, 3, 5, 7, 8, 8, 8, 7, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 2, 2, 2)    # stays 1-21 days
MID = S(2, 4, 8, 10, 11, 11, 10, 9, 8, 7, 6, 5, 4, 3)                      # stays 1-14 days
SHORT = S(12, 8, 7, 7, 7, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 2, 2, 2, 2, 1)   # stays 1-21 days, many short ones
SHORTER = S(18, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4, 3, 3, 3, 3, 2, 2, 2, 2, 1, 1)  # stays 1-21 days, more one-day stays

# report-delay distributions on 0..14 days (weights, normalised in simulate)
FAST = S(*[0.55 ** k for k in range(15)])                                   # mostly the same or next day
SLOW = S(*[(k + 1) ** 2 * 0.62 ** k for k in range(15)])                    # mode near 3 days, tail to 14
WEEKLY = S(5, 6, 4, 2, 1, 1, 1, 4, 6, 5, 2, 1, 1, 1, 1)                   # same-week or next-week batches
FLAT10 = S(*([1] * 11 + [0.2] * 4))                                        # anywhere in 0..10, rarely later
LATE = S(*[(0.2 if k < 3 else 1.0) * 0.85 ** abs(k - 6) for k in range(15)])  # mode at 6 days
QUICK = S(1, 0.55, 0.3, 0.17, 0.09, 0.05, 0.03, 0.015, 0.01, 0.005, 0.003, 0.002, 0.001, 0.001, 0.001)  # mostly 0-2 days
MIXED = S(*[0.6 ** k + 0.15 * 0.9 ** abs(k - 10) for k in range(15)])      # fast batch plus a slow one
OWNER8 = S(*([0.03] * 3 + [float(np.exp(-0.5 * ((k - 8) / 2.5) ** 2)) for k in range(3, 15)]))   # mode 8 days
OWNER10 = S(*([0.02] * 4 + [float(np.exp(-0.5 * ((k - 10) / 2.0) ** 2)) for k in range(4, 15)]))  # mode 10 days
# delay_probs: store-staff route (spoilage on or before the dispatch day); customer_delay_probs: customer route

SPECS = {
    # ---- development report files (shipped to the agent, no truth shipped)
    "store_1": dict(seed=382838501, n=1500, S=14, T=54, TB=41, stay_probs=SHORT, delay_probs=FAST, customer_delay_probs=OWNER10,
                    washdown=(20, 22),
                     force=dict(r0=0.20),
                    intakes=dict(r0=0.0, steps=[dict(t=24.0, r=-0.13, w=3.0)]),
                    exposure=dict(intake=[3.0, 2.0, 1.4]),
                    latency=dict(kind="gamma", params=dict(shape=5.0, scale=1.05))),
    "store_2": dict(seed=382838502, n=1800, S=12, T=55, TB=42, stay_probs=MID, delay_probs=WEEKLY, customer_delay_probs=LATE,
                    washdown=(8, 10),
                     force=dict(r0=0.26, steps=[dict(t=28.0, r=0.08, w=3.0)]),
                    intakes=dict(r0=0.0, steps=[dict(t=18.0, r=0.10, w=3.0)]),
                    exposure=dict(dispatch=[2.5, 1.8, 1.3]),
                    latency=dict(kind="lognormal_mixture",
                                 params=dict(components=[(0.80, 4.7, 0.32), (0.20, 9.0, 0.27)]))),
    "store_3": dict(seed=382838503, n=1300, S=20, T=52, TB=39, stay_probs=SHORT, delay_probs=QUICK, customer_delay_probs=OWNER8,
                    washdown=(2, 4),
                     force=dict(r0=-0.05),
                    intakes=dict(r0=0.0),
                    exposure=dict(intake=[1.0, 2.5, 3.0, 2.0], dispatch=[2.0]),
                    latency=dict(kind="weibull", params=dict(shape=2.9, scale=6.4))),
    # ---- hidden report files (verifier only)
    "hidden_1": dict(seed=382838601, n=12000, S=23, T=55, TB=42, stay_probs=SHORT, delay_probs=QUICK, customer_delay_probs=OWNER10,
                     washdown=(2, 4),
                     force=dict(r0=-0.08),
                     intakes=dict(r0=-0.05),
                     exposure=dict(dispatch=[7.0, 3.5, 2.0, 1.4]),
                     latency=dict(kind="lognormal_mixture",
                                  params=dict(components=[(1.0, 4.898, 0.271), (0.234, 11.249, 0.274)]))),
    "hidden_2": dict(seed=382838602, n=12000, S=13, T=57, TB=44, stay_probs=SHORTER, delay_probs=FAST, customer_delay_probs=OWNER8,
                     washdown=(20, 22),
                     force=dict(r0=0.19),
                     intakes=dict(r0=0.0, steps=[dict(t=19.0, r=0.10, w=3.0), dict(t=35.0, r=-0.18, w=3.0)]),
                     exposure=dict(intake=[4.0, 3.0, 2.0, 1.5], dispatch=[3.0, 2.2, 1.5]),
                     latency=dict(kind="loglogistic", params=dict(median=5.0, shape=5.0))),
    "hidden_3": dict(seed=382838603, n=12000, S=16, T=53, TB=40, stay_probs=SHORTER, delay_probs=FAST, customer_delay_probs=LATE,
                     washdown=(20, 22),
                     force=dict(r0=0.28, steps=[dict(t=27.0, r=0.10, w=3.0)]),
                     intakes=dict(r0=0.0),
                     exposure=dict(intake=[4.0, 3.0, 2.0, 1.5], dispatch=[2.0, 1.5]),
                     latency=dict(kind="gamma", params=dict(shape=5.2, scale=1.0))),
    "hidden_4": dict(seed=382838604, n=12000, S=22, T=51, TB=40, stay_probs=SHORTER, delay_probs=QUICK, customer_delay_probs=OWNER8,
                     washdown=(20, 22),
                     force=dict(r0=-0.09),
                     intakes=dict(r0=-0.06),
                     exposure=dict(intake=[7.0, 4.0, 2.5, 1.6, 1.2]),
                     latency=dict(kind="weibull", params=dict(shape=2.7, scale=6.6))),
    "hidden_5": dict(seed=382838605, n=11000, S=14, T=56, TB=43, stay_probs=SHORT, delay_probs=MIXED, customer_delay_probs=FAST,
                     washdown=(20, 22),
                     force=dict(r0=0.23, steps=[dict(t=32.0, r=-0.04, w=3.0)]),
                     intakes=dict(r0=0.0, steps=[dict(t=16.0, r=0.09, w=3.0)]),
                     exposure=dict(intake=[5.0, 3.0, 1.6], dispatch=[0.5, 0.7, 0.85]),
                     latency=dict(kind="gengamma", params=dict(a=2.2, c=1.6, scale=2.9))),
    "hidden_6": dict(seed=382838606, n=12000, S=12, T=51, TB=40, stay_probs=SHORTER, delay_probs=FAST, customer_delay_probs=OWNER10,
                     washdown=(20, 22),
                     force=dict(r0=0.13, steps=[dict(t=27.0, r=0.27, w=2.5)]),
                     intakes=dict(r0=0.0, steps=[dict(t=27.0, r=-0.20, w=3.0)]),
                     exposure=dict(intake=[4.5, 3.0, 2.0, 1.4]),
                     latency=dict(kind="lognormal", params=dict(median=5.7, sigma=0.35))),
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
