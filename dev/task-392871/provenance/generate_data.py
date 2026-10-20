"""Generator for latent-failure-two-sided-claims-window (task #392871), version 3.

Writes the three development claim files and the six hidden claim files with their ground truth.

    python3 generate_data.py <out_dir>       # writes <out_dir>/dev/..., <out_dir>/hidden/..., truth

Each dataset holds the warranty claims traced back to one service network that used a faulty fluid batch:
  * vehicles check in on day a at a daily check-in rate A(a) that changes over time (log A has a growth
    rate made of logistic steps) and stay W days, W drawn from the dataset's stay-length distribution
    independently of everything else; the stay covers days a .. a + W - 1;
  * check-outs stop after day TB (recall): a vehicle whose stay would end after TB is repaired on site
    and never claimed, whatever happens to it;
  * while in the network a vehicle is exposed at rate lam(t) * kappa(day), where lam is the network's
    exposure intensity (log lam has a growth rate made of logistic steps) and kappa is a relative risk
    that may differ from 1 only on the check-in day and the check-out day (the dataset's "exposure"
    factors; on a one-day stay both apply and multiply), the same for all vehicles; the risk is small,
    so the probability of exposure is proportional to the integral of lam * kappa over the stay, and
    the exposure time has density proportional to lam * kappa;
  * every exposed vehicle fails after a latent period drawn independently from the dataset's latency
    distribution (a closed-form family conditioned on at most 21 days, so its quantiles are known
    exactly); failure day = floor(exposure time + latent period);
  * a warranty claim is filed K whole days after the failure day, K drawn independently from the
    dataset's claim-delay distribution on 0..14 days;
  * the claims portal recorded claims from day S (its launch) to day T (the export): a vehicle appears
    in the export only if S <= claim day <= T; failure may fall before or after the check-out.
The file holds check-in day, check-out day, failure day and claim day. Ground truth = the exact median
and 95th percentile of the latency distribution (not of the sample, not of any estimate).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, special, stats

GRID = 400_001          # exposure-time grid for inverse-CDF sampling (step < 2e-4 day)
MAX_LATENCY = 21.0    # every latency distribution is conditioned on (0, 21] days
MAX_DELAY = 14       # claim delays are whole days in 0..14
N_LAG = 8            # owner-claim delay depends on the lag (failure day - check-out day) 1..7, the same from 8 on
BATCH = 200_000         # candidate vehicles simulated per batch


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


# ---------------------------------------------------------------- network exposure and stays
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


def exposure_factor(spec, since_checkin, to_checkout):
    """Relative risk of a day by its position in the stay: factors for the first days counted
    from check-in (index 0 = check-in day) and the last days counted back from check-out
    (index 0 = check-out day); 1 elsewhere. A day can get both (short stays)."""
    f = np.ones(np.broadcast(since_checkin, to_checkout).shape)
    for i, c in enumerate(spec["exposure"].get("checkin", [])):
        f = f * np.where(since_checkin == i, c, 1.0)
    for i, c in enumerate(spec["exposure"].get("checkout", [])):
        f = f * np.where(to_checkout == i, c, 1.0)
    return f


def max_factor(spec):
    ex = spec["exposure"]
    return max(ex.get("checkin", [1.0]) + [1.0]) * max(ex.get("checkout", [1.0]) + [1.0])


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    T, TB, n = spec["T"], spec["TB"], spec["n"]
    t = np.linspace(0.0, TB + 1.0, GRID)                   # exposure only in the network (<= day TB)
    ll = log_curve(t, spec["force"])
    lam = np.exp(ll - ll.max())
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (lam[1:] + lam[:-1]) * np.diff(t))])
    scale = 1.0 / (cum[-1] * max_factor(spec))             # small-risk constant: p(exposed) <= 1
    days = np.arange(TB + 1, dtype=float)
    arr = np.exp(log_curve(days, spec["checkins"]))
    arr /= arr.sum()
    stay_p = np.asarray(spec["stay_probs"], float)
    stay_p /= stay_p.sum()
    inc = family(spec["latency"])
    delay_n = np.asarray(spec["delay_net"], float)
    delay_n /= delay_n.sum()
    delay_o = [np.asarray(p, float) / np.sum(p) for p in owner_delays(spec["delay_owner"])]
    out, have = [], 0
    while have < n:
        a = rng.choice(TB + 1, size=BATCH, p=arr)
        b = a + rng.choice(np.arange(1, len(stay_p) + 1), size=BATCH, p=stay_p) - 1
        ok = b <= TB                                       # check-outs stop after day TB (recall)
        a, b = a[ok], b[ok]
        day = a[:, None] + np.arange(len(stay_p))[None, :]
        inside = day <= b[:, None]
        h0, h1 = spec["service"]                           # exposure only during the daily fluid service
        dlo = np.interp(day + h0 / 24.0, t, cum)
        dmass = np.interp(day + h1 / 24.0, t, cum) - dlo    # lam integrated over each day's service window
        w = np.where(inside, dmass * exposure_factor(spec, day - a[:, None], b[:, None] - day), 0.0)
        mass = w.sum(axis=1)
        exposed = rng.random(len(a)) < mass * scale
        a, b, w, dlo, dmass, mass = a[exposed], b[exposed], w[exposed], dlo[exposed], dmass[exposed], mass[exposed]
        k = (np.cumsum(w, axis=1) < (rng.random(len(a)) * mass)[:, None]).sum(axis=1)   # day of exposure
        rows = np.arange(len(a))
        e = np.interp(dlo[rows, k] + rng.random(len(a)) * dmass[rows, k], cum, t)    # lam within that window
        act = np.floor(e + inc.rvs(rng, len(e))).astype(np.int64)                # true failure day
        net = act <= b                                     # failed in the network: found at the check-out inspection
        rec = np.where(net, b, act)                        # recorded failure day (check-out day for network claims)
        kd = np.empty(len(act), np.int64)
        kd[net] = rng.choice(MAX_DELAY + 1, size=int(net.sum()), p=delay_n)   # network claim K days after check-out
        lag_g = np.minimum(act - b, N_LAG) - 1             # owner claims: lag group of days from check-out to failure
        for g in range(N_LAG):
            sel = (~net) & (lag_g == g)
            kd[sel] = rng.choice(MAX_DELAY + 1, size=int(sel.sum()), p=delay_o[g])
        tick = rec + kd
        start = np.where(net, spec["SN"], spec["SO"])     # dealer portal / owner portal launch day
        keep = (tick >= start) & (tick <= T)               # claim recorded only if launch <= claim day <= T
        out.append((a[keep], b[keep], rec[keep], tick[keep]))
        have += int(keep.sum())
    a, b, act, tick = (np.concatenate([o[k] for o in out])[:n].astype(np.int64) for k in range(4))
    order = np.lexsort((a, act, tick))                     # export ordered by claim day
    return a[order], b[order], act[order], tick[order]


def write_dataset(dirpath, spec, seed, prefix=""):
    dirpath.mkdir(parents=True, exist_ok=True)
    a, b, act, tick = simulate(spec, seed)
    lines = ["claim_id,check_in,check_out,failure,claim"]
    lines += [f"{i + 1},{x},{y},{z},{q}" for i, (x, y, z, q) in enumerate(zip(a, b, act, tick))]
    with open(dirpath / f"{prefix}claims.csv", "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(dirpath / f"{prefix}network.json", "w", newline="\n") as fh:
        fh.write(json.dumps({"service_start_hour": spec["service"][0],
                             "service_end_hour": spec["service"][1]}, indent=1) + "\n")
    with open(dirpath / f"{prefix}portal.json", "w", newline="\n") as fh:
        fh.write(json.dumps({"network_portal_start_day": spec["SN"], "owner_portal_start_day": spec["SO"],
                             "export_day": spec["T"], "last_checkout_day": spec["TB"]}, indent=1) + "\n")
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

# claim-delay distributions on 0..14 days (weights, normalised in simulate)
FAST = S(*[0.55 ** k for k in range(15)])                                   # mostly the same or next day
SLOW = S(*[(k + 1) ** 2 * 0.62 ** k for k in range(15)])                    # mode near 3 days, tail to 14
WEEKLY = S(5, 6, 4, 2, 1, 1, 1, 4, 6, 5, 2, 1, 1, 1, 1)                   # same-week or next-week batches
LATE = S(*[(0.2 if k < 3 else 1.0) * 0.85 ** abs(k - 6) for k in range(15)])  # mode at 6 days
QUICK = S(1, 0.55, 0.3, 0.17, 0.09, 0.05, 0.03, 0.015, 0.01, 0.005, 0.003, 0.002, 0.001, 0.001, 0.001)  # mostly 0-2 days
MIXED = S(*[0.6 ** k + 0.15 * 0.9 ** abs(k - 10) for k in range(15)])      # fast batch plus a slow one

def owner_delays(spec):
    """Eight owner-claim delay distributions (lag 1, 2, ..., 7, 8 or more days from check-out to failure):
    spec = list of (first_lag, pmf) breakpoints; each lag uses the pmf of the last breakpoint at or below it."""
    return [[p for l0, p in spec if l0 <= lag][-1] for lag in range(1, N_LAG + 1)]


SLUGGISH = S(*[(0.15 if k < 4 else 1.0) * 0.8 ** abs(k - 9) for k in range(15)])   # mode at 9 days

SPECS = {
    # ---- development claim files (shipped to the agent, no truth shipped)
    "network_1": dict(seed=392871311, n=1500, SN=14, SO=17, T=55, TB=41, stay_probs=SHORT, delay_net=WEEKLY,
                      delay_owner=[(1, QUICK), (3, SLOW)],
                      service=(20, 22),
                      force=dict(r0=0.21),
                      checkins=dict(r0=0.0, steps=[dict(t=24.0, r=-0.13, w=3.0)]),
                      exposure=dict(checkin=[3.0, 2.0, 1.4]),
                      latency=dict(kind="gamma", params=dict(shape=6.0, scale=0.85))),
    "network_2": dict(seed=392871312, n=1800, SN=12, SO=12, T=56, TB=42, stay_probs=MID, delay_net=FAST,
                      delay_owner=[(1, FAST), (5, LATE)],
                      service=(8, 10),
                      force=dict(r0=0.26, steps=[dict(t=28.0, r=0.08, w=3.0)]),
                      checkins=dict(r0=0.0, steps=[dict(t=18.0, r=0.10, w=3.0)]),
                      exposure=dict(checkout=[2.5, 1.8, 1.3]),
                      latency=dict(kind="lognormal_mixture",
                                   params=dict(components=[(0.82, 4.9, 0.27), (0.18, 9.6, 0.24)]))),
    "network_3": dict(seed=392871313, n=1300, SN=20, SO=15, T=52, TB=39, stay_probs=SHORT, delay_net=SLOW,
                      delay_owner=[(1, MIXED), (2, QUICK), (6, WEEKLY)],
                      service=(2, 4),
                      force=dict(r0=-0.04),
                      checkins=dict(r0=0.0),
                      exposure=dict(checkin=[1.0, 2.5, 3.0, 2.0], checkout=[2.0]),
                      latency=dict(kind="weibull", params=dict(shape=2.8, scale=6.6))),
    # ---- hidden claim files (verifier only)
    "hidden_1": dict(seed=392871401, n=12000, SN=14, SO=24, T=56, TB=42, stay_probs=SHORT, delay_net=FAST,
                     delay_owner=[(1, QUICK), (3, FAST), (5, SLOW), (8, LATE)],
                     service=(2, 4),
                      force=dict(r0=-0.08),
                     checkins=dict(r0=-0.05),
                     exposure=dict(checkout=[7.0, 3.5, 2.0, 1.4]),
                     latency=dict(kind="lognormal_mixture",
                                  params=dict(components=[(0.80, 5.0, 0.27), (0.20, 9.8, 0.24)]))),
    "hidden_2": dict(seed=392871402, n=12000, SN=13, SO=20, T=57, TB=44, stay_probs=SHORT, delay_net=SLOW,
                     delay_owner=[(1, QUICK), (3, SLOW), (6, SLUGGISH)],
                     service=(20, 22),
                      force=dict(r0=0.19),
                     checkins=dict(r0=0.0, steps=[dict(t=19.0, r=0.10, w=3.0), dict(t=35.0, r=-0.18, w=3.0)]),
                     exposure=dict(checkin=[0.9, 2.5, 4.0, 3.0, 1.8, 1.3], checkout=[3.0, 2.2, 1.5]),
                     latency=dict(kind="loglogistic", params=dict(median=4.8, shape=5.5))),
    "hidden_3": dict(seed=392871403, n=12000, SN=17, SO=20, T=52, TB=40, stay_probs=SHORTER, delay_net=WEEKLY,
                     delay_owner=[(1, QUICK), (3, MIXED), (6, SLUGGISH)],
                     service=(20, 22),
                      force=dict(r0=0.29, steps=[dict(t=27.0, r=0.09, w=3.0)]),
                     checkins=dict(r0=0.0),
                     exposure=dict(checkin=[4.0, 3.0, 2.0, 1.5], checkout=[2.0, 1.5]),
                     latency=dict(kind="gamma", params=dict(shape=5.5, scale=0.95))),
    "hidden_4": dict(seed=392871404, n=12000, SN=12, SO=18, T=51, TB=40, stay_probs=SHORTER, delay_net=QUICK,
                     delay_owner=[(1, QUICK), (3, FAST)],
                     service=(20, 22),
                     force=dict(r0=0.05),
                     checkins=dict(r0=0.0),
                     exposure=dict(checkin=[3.0, 2.0, 1.5]),
                     latency=dict(kind="weibull", params=dict(shape=2.8, scale=6.8))),
    "hidden_5": dict(seed=392871405, n=12000, SN=14, SO=16, T=56, TB=43, stay_probs=SHORT, delay_net=MIXED,
                     delay_owner=[(1, FAST), (3, SLOW), (7, SLUGGISH)],
                     service=(20, 22),
                      force=dict(r0=0.23, steps=[dict(t=32.0, r=-0.04, w=3.0)]),
                     checkins=dict(r0=0.0, steps=[dict(t=16.0, r=0.09, w=3.0)]),
                     exposure=dict(checkin=[5.0, 3.0, 1.6], checkout=[0.5, 0.7, 0.85]),
                     latency=dict(kind="gengamma", params=dict(a=2.4, c=1.5, scale=2.6))),
    "hidden_6": dict(seed=392871406, n=12000, SN=12, SO=15, T=54, TB=40, stay_probs=SHORTER, delay_net=FAST,
                     delay_owner=[(1, QUICK), (5, SLOW)],
                     service=(20, 22),
                      force=dict(r0=0.13, steps=[dict(t=27.0, r=0.27, w=2.5)]),
                     checkins=dict(r0=0.0, steps=[dict(t=27.0, r=-0.20, w=3.0)]),
                     exposure=dict(checkin=[3.0, 4.5, 3.0, 2.0, 1.4]),
                     latency=dict(kind="lognormal", params=dict(median=6.0, sigma=0.33))),
}
DEV = [k for k in SPECS if k.startswith("network_")]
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
