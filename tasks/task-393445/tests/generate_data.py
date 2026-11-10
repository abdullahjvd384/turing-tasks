"""Synthetic call records for salience-latency-cascades (task 393445).

One dataset = contact and alarm calls of three resident songbird species (several individuals of each within
about 50 m) at one autonomous recorder for 30 days; call onsets in seconds from 00:00 of day 1, millisecond
resolution. The generator works with the cluster representation, so every simulated call knows its cause; only
(time, species) is written.

Ingredients (after the premise review of 2026-11-10, dev/task-393445/premise_table.txt)
-----------
1. Spontaneous calls of species i: Poisson process whose rate is constant within each clock hour and repeats
   every day: peak_i * v_i(hour), v_i a daylight profile with maximum 1 (near-silent nights at FLOOR, logistic
   sunrise / sunset ramps at 05:00 / 20:00, a dawn-chorus peak, a weaker dusk peak and a day plateau).
2. Co-evoked calls: the disturbance behind a spontaneous call (predator, passer-by, falling branch) evokes, with
   probability p (0.04-0.08), a burst of n >= 1 extra calls 0.01-2 s after it; count law, species law (row of a
   mixing matrix picked by the species of the spontaneous call) and delay shape vary between datasets.
3. Salience (urgency of the call): every call carries an unrecorded salience nu >= 0, drawn independently from
   one law per dataset (mean 1, support in [0, 8]); forms: scaled beta, truncated log-normal, finite atoms. No
   law has a single positive atom: with one positive value, beta and c_j cannot be separated.
4. Replies (linear Hawkes, salience-marked): a call of species j with salience nu evokes Poisson(nu * A[i, j])
   replies of species i. A reply delay is MIN_LAT (0.5 s: hearing, processing and the call itself) plus a Lomax
   variable with salience-dependent scale (urgent calls are answered sooner):
       g_j(s | nu) proportional to (1 + (s - MIN_LAT) / a)^(-(1 + gamma_j)),  MIN_LAT <= s <= 600 s,
       a = c_j * nu^(-beta),  0 <= beta <= 0.5.
   One exponent beta per dataset, shared by the three species; beta = 0: delays independent of salience.

Ground truth written per dataset: A, spectral radius of A, the exact variance of the salience law (closed
form), beta, plus diagnostics (counts, cause shares, law moments used by the stated restrictions, reply-delay
shares). All randomness comes from fixed per-dataset seeds (numpy 1.26.4: byte-identical files on rerun).

usage: python generate_data.py OUT_DIR [--dev-truth FILE] [--only NAME --seed-offset K]
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

NSP = 3
DAYS = 30
SEC_PER_DAY = 86400.0
T_END = DAYS * SEC_PER_DAY
MAX_DELAY = 600.0
MIN_LAT = 0.5
BURST_LO, BURST_HI = 0.01, 2.0
NU_CAP = 8.0
FLOOR = 0.02
SUNRISE, SUNSET = 5.0, 20.0


def mixing(diag):
    off = (1.0 - diag) / 2.0
    return [[diag if r == k else off for k in range(NSP)] for r in range(NSP)]


def hourly_profile(dawn, dusk, wdusk, plateau):
    """Relative spontaneous rate in each clock hour (value at the hour's midpoint), maximum 1."""
    m = np.arange(24) + 0.5
    light = 1.0 / (1.0 + np.exp(-(m - SUNRISE) / 0.4)) / (1.0 + np.exp((m - SUNSET) / 0.4))
    song = np.minimum(1.0, plateau + np.exp(-0.5 * ((m - dawn) / 1.0) ** 2)
                      + wdusk * np.exp(-0.5 * ((m - dusk) / 1.2) ** 2))
    v = FLOOR + (1.0 - FLOOR) * light * song
    return v / v.max()


# A: replies (rows: replying species, columns: species of the evoking call); c, gam: Lomax scale (s, at
# salience 1) and tail exponent per evoking species; beta: latency exponent; peak: spontaneous rate in the
# busiest hour (1/s); day: (dawn, dusk, wdusk, plateau) per species; burst: co-evoked-call law; sal: salience law.
SPECS = {
    "dev/dataset_1": dict(seed=44501, A=[[.30, .10, .05], [.10, .25, .10], [.05, .15, .30]],
                          c=[5, 9, 7], gam=[1.0, 1.2, .9], beta=.35,
                          peak=[0.0096, 0.0088, 0.0096], day=[(6, 18, .5, .3), (6.5, 18.5, .4, .25), (5.5, 19, .6, .3)],
                          burst=dict(p=.06, count="poisson", lam=0.8, mix=mixing(.8), delay="exp", scale=.6),
                          sal=dict(form="beta", a=.4)),
    "dev/dataset_2": dict(seed=44502, A=[[.40, .05, .05], [.05, .35, .10], [.10, .05, .35]],
                          c=[4, 8, 14], gam=[.85, 1.1, 1.3], beta=.2,
                          peak=[0.0088, 0.0096, 0.0088], day=[(6.5, 18, .3, .2), (6, 19, .5, .35), (7, 18.5, .4, .3)],
                          burst=dict(p=.05, count="geom", mean=1.6, mix=mixing(.7), delay="unif"),
                          sal=dict(form="lnorm", sig=1.3, b=10.0)),
    "dev/dataset_3": dict(seed=44503, A=[[.25, .20, .05], [.05, .15, .10], [.15, .10, .30]],
                          c=[6, 4, 11], gam=[1.05, .9, 1.25], beta=.5,
                          peak=[0.0096, 0.0104, 0.0088], day=[(5.5, 18.5, .6, .3), (6, 18, .3, .2), (6.5, 19, .5, .35)],
                          burst=dict(p=.08, count="unif", nmax=3, mix=mixing(.85), delay="beta", a=2.0, b=3.0),
                          sal=dict(form="atoms", v=[0.0, 1.0, 4.0], w=[.45, .40, .15])),
    "hidden/dataset_1": dict(seed=44511, A=[[.35, .05, .10], [.10, .30, .05], [.05, .15, .30]],
                             c=[4, 7, 5], gam=[.9, 1.2, 1.0], beta=.45,
                             peak=[0.0088, 0.0080, 0.0088], day=[(6, 18.5, .4, .3), (5.5, 18, .5, .25), (6.5, 19, .3, .3)],
                             burst=dict(p=.06, count="poisson", lam=1.0, mix=mixing(.75), delay="exp", scale=.5),
                             sal=dict(form="lnorm", sig=1.3, b=9.0)),
    "hidden/dataset_2": dict(seed=44512, A=[[.50, .05, .00], [.05, .40, .05], [.00, .05, .45]],
                             c=[3, 6, 12], gam=[.82, 1.0, 1.3], beta=.15,
                             peak=[0.0072, 0.0072, 0.0072], day=[(7, 18, .6, .2), (6, 18.5, .4, .3), (6.5, 19, .5, .25)],
                             burst=dict(p=.05, count="geom", mean=1.8, mix=mixing(.8), delay="unif"),
                             sal=dict(form="beta", a=.6)),
    "hidden/dataset_3": dict(seed=44513, A=[[.30, .15, .05], [.20, .30, .05], [.00, .05, .30]],
                             c=[5, 3.5, 9], gam=[1.1, .85, 1.2], beta=.5,
                             peak=[0.0084, 0.0076, 0.0106], day=[(6, 18, .4, .35), (6.5, 19, .3, .3), (5.5, 18.5, .6, .2)],
                             burst=dict(p=.08, count="unif", nmax=3, mix=mixing(.6), delay="beta", a=3.0, b=2.0),
                             sal=dict(form="atoms", v=[0.0, .5, 2.0, 5.0], w=[.425, .30, .175, .10])),
    "hidden/dataset_4": dict(seed=44514, A=[[.25, .05, .10], [.10, .25, .05], [.05, .10, .25]],
                             c=[6, 4, 8], gam=[1.0, .9, 1.1], beta=.3,
                             peak=[0.0097, 0.0091, 0.0104], day=[(6.5, 18.5, .5, .3), (6.5, 18.5, .5, .3), (6.5, 18.5, .5, .3)],
                             burst=dict(p=.08, count="poisson", lam=0.7, mix=mixing(.85), delay="exp", scale=.8),
                             sal=dict(form="atoms", v=[0.0, 1.0, 4.0], w=[.45, .40, .15])),
    "hidden/dataset_5": dict(seed=44515, A=[[.35, .10, .00], [.10, .30, .10], [.00, .15, .30]],
                             c=[10, 3, 5], gam=[1.3, .85, 1.0], beta=0.0,
                             peak=[0.0096, 0.0096, 0.0104], day=[(5.5, 19, .3, .35), (7, 18, .6, .2), (6, 18.5, .4, .3)],
                             burst=dict(p=.04, count="geom", mean=1.5, mix=mixing(.6), delay="unif"),
                             sal=dict(form="beta", a=.3)),
    "hidden/dataset_6": dict(seed=44516, A=[[.05, .40, .00], [.00, .05, .40], [.40, .00, .05]],
                             c=[3, 7, 16], gam=[.8, 1.05, 1.35], beta=.4,
                             peak=[0.0080, 0.0080, 0.0080], day=[(6, 18, .5, .3), (6, 18, .5, .3), (6, 18, .5, .3)],
                             burst=dict(p=.06, count="unif", nmax=3, mix=mixing(.8), delay="exp", scale=.4),
                             sal=dict(form="lnorm", sig=1.4, b=9.0)),
}


# ----------------------------------------------------------------------------------------------- salience law
def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _lnorm_raw_moment(sig, b, r):
    """E[X^r | X <= b], X log-normal(0, sig)."""
    lb = math.log(b)
    return math.exp(0.5 * r * r * sig * sig) * _ncdf((lb - r * sig * sig) / sig) / _ncdf(lb / sig)


def law_moment(sal, r):
    """Exact E[nu^r] of the mean-1 salience law (r = 1, 2, 4)."""
    f = sal["form"]
    if f == "beta":                         # nu = 8 * Beta(a, 7 a)
        a, b = sal["a"], (NU_CAP - 1.0) * sal["a"]
        m = 1.0
        for k in range(r):
            m *= (a + k) / (a + b + k)
        return NU_CAP ** r * m
    if f == "lnorm":                        # log-normal(0, sig) truncated at b, divided by its mean
        m1 = _lnorm_raw_moment(sal["sig"], sal["b"], 1)
        return _lnorm_raw_moment(sal["sig"], sal["b"], r) / m1 ** r
    if f == "atoms":
        return float(sum(w * v ** r for v, w in zip(sal["v"], sal["w"])))
    raise ValueError(f)


def law_variance(sal):
    return law_moment(sal, 2) - law_moment(sal, 1) ** 2


def law_sdlog_positive(sal, n=400001):
    """Standard deviation of ln(nu) given nu > 0 (numerical quadrature for the continuous forms)."""
    f = sal["form"]
    if f == "atoms":
        v = np.asarray(sal["v"], float); w = np.asarray(sal["w"], float)
        keep = v > 0
        lv, ww = np.log(v[keep]), w[keep] / w[keep].sum()
        mu = (ww * lv).sum()
        return float(math.sqrt((ww * (lv - mu) ** 2).sum()))
    if f == "beta":                         # ln Beta(a, b): variance = trigamma(a) - trigamma(a + b)
        a, b = sal["a"], (NU_CAP - 1.0) * sal["a"]
        return float(math.sqrt(_trigamma(a) - _trigamma(a + b)))
    if f == "lnorm":                        # truncated normal on (-inf, ln b], sd of the normal part
        sig, lb = sal["sig"], math.log(sal["b"])
        al = lb / sig
        lam = math.exp(-0.5 * al * al) / math.sqrt(2.0 * math.pi) / _ncdf(al)
        return float(sig * math.sqrt(1.0 - al * lam - lam * lam))
    raise ValueError(f)


def _trigamma(x):
    s = 0.0
    while x < 20.0:
        s += 1.0 / (x * x); x += 1.0
    return s + 1.0 / x + 1.0 / (2 * x * x) + 1.0 / (6 * x ** 3) - 1.0 / (30 * x ** 5) + 1.0 / (42 * x ** 7)


def law_max(sal):
    f = sal["form"]
    if f == "beta":
        return NU_CAP
    if f == "lnorm":
        return sal["b"] / _lnorm_raw_moment(sal["sig"], sal["b"], 1)
    return float(max(sal["v"]))


def draw_salience(rng, sal, n):
    f = sal["form"]
    if f == "beta":
        return NU_CAP * rng.beta(sal["a"], (NU_CAP - 1.0) * sal["a"], n)
    if f == "lnorm":
        sig, lb = sal["sig"], math.log(sal["b"])
        z = rng.normal(0.0, sig, n)
        while True:
            bad = z > lb
            if not bad.any():
                break
            z[bad] = rng.normal(0.0, sig, int(bad.sum()))
        return np.exp(z) / _lnorm_raw_moment(sig, sal["b"], 1)
    if f == "atoms":
        return rng.choice(np.asarray(sal["v"], float), size=n, p=np.asarray(sal["w"], float))
    raise ValueError(f)


# ------------------------------------------------------------------------------------------------ simulation
def reply_delays(rng, scale, gam, n):
    """n draws of MIN_LAT + Lomax(scale, gam), the total truncated at MAX_DELAY (inverse CDF)."""
    span = MAX_DELAY - MIN_LAT
    mass = 1.0 - (1.0 + span / scale) ** (-gam)
    return MIN_LAT + scale * ((1.0 - rng.uniform(0.0, 1.0, n) * mass) ** (-1.0 / gam) - 1.0)


def burst_size(rng, b):
    if b["count"] == "poisson":
        return 1 + int(rng.poisson(b["lam"]))
    if b["count"] == "geom":
        return int(rng.geometric(1.0 / b["mean"]))
    return int(rng.integers(1, b["nmax"] + 1))


def burst_delays(rng, b, n):
    span = BURST_HI - BURST_LO
    if b["delay"] == "exp":
        u = rng.uniform(0.0, 1.0, n)
        x = -b["scale"] * np.log(1.0 - u * (1.0 - math.exp(-span / b["scale"])))
    elif b["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(b["a"], b["b"], n)
    return BURST_LO + x


def spontaneous(rng, spec, i):
    v = hourly_profile(*spec["day"][i])
    peak = spec["peak"][i]
    n = rng.poisson(peak * T_END)
    t = np.sort(rng.uniform(0.0, T_END, n))
    hour = ((t % SEC_PER_DAY) // 3600.0).astype(np.int64) % 24
    return t[rng.uniform(0.0, 1.0, n) < v[hour]]


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    beta = spec["beta"]
    t_all, sp_all, cause_all = [], [], []      # cause: 0 spontaneous, 1 co-evoked, 2 reply
    for i in range(NSP):
        for t0 in spontaneous(rng, spec, i):
            t_all.append(t0); sp_all.append(i); cause_all.append(0)
            if rng.uniform() < spec["burst"]["p"]:
                k = burst_size(rng, spec["burst"])
                kinds = rng.choice(NSP, k, p=spec["burst"]["mix"][i])
                for r, d in zip(kinds, burst_delays(rng, spec["burst"], k)):
                    if t0 + d < T_END:
                        t_all.append(t0 + d); sp_all.append(int(r)); cause_all.append(1)
    gen = list(range(len(t_all)))
    while gen:
        nus = draw_salience(rng, spec["sal"], len(gen))
        nxt = []
        for idx, nu in zip(gen, nus):
            j, tp = sp_all[idx], t_all[idx]
            if nu <= 0.0:
                continue
            scale = spec["c"][j] * nu ** (-beta)
            for i in range(NSP):
                k = rng.poisson(nu * A[i, j])
                if k == 0:
                    continue
                for d in reply_delays(rng, scale, spec["gam"][j], k):
                    if tp + d < T_END:
                        t_all.append(tp + d); sp_all.append(i); cause_all.append(2); nxt.append(len(t_all) - 1)
        gen = nxt
    t = np.round(np.asarray(t_all), 3); sp = np.asarray(sp_all); cause = np.asarray(cause_all)
    o = np.lexsort((sp, t))
    return t[o], sp[o], cause[o]


def reply_delay_shares(spec, n=400000):
    """Shares of reply delays below 1 s and 2 s and above 60 s, and the median, over all replies (evoking
    species weighted by the column sums of A, saliences reply-weighted); fixed-seed Monte Carlo."""
    rng = np.random.default_rng(12345)
    A = np.asarray(spec["A"], float)
    nu = draw_salience(rng, spec["sal"], n)
    j = rng.choice(NSP, n, p=A.sum(0) / A.sum())
    keep = rng.uniform(0.0, 1.0, n) < nu / nu.max()          # a call is drawn with probability proportional to nu
    nu, j = nu[keep], j[keep]
    a = np.asarray(spec["c"], float)[j] * nu ** (-spec["beta"])
    g = np.asarray(spec["gam"], float)[j]
    mass = 1.0 - (1.0 + (MAX_DELAY - MIN_LAT) / a) ** (-g)
    d = MIN_LAT + a * ((1.0 - rng.uniform(0.0, 1.0, len(a)) * mass) ** (-1.0 / g) - 1.0)
    return {"below_1s": round(float((d < 1).mean()), 3), "below_2s": round(float((d < 2).mean()), 3),
            "above_60s": round(float((d > 60).mean()), 3), "median_s": round(float(np.median(d)), 2)}


def truth_of(spec, t, sp, cause):
    A = np.asarray(spec["A"], float)
    m2 = law_moment(spec["sal"], 2)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "salience_variance": round(law_variance(spec["sal"]), 12),
        "latency_exponent": float(spec["beta"]),
        "salience_mean": round(law_moment(spec["sal"], 1), 12),
        "kurtosis_ratio": round(law_moment(spec["sal"], 4) / m2 ** 2, 12),
        "sdlog_positive": round(law_sdlog_positive(spec["sal"]), 12),
        "salience_max": round(law_max(spec["sal"]), 12),
        "reply_share": [float((cause[sp == i] == 2).mean()) for i in range(NSP)],
        "reply_delay_share": reply_delay_shares(spec),
        "coevoked_share": [float((cause[sp == i] == 1).mean()) for i in range(NSP)],
        "n_calls": int(len(t)), "n_by_species": np.bincount(sp, minlength=NSP).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["gam"]}, "burst": spec["burst"], "salience": spec["sal"],
        "peak_rate": spec["peak"], "day": spec["day"], "seed": spec["seed"],
        "hourly_profile": [hourly_profile(*d).round(4).tolist() for d in spec["day"]],
        "bursts_per_daylight_hour": round(float((cause == 0).sum()) * spec["burst"]["p"]
                                          / (DAYS * (SUNSET - SUNRISE)), 2),
    }


def write_folder(folder, t, sp, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n0.000,%.3f\n" % T_END)
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(t, sp))


def one(name, out_dir, offset=0):
    spec = SPECS[name]
    t, sp, cause = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_folder(out, t, sp)
    rec = truth_of(spec, t, sp, cause)
    rec["seed_offset"] = offset
    (out / "truth.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


def build(out_dir, dev_truth=None):
    out_dir = Path(out_dir)
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        t, sp, cause = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        rec = truth_of(spec, t, sp, cause)
        if kind == "dev":
            write_folder(out_dir / "environment" / "data" / ds, t, sp)
            dev[ds] = rec
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_folder(out_dir / "tests" / "data" / ds, t, sp, prefix="hidden_")
            hidden[ds] = rec
        print(f"{name:17s} calls={rec['n_calls']:6d} rho={rec['spectral_radius']:.3f} "
              f"V={rec['salience_variance']:.3f} beta={rec['latency_exponent']:.2f} "
              f"k4={rec['kurtosis_ratio']:.2f} sdlog+={rec['sdlog_positive']:.2f}")
    (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "tests" / "data" / "ground_truth.json").write_text(json.dumps(hidden, indent=1), encoding="utf-8")
    if dev_truth:
        Path(dev_truth).write_text(json.dumps(dev, indent=1), encoding="utf-8")


if __name__ == "__main__":
    argv = sys.argv[1:]
    opts = {}
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in argv:
            k = argv.index(flag); opts[flag] = argv[k + 1]; del argv[k:k + 2]
    if len(argv) != 1:
        sys.exit("usage: python generate_data.py OUT_DIR [--dev-truth FILE] [--only NAME --seed-offset K]")
    if "--only" in opts:
        print(json.dumps(one(opts["--only"], argv[0], int(opts.get("--seed-offset", 0))))[:400])
    else:
        build(argv[0], opts.get("--dev-truth"))
