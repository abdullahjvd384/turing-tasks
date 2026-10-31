"""Synthetic passive-acoustic-monitoring call records for call-salience-dispersion.

Generative model (per dataset, three calling species i = 0, 1, 2 at one autonomous recorder, a continuous
record of 30 days, call onset times in seconds from 00:00 of the first day, millisecond resolution):

  * Exogenous calls of species i (not evoked by an earlier call): a Cox process with intensity
        L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
    (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
    mean 1, exogenous, independent between species. Its form differs between datasets:
      jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
      semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
    Every form satisfies corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 0 (jump and semimarkov:
    corr = P(no switch in u) >= 1 - u / tau with tau >= 1500; logou: corr is convex in u with slope
    kappa(sigma) / tau at 0, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), and tau >= 1200 kappa).
    The level is simulated from three hours before the record so that it is stationary at time 0.
  * Co-evoked calls: the stimulus behind every exogenous call evokes, with probability pcm, n >= 1 further
    calls at delays in [0.01, 2] s after the exogenous call; the law of n (poisson: 1 + Poisson(nu); geom:
    geometric with mean nmean; fixed: uniform on 1..nmax), the species of these calls (row cm_mix[i] of a
    mixing matrix) and the delay shape (exp, unif, beta) differ between datasets. Co-evoked calls are not
    responses to a call. (Delays are drawn before the times are rounded to the millisecond, so a recorded
    delay can differ from [0.01, 2] s by at most 1 ms.)
  * Call salience: every call (exogenous, co-evoked or a response) carries a salience nu, drawn independently
    of everything else from a law with mean 1 and support in [0, 8] (NU_MAX). The form differs between
    datasets; every variance below is exact:
      two    nu = 0 with probability 1 - p, nu = 1/p with probability p          Var = 1/p - 1
      beta   nu = 8 * Beta(a, 7 a)                                              Var = 7 / (8 a + 1)
      lnorm  log-normal(0, sig) truncated at b, rescaled to mean 1 (max b/m1)   Var from the closed form below
      three  nu in {0, 1, 4} with probabilities (w0, w1, w4), w1 + 4 w4 = 1     Var = w1 + 16 w4 - 1
  * Vocal responses: every call of species j with salience nu evokes Poisson(A[i, j] * nu) response calls of
    species i at delays drawn from the truncated Lomax density
        g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
    with 2 <= c_j <= 20 s and 0.7 <= gamma_j <= 1.5. Calls after the end of the record are not recorded.
    No call before time 0 exists.

Simulation uses the cluster representation, so every call carries its cause. Ground truth per dataset:
the generating matrix A (expected responses per call, since E nu = 1), its spectral radius, the realised
response fraction (share of response calls among the recorded calls of each species) and the variance of the
salience law. Nothing is fitted; the oracle plays no part. All randomness comes from fixed per-dataset seeds;
with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only / --seed-offset write one specification with seed + 1000 K (calibration replicates).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 30
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_CM = 2.0
CM_MIN = 0.01
BURN = 3 * 3600.0
NU_MAX = 8.0


def _mix(d):
    """Row-stochastic co-evoked-species matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# A: response matrix (rows: responding species, columns: evoking species); c, g: Lomax scale (s) and
# tail exponent per evoking species; m: exogenous base rate (per s); amp, peak: time-of-day shape;
# level: form, sd (log-sd of the level), tau (s); cm: co-evoked-call law; sal: salience law.
SPECS = {
    "dev/dataset_1": dict(seed=61, A=[[.30, .10, .05], [.10, .25, .10], [.05, .15, .30]], c=[4, 9, 6], g=[1.0, 1.2, .9],
                          m=[.0024, .0022, .0024], amp=[.8, .6, .9], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          cm=dict(p=.30, law="poisson", nu=1.2, mix=_mix(.8), delay="exp", scale=.6),
                          sal=dict(form="two", p=.5)),
    "dev/dataset_2": dict(seed=62, A=[[.40, .05, .05], [.05, .35, .10], [.10, .05, .35]], c=[3, 7, 14], g=[.85, 1.1, 1.3],
                          m=[.0024, .0025, .0023], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          cm=dict(p=.25, law="geom", nmean=2.0, mix=_mix(.7), delay="unif"),
                          sal=dict(form="beta", a=.3)),
    "dev/dataset_3": dict(seed=63, A=[[.25, .20, .05], [.05, .15, .10], [.15, .10, .30]], c=[5, 3.5, 11], g=[1.05, .9, 1.25],
                          m=[.0026, .0028, .0024], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          cm=dict(p=.35, law="fixed", nmax=4, mix=_mix(.85), delay="beta", a=2.0, b=3.0),
                          sal=dict(form="lnorm", sig=1.3, b=9.0)),
    "hidden/dataset_1": dict(seed=6101, A=[[.35, .05, .10], [.10, .30, .05], [.05, .15, .30]], c=[3, 6, 4], g=[.9, 1.2, 1.0],
                             m=[.0022, .0021, .0023], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             cm=dict(p=.30, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5),
                             sal=dict(form="two", p=.3)),
    "hidden/dataset_2": dict(seed=6102, A=[[.50, .05, .00], [.05, .40, .05], [.00, .05, .45]], c=[2.5, 5, 12], g=[.82, 1.0, 1.3],
                             m=[.0017, .0018, .0017], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             cm=dict(p=.30, law="geom", nmean=2.5, mix=_mix(.8), delay="unif"),
                             sal=dict(form="beta", a=.6)),
    "hidden/dataset_3": dict(seed=6103, A=[[.30, .15, .05], [.20, .30, .05], [.00, .05, .30]], c=[4, 3, 8], g=[1.1, .85, 1.2],
                             m=[.0021, .0019, .0030], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             cm=dict(p=.35, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0),
                             sal=dict(form="lnorm", sig=1.2, b=8.0)),
    "hidden/dataset_4": dict(seed=6104, A=[[.20, .05, .10], [.10, .20, .05], [.05, .10, .25]], c=[5, 3, 7], g=[1.0, .9, 1.1],
                             m=[.0032, .0030, .0034], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             cm=dict(p=.40, law="poisson", nu=1.0, mix=_mix(.85), delay="exp", scale=.8),
                             sal=dict(form="three", w0=.45, w1=.4, w4=.15)),
    "hidden/dataset_5": dict(seed=6105, A=[[.35, .10, .00], [.10, .30, .10], [.00, .15, .30]], c=[9, 2.5, 4], g=[1.3, .85, 1.0],
                             m=[.0028, .0027, .0029], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             cm=dict(p=.20, law="geom", nmean=1.8, mix=_mix(.6), delay="unif"),
                             sal=dict(form="beta", a=.2)),
    "hidden/dataset_6": dict(seed=6106, A=[[.05, .40, .00], [.00, .05, .40], [.40, .00, .05]], c=[2.2, 6, 16], g=[.8, 1.05, 1.35],
                             m=[.0022, .0022, .0022], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             cm=dict(p=.30, law="fixed", nmax=5, mix=_mix(.8), delay="exp", scale=.4),
                             sal=dict(form="two", p=.4)),
}


def _Phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _lnorm_m(sg, b, r):
    """E[X^r | X <= b] for X log-normal(0, sg)."""
    lb = math.log(b)
    return math.exp(r * r * sg * sg / 2.0) * _Phi((lb - r * sg * sg) / sg) / _Phi(lb / sg)


def salience_variance(s):
    """Exact variance of the mean-1 salience law."""
    f = s["form"]
    if f == "two":
        return 1.0 / s["p"] - 1.0
    if f == "beta":
        return (NU_MAX - 1.0) / (NU_MAX * s["a"] + 1.0)
    if f == "lnorm":
        return _lnorm_m(s["sig"], s["b"], 2) / _lnorm_m(s["sig"], s["b"], 1) ** 2 - 1.0
    if f == "three":
        return s["w1"] + 16.0 * s["w4"] - 1.0
    raise ValueError(f)


def salience_max(s):
    f = s["form"]
    if f == "two":
        return 1.0 / s["p"]
    if f == "beta":
        return NU_MAX
    if f == "lnorm":
        return s["b"] / _lnorm_m(s["sig"], s["b"], 1)
    return 4.0


def salience_draw(rng, s, n):
    f = s["form"]
    if f == "two":
        return np.where(rng.uniform(0.0, 1.0, n) < s["p"], 1.0 / s["p"], 0.0)
    if f == "beta":
        return NU_MAX * rng.beta(s["a"], (NU_MAX - 1.0) * s["a"], n)
    if f == "lnorm":
        sg, lb = s["sig"], math.log(s["b"])
        x = rng.normal(0.0, sg, n)
        bad = x > lb
        while bad.any():
            x[bad] = rng.normal(0.0, sg, int(bad.sum()))
            bad = x > lb
        return np.exp(x) / _lnorm_m(sg, s["b"], 1)
    if f == "three":
        u = rng.uniform(0.0, 1.0, n)
        return np.where(u < s["w0"], 0.0, np.where(u < s["w0"] + s["w1"], 1.0, 4.0))
    raise ValueError(f)


def lomax_delays(rng, c, g, n):
    """n draws from the truncated Lomax density on [0, L_CUT] (inverse CDF)."""
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
    """Piecewise-constant level on [0, T_END): (breakpoints starting at 0, values), mean 1."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def cm_count(rng, cm):
    if cm["law"] == "poisson":
        return 1 + int(rng.poisson(cm["nu"]))
    if cm["law"] == "geom":
        return int(rng.geometric(1.0 / cm["nmean"]))
    return int(rng.integers(1, cm["nmax"] + 1))


def cm_delays(rng, cm, n):
    if cm["delay"] == "exp":
        s = cm["scale"]; span = W_CM - CM_MIN
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-span / s)))
    elif cm["delay"] == "unif":
        x = rng.uniform(0.0, W_CM - CM_MIN, n)
    else:
        x = (W_CM - CM_MIN) * rng.beta(cm["a"], cm["b"], n)
    return CM_MIN + x


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm, sal = spec["cm"], spec["sal"]
    times, species, cause = [], [], []          # cause: 0 exogenous, 1 co-evoked, 2 vocal response
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            times.append(t0); species.append(i); cause.append(0)
            if rng.uniform() < cm["p"]:
                nf = cm_count(rng, cm)
                regs = rng.choice(D, nf, p=cm["mix"][i])
                for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                    if t0 + dl < T_END:
                        times.append(t0 + dl); species.append(int(r)); cause.append(1)
    frontier = list(range(len(times)))
    while frontier:
        nus = salience_draw(rng, sal, len(frontier))
        nxt = []
        for k, nu in zip(frontier, nus):
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j] * nu)
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order]


def truth_record(spec, times, species, cause):
    A = np.asarray(spec["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[species == i] == 2).mean()) for i in range(D)],
        # closed forms rounded to 12 decimals: libm's exp / erf differ in the last bits between platforms
        "salience_variance": round(salience_variance(spec["sal"]), 12),
        "salience_max": round(salience_max(spec["sal"]), 12),
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "coevoked": spec["cm"],
        "salience": spec["sal"], "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"],
        "seed": spec["seed"],
    }


def write_dataset(folder, times, species, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times, species):
            fh.write(f"{t:.3f},{r}\n")


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    times, species, cause = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, species)
    rec = truth_record(spec, times, species, cause)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, species, cause = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, species)
            rec = dev_truth[ds] = truth_record(spec, times, species, cause)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, species, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, species, cause)
        print(f"{name:18s} calls={rec['n_calls']:6d} rho={rec['spectral_radius']:.3f} "
              f"V={rec['salience_variance']:.3f} f={np.round(rec['response_fraction'], 3)}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = only = None; off = 0
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag); val = args[k + 1]; del args[k:k + 2]
            if flag == "--dev-truth":
                dev = val
            elif flag == "--only":
                only = val
            else:
                off = int(val)
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]")
    if only:
        print(json.dumps(run_one(only, args[0], off))[:300])
    else:
        main(args[0], dev)
