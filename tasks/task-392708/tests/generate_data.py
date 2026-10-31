"""Synthetic call records of a storage-limited acoustic recorder for storage-selected-cascades.

Complete process (per dataset, three calling species i = 0, 1, 2 at one autonomous recorder, 30 days, call
onset times in seconds from 00:00 of the first day, millisecond resolution):

  * Exogenous calls of species i (not evoked by an earlier call): a Cox process with intensity
        L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
    (the time-of-day shape has mean 1 and is the same every day) times a hidden ACTIVITY LEVEL L_i(t),
    mean 1, exogenous, independent between species. Its form differs between datasets:
      jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
      semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
    Every form satisfies corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 0 (jump and semimarkov:
    corr = P(no switch in u) >= 1 - u / tau with tau >= 2000; logou: corr is convex in u with slope
    kappa(sigma) / tau at 0, kappa = sigma^2 e^{sigma^2} / (e^{sigma^2} - 1), and tau >= 1200 kappa).
    The level is simulated from three hours before the record so that it is stationary at time 0.
  * Co-evoked calls: the stimulus behind every exogenous call evokes, with probability pcm, n >= 1 further
    calls at delays in [0.01, 2] s after the exogenous call; the law of n (poisson: 1 + Poisson(nu); geom:
    geometric with mean nmean; fixed: uniform on 1..nmax), the species of these calls (row cm_mix[i]) and
    the delay shape (exp, unif, beta) differ between datasets. Co-evoked calls are not responses.
  * Vocal responses: every call (exogenous, co-evoked or itself a response) of species j evokes
    Poisson(A[i, j]) response calls of species i at delays drawn from the truncated Lomax density
        g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
    with 2 <= c_j <= 20 s and 0.4 <= gamma_j <= 0.9. Calls after the end of the record do not exist in the
    record. No call before time 0 exists.

Storage (the observation process). The detector counts every call of the complete process. The record is
cut into consecutive segments [k * seg, (k + 1) * seg) of seg seconds (seg = 240 or 300, dividing 30 days);
a segment is stored, with every call in it, only if it contains at least kmin calls (all species and
causes counted); every other segment is overwritten and leaves no trace (neither its calls nor its count).
Overwritten calls still evoke responses. kmin is pre-registered per specification (chosen once on a pilot
realisation so that 30-42 % of the segments are stored).

Simulation uses the cluster representation, so every call carries its cause. Ground truth per dataset:
the generating matrix A, its spectral radius, and the realised response fraction among the STORED calls
(share of response calls among the stored calls of each species). Nothing is fitted; the oracle plays
no part. All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file
byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only / --seed-offset write one specification with seed + 1000 K (calibration replicates).
"""
import json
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


def _mix(d):
    """Row-stochastic co-evoked-species matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# A: response matrix (rows: responding species, columns: evoking species); c, g: Lomax scale (s) and
# tail exponent per evoking species; m: exogenous base rate (per s); amp, peak: time-of-day shape;
# level: form, sd (log-sd of the level), tau (s); cm: co-evoked-call law; seg: segment length (s);
# kmin: storage threshold (calls per segment).
SPECS = {
    "dev/dataset_1": dict(seed=70801, A=[[.32, .08, .00], [.12, .28, .04], [.00, .12, .26]], c=[4, 8, 5], g=[.55, .7, .6],
                          m=[.0028, .0026, .0030], amp=[.7, .6, .8], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.55, tau=2400),
                          cm=dict(p=.30, law="poisson", nu=1.2, mix=_mix(.8), delay="exp", scale=.6),
                          seg=300, kmin=8, keep=.40),
    "dev/dataset_2": dict(seed=70802, A=[[.50, .05, .05], [.05, .42, .08], [.08, .05, .40]], c=[3, 7, 13], g=[.42, .6, .8],
                          m=[.0019, .0021, .0020], amp=[.5, .6, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.45, tau=3000),
                          cm=dict(p=.25, law="geom", nmean=2.0, mix=_mix(.7), delay="unif"),
                          seg=240, kmin=6, keep=.35),
    "dev/dataset_3": dict(seed=70803, A=[[.05, .35, .00], [.00, .08, .38], [.36, .00, .05]], c=[2.5, 6, 15], g=[.45, .65, .85],
                          m=[.0030, .0030, .0031], amp=[.8, .8, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.50, tau=3000),
                          cm=dict(p=.35, law="fixed", nmax=4, mix=_mix(.85), delay="beta", a=2.0, b=3.0),
                          seg=300, kmin=12, keep=.32),
    "hidden/dataset_1": dict(seed=70811, A=[[.34, .06, .10], [.10, .30, .00], [.05, .14, .26]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.0029, .0027, .0031], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.60, tau=2700),
                             cm=dict(p=.30, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5),
                             seg=300, kmin=8, keep=.42),
    "hidden/dataset_2": dict(seed=70812, A=[[.56, .05, .00], [.05, .46, .05], [.00, .05, .50]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.0020, .0022, .0020], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.45, tau=3000),
                             cm=dict(p=.30, law="geom", nmean=2.5, mix=_mix(.8), delay="unif"),
                             seg=300, kmin=8, keep=.38),
    "hidden/dataset_3": dict(seed=70813, A=[[.30, .16, .00], [.20, .34, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0028, .0026, .0040], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.50, tau=2400),
                             cm=dict(p=.35, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0),
                             seg=240, kmin=8, keep=.36),
    "hidden/dataset_4": dict(seed=70814, A=[[.18, .00, .06], [.06, .16, .00], [.00, .06, .22]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.0040, .0036, .0042], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=2000),
                             cm=dict(p=.40, law="poisson", nu=1.0, mix=_mix(.85), delay="exp", scale=.8),
                             seg=300, kmin=10, keep=.40),
    "hidden/dataset_5": dict(seed=70815, A=[[.30, .10, .00], [.10, .26, .10], [.00, .15, .30]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.0030, .0028, .0027], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.50, tau=2400),
                             cm=dict(p=.20, law="geom", nmean=1.8, mix=_mix(.6), delay="unif"),
                             seg=240, kmin=7, keep=.33),
    "hidden/dataset_6": dict(seed=70816, A=[[.05, .40, .00], [.00, .05, .40], [.40, .00, .05]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.0032, .0032, .0032], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.45, tau=3600),
                             cm=dict(p=.30, law="fixed", nmax=5, mix=_mix(.8), delay="exp", scale=.4),
                             seg=300, kmin=14, keep=.30),
}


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
    """The complete process: sorted times, species, cause (0 exogenous, 1 co-evoked, 2 vocal response)."""
    A = np.asarray(spec["A"], float)
    cm = spec["cm"]
    times, species, cause = [], [], []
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
        nxt = []
        for k in frontier:
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            times.append(tk + dl); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order]


def segment_counts(times, seg):
    nseg = int(round(T_END / seg))
    sid = np.minimum((times / seg).astype(np.int64), nseg - 1)
    return sid, np.bincount(sid, minlength=nseg)


def pilot_kmin(spec, rng_seed):
    """Smallest threshold storing at most the target share of segments on one pilot realisation."""
    times, _, _ = simulate(spec, np.random.default_rng(rng_seed))
    _, cnt = segment_counts(times, spec["seg"])
    return int(min(k for k in range(1, 400) if (cnt >= k).mean() <= spec["keep"]))


def store(spec, times, species, cause):
    """Apply the storage rule: (stored times, species, cause, stored-segment mask, all-segment counts)."""
    sid, cnt = segment_counts(times, spec["seg"])
    kept = cnt >= spec["kmin"]
    st = kept[sid]
    return times[st], species[st], cause[st], kept, cnt


def truth_record(spec, times, species, cause, kept, cnt, n_all):
    A = np.asarray(spec["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[species == i] == 2).mean()) for i in range(D)],
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(),
        "n_calls_complete": int(n_all), "stored_share_segments": float(kept.mean()),
        "stored_share_calls": float(len(times) / n_all),
        "mean_count_discarded": float(cnt[~kept].mean()), "segment_length": spec["seg"], "min_calls": spec["kmin"],
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "coevoked": spec["cm"],
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
    }


def write_dataset(folder, spec, times, species, kept, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    seg = float(spec["seg"])
    with open(folder / f"{prefix}storage.csv", "w", newline="\n") as fh:
        fh.write("record_start,record_end,segment_length,min_calls\n")
        fh.write(f"{0.0:.3f},{T_END:.3f},{seg:.3f},{spec['kmin']}\n")
    with open(folder / f"{prefix}segments.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        for k in np.flatnonzero(kept):
            fh.write(f"{k * seg:.3f},{(k + 1) * seg:.3f}\n")
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times, species):
            fh.write(f"{t:.3f},{r}\n")


def make(spec, offset=0):
    times, species, cause = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    ts, sp, ca, kept, cnt = store(spec, times, species, cause)
    return ts, sp, kept, truth_record(spec, ts, sp, ca, kept, cnt, len(times))


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    ts, sp, kept, rec = make(spec, offset)
    out = Path(out_dir)
    write_dataset(out, spec, ts, sp, kept)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        ts, sp, kept, rec = make(spec)
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, spec, ts, sp, kept)
            dev_truth[ds] = rec
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, spec, ts, sp, kept, prefix="hidden_")
            hidden_truth[ds] = rec
        print(f"{name:18s} stored={rec['n_calls']:6d}/{rec['n_calls_complete']:6d} seg={spec['seg']} "
              f"kmin={spec['kmin']} kept={rec['stored_share_segments']:.3f} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['response_fraction'], 3)}")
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
