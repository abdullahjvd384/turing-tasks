"""Synthetic passive-acoustic-monitoring call records for post-alarm-silence.

Generative model (per dataset, three calling bird species i = 0, 1, 2 at one autonomous recorder, a continuous
record of 30 days, call onset times in seconds from 00:00 of the first day, millisecond resolution):

  * Exogenous calls of species i (not evoked by an earlier call): intensity
        L_i(t) * m_i * s_i(hour of day) * Phi(t),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
    with a hidden ACTIVITY LEVEL L_i(t), mean 1, exogenous, independent between species, whose form differs
    between datasets:
      jump        Markov jump: a fresh log-normal level at the times of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
      semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal level per regime
    The distribution of L_i(t) is the same at every t (started stationary three hours before the record), and
    corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for every u >= 30 s (jump and semimarkov for every u >= 0:
    corr = P(no switch in u) >= 1 - u / tau with tau >= 1500; logou on its 10-s grid: corr is the lognormal
    correlation of an OU process at a lag of at most u + 10 s, which is >= 1 - u / 1200 for u >= 30 s at the
    generated (sd, tau), checked in solution/evidence/facts.txt).
  * Co-evoked (alarm) calls: with probability pcm the stimulus behind an exogenous call (a raptor, a ground
    predator) evokes n >= 1 further calls at delays in [0.01, 2] s after the exogenous call; the law of n
    (poisson: 1 + Poisson(nu); geom: geometric with mean nmean; fixed: uniform on 1..nmax), the species of these
    calls (row mix[i] of a mixing matrix) and the delay shape (exp, unif, beta) differ between datasets. Delays
    are drawn before the times are rounded to the millisecond (a recorded delay can differ by at most 1 ms).
    Such an exogenous call is a DISTURBANCE.
  * Post-alarm silence: Phi(t) = product over disturbances d with 0 < t - t_d < 600 s of psi(t - t_d), where
    psi(u) = 1 - (1 - psi0) r(u), r non-increasing from r(0) = 1 to r(600) = 0 (exp: truncated exponential
    recovery with scale kappa; ramp: full depth until d1, linear recovery to d2; logistic: logistic recovery with
    midpoint mid and width wid), psi = 1 for u >= 600 s. Phi multiplies the intensity of every call that is not
    co-evoked (exogenous calls and responses); co-evoked calls are not silenced. The same psi for all species.
  * Vocal responses: every call (exogenous, co-evoked or a response) of species j at t_l evokes calls of species
    i with intensity Phi(t) A[i, j] g_j(t - t_l), g_j the truncated Lomax density
        g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)),  0 <= s <= 600 s,
    simulated as Poisson(A[i, j]) candidates at Lomax delays, each kept with probability Phi(candidate time).
    Calls after the end of the record are not recorded; no call before time 0 exists.

Simulation in two passes (exogenous calls with their alarm clusters in time order, thinned by the current
silence factor; then the response branching, thinned by the silence factor), so every call carries its cause.
Ground truth per dataset: the generating matrix A, its spectral radius (rounded to 12 decimals, so that the
truth file is identical across LAPACK builds), and the realised response fraction (share of response calls
among the recorded calls of each species). Nothing is fitted; the oracle plays no part. All randomness comes
from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth;
      --only NAME --seed-offset K writes one specification with seed + 1000 K (calibration replicates).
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
U_SIL = 600.0
W_CM = 2.0
CM_MIN = 0.01
BURN = 3 * 3600.0


def _mix(d):
    """Row-stochastic co-evoked-species matrix with diagonal d."""
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# A: response matrix (rows: responding species, columns: evoking species); c, g: Lomax scale (s) and tail
# exponent per evoking species; m: exogenous base rate (per s); amp, peak: time-of-day shape; level: form,
# sd (log-sd), tau (s); cm: alarm-cluster law; sil: post-alarm silence (psi).
SPECS = {
    "dev/dataset_1": dict(seed=51, A=[[.30, .10, .00], [.10, .25, .05], [.00, .15, .30]], c=[4, 9, 6], g=[.5, .7, .6],
                          m=[.0021, .0020, .0021], amp=[.8, .6, .9], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          cm=dict(p=.25, law="poisson", nu=1.2, mix=_mix(.8), delay="exp", scale=.6),
                          sil=dict(form="exp", psi0=.2, kappa=100.0)),
    "dev/dataset_2": dict(seed=52, A=[[.45, .05, .05], [.05, .40, .10], [.10, .05, .40]], c=[3, 7, 14], g=[.4, .6, .8],
                          m=[.0016, .0017, .0015], amp=[.5, .7, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.55, tau=2400),
                          cm=dict(p=.22, law="geom", nmean=2.0, mix=_mix(.7), delay="unif"),
                          sil=dict(form="ramp", psi0=.3, d1=60.0, d2=360.0)),
    "dev/dataset_3": dict(seed=53, A=[[.20, .20, .00], [.05, .10, .05], [.15, .10, .25]], c=[5, 3.5, 11], g=[.6, .45, .75],
                          m=[.0024, .0026, .0022], amp=[.9, .9, .7], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          cm=dict(p=.28, law="fixed", nmax=4, mix=_mix(.85), delay="beta", a=2.0, b=3.0),
                          sil=dict(form="logistic", psi0=.1, mid=120.0, wid=30.0)),
    "hidden/dataset_1": dict(seed=5101, A=[[.35, .05, .10], [.10, .30, .00], [.05, .15, .25]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.0021, .0020, .0022], amp=[.7, .5, .8], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             cm=dict(p=.25, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5),
                             sil=dict(form="exp", psi0=.15, kappa=120.0)),
    "hidden/dataset_2": dict(seed=5102, A=[[.55, .05, .00], [.05, .45, .05], [.00, .05, .50]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.0014, .0015, .0014], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             cm=dict(p=.25, law="geom", nmean=2.5, mix=_mix(.8), delay="unif"),
                             sil=dict(form="ramp", psi0=.25, d1=90.0, d2=300.0)),
    "hidden/dataset_3": dict(seed=5103, A=[[.30, .15, .00], [.20, .35, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.0020, .0018, .0032], amp=[.9, .8, .6], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             cm=dict(p=.30, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0),
                             sil=dict(form="logistic", psi0=.1, mid=150.0, wid=40.0)),
    "hidden/dataset_4": dict(seed=5104, A=[[.15, .00, .05], [.05, .15, .00], [.00, .05, .20]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.0033, .0030, .0035], amp=[.6, .6, .6], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             cm=dict(p=.30, law="poisson", nu=1.0, mix=_mix(.85), delay="exp", scale=.8),
                             sil=dict(form="ramp", psi0=.05, d1=30.0, d2=200.0)),
    "hidden/dataset_5": dict(seed=5105, A=[[.30, .10, .00], [.10, .25, .10], [.00, .15, .30]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.0019, .0018, .0017], amp=[.3, .7, .9], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             cm=dict(p=.20, law="geom", nmean=1.8, mix=_mix(.6), delay="unif"),
                             sil=dict(form="exp", psi0=.35, kappa=200.0)),
    "hidden/dataset_6": dict(seed=5106, A=[[.05, .40, .00], [.00, .05, .40], [.40, .00, .05]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.0021, .0021, .0021], amp=[.8, .8, .8], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             cm=dict(p=.25, law="fixed", nmax=5, mix=_mix(.8), delay="exp", scale=.4),
                             sil=dict(form="logistic", psi0=.2, mid=240.0, wid=60.0)),
}


def psi(u, sil):
    """Silence factor u seconds after a disturbance (vectorised); 1 outside (0, U_SIL)."""
    u = np.asarray(u, float)
    if sil["form"] == "exp":
        k = sil["kappa"]
        r = (np.exp(-u / k) - np.exp(-U_SIL / k)) / (1.0 - np.exp(-U_SIL / k))
    elif sil["form"] == "ramp":
        r = np.clip((sil["d2"] - u) / (sil["d2"] - sil["d1"]), 0.0, 1.0)
    else:
        z = lambda x: 1.0 / (1.0 + np.exp((x - sil["mid"]) / sil["wid"]))
        r = (z(u) - z(U_SIL)) / (z(0.0) - z(U_SIL))
    v = 1.0 - (1.0 - sil["psi0"]) * np.clip(r, 0.0, 1.0)
    return np.where((u > 0.0) & (u < U_SIL), v, 1.0)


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


def silence_at(t, dist, sil):
    """Product of psi over the disturbances strictly before t and within U_SIL (dist sorted)."""
    lo = np.searchsorted(dist, t - U_SIL, side="left")
    hi = np.searchsorted(dist, t, side="left")
    if hi <= lo:
        return 1.0
    return float(np.prod(psi(t - dist[lo:hi], sil)))


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm, sil = spec["cm"], spec["sil"]
    # candidate exogenous calls of every species with their acceptance probability before silence
    cand_t, cand_i, cand_a = [], [], []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        cand_t.append(x); cand_i.append(np.full(n, i)); cand_a.append(lam / lam_max)
    ct = np.concatenate(cand_t); ci = np.concatenate(cand_i); ca = np.concatenate(cand_a)
    o = np.argsort(ct, kind="stable"); ct, ci, ca = ct[o], ci[o], ca[o]
    uu = rng.uniform(0.0, 1.0, len(ct))
    times, species, cause = [], [], []          # cause: 0 exogenous, 1 co-evoked, 2 vocal response
    dist = []                                   # disturbance times
    dstart = 0
    for t0, i, a, u in zip(ct, ci, ca, uu):
        if u >= a:
            continue
        while dstart < len(dist) and t0 - dist[dstart] >= U_SIL:
            dstart += 1
        fac = 1.0
        if dstart < len(dist):
            fac = float(np.prod(psi(t0 - np.asarray(dist[dstart:]), sil)))
        if u >= a * fac:
            continue
        times.append(t0); species.append(int(i)); cause.append(0)
        if rng.uniform() < cm["p"]:
            nf = cm_count(rng, cm)
            regs = rng.choice(D, nf, p=cm["mix"][i])
            for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                if t0 + dl < T_END:
                    times.append(t0 + dl); species.append(int(r)); cause.append(1)
            dist.append(t0)
    dist = np.asarray(dist)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    dls = lomax_delays(rng, spec["c"][j], spec["g"][j], nc)
                    acc = rng.uniform(0.0, 1.0, nc)
                    for dl, ua in zip(dls, acc):
                        tc = tk + dl
                        if tc < T_END and ua < silence_at(tc, dist, sil):
                            times.append(tc); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order], dist


def truth_record(spec, times, species, cause, dist):
    A = np.asarray(spec["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "response_fraction": [float((cause[species == i] == 2).mean()) for i in range(D)],
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(),
        "n_disturbances": int(len(dist)), "silence": spec["sil"],
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "coevoked": spec["cm"],
        "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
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
    times, species, cause, dist = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, species)
    rec = truth_record(spec, times, species, cause, dist)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, species, cause, dist = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, species)
            rec = dev_truth[ds] = truth_record(spec, times, species, cause, dist)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, species, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, species, cause, dist)
        print(f"{name:18s} calls={rec['n_calls']:6d} dist={rec['n_disturbances']:5d} "
              f"rho={rec['spectral_radius']:.3f} f={np.round(rec['response_fraction'], 3)} "
              f"co={np.round(rec['coevoked_share'], 3)}")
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
