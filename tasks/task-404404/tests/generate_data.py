"""Synthetic counter-singing records for listener-pool-dispersion.

Generative model (per dataset: three interspecifically territorial songbird species i = 0, 1, 2 at one autonomous
recorder, one continuous record of 6 days in the early breeding season, song onsets in seconds from 00:00 of the first
day, millisecond resolution):

  * Census: species i has n_i territorial males within hearing range of the recorder and of each other (n_i in
    {1, 2}, fixed for the record; written to census.csv). Neighbours out of range are not part of the model.
  * Spontaneous songs of male k of species i: a Cox process with intensity a_ik(t) * (m_i / n_i) * s_i(hour of day), so the
    species sings at rate m_i on average. s_i is a dawn-peaked daily shape (the same every day, mean 1 over the day):
        s_i(h) proportional to f + d * day(h) + exp(-dist(h, h_dawn)^2 / (2 w^2)) + e * exp(-dist(h, h_dusk)^2 / 2),
    day(h) a smooth plateau from 06 to 19 h, dist the circular distance in hours; the night floor f is 0.01.
    a_ik(t) is a hidden activity level of the male (singing motivation), min(a*, 2.0) for a* of mean 1, exogenous, independent between males,
    started stationary; the species' spontaneous intensity is the sum over its males. Forms: jump (a fresh log-normal level at the events of a Poisson process, mean spacing tau), logou (exp of
    a stationary Ornstein-Uhlenbeck process, correlation time tau, exact on a 10-s grid), semimarkov (gamma(shape 3)
    regimes with mean tau, a fresh log-normal level per regime). With the cap every form used satisfies corr(a_ik(t), a_ik(t + u)) >= 1 - u/1500
    and sd(a_ik) <= 0.6 x its mean (generated 0.49-0.59).
  * Salience: every song that is sung has a salience nu, i.i.d. from a law with mean 1 and support in [0, 3] whose form
    differs between datasets (two-point, scaled beta, three-point, truncated log-normal); variances are closed forms.
  * Answers: each of the M_ij = n_i - [i == j] males of species i that hear a species-j song (the singer does not answer
    itself) answers it at most once, independently, with probability nu q_ij, after a delay of 1.5 s (the stimulus song is over) plus a draw from the
    truncated Lomax density g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)) on [0, 120] s. Answers are songs and can
    be answered in turn. So A_ij = M_ij q_ij is the expected number of species-i answers to a species-j song.
  * Busy period: after each song onset the male is busy for d = 2 s + Exponential(mean 0.5 s) (a song of about 1-1.5 s plus a pause), drawn
    independently for every song; a song (spontaneous or an answer) whose intended onset falls in the busy period is sung at its end
    (keeping its cause); a male holds at most one such waiting song, so a further song intended while one is waiting
    merges into it (is not sung). So no male starts two songs less than 2 s apart.
  * Every song sung between the start and the end of the record is recorded; none exists before time 0.

The simulation is event-driven in time order, so every song carries its cause and, if it is an answer, the song it
answers. Ground truth: the realised answer matrix (species-i answers received by the recorded species-j songs divided by
the number of recorded species-j songs; it excludes the answers that would have started after the end of the record, which
the generating A counts), its spectral radius, the realised share of answers among the
recorded songs of each species, and the variance of the salience law (closed form). The generating A is kept as
generating_matrix for reference only. Nothing is fitted. All randomness comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces
every file byte for byte.

usage: python generate_data.py OUT_DIR [--dev-truth FILE] [--only NAME --seed-offset K]
  writes OUT_DIR/environment/data/dataset_{1,2,3}/, OUT_DIR/tests/data/hidden_{1..6}/ and
  OUT_DIR/tests/data/ground_truth.json; --only writes one specification (seed + 1000 K) with its truth.json.
"""
import heapq
import json
import math
import sys
from pathlib import Path

import numpy as np

NSP = 3
DAY = 86400.0
T_END = 6 * DAY
LATENCY = 1.5
SUPPORT = 120.0
DEAD = 2.0
WARMUP = 3 * 3600.0
NU_TOP = 3.0
FLOOR = 0.01
LEVEL_CAP = 2.0                  # a male's level never exceeds 2.0
BUSY_MEAN = 0.5                  # busy period after each onset: DEAD + Exponential(mean BUSY_MEAN) s

# n: census; A: expected answers (rows: answering species, columns: singing species; zero where M_ij = 0);
# c, g: Lomax scale (s) and tail exponent per singing species; m: spontaneous rate of the species per s;
# dawn: (hour of the dawn peak, width w in h), day: plateau height d, dusk: height e (at 19.5 h);
# act: activity level (form, log-sd, tau s); sal: salience law.
SPECS = {
    "dev/dataset_1": dict(seed=41, n=[2, 1, 2], A=[[.24, .18, .14], [.10, .00, .10], [.14, .18, .24]],
                          c=[2.5, 4, 3], g=[1.0, 1.2, .9], m=[0.02325, 0.02250, 0.02175], dawn=[(5.5, 1.3), (5.0, 1.4), (6.0, 1.2)],
                          day=[.15, .20, .12], dusk=[.30, .20, .35], act=("jump", .6, 1800), sal=("two", .25, 2.4)),
    "dev/dataset_2": dict(seed=42, n=[1, 2, 1], A=[[.00, .13, .12], [.18, .26, .16], [.12, .13, .00]],
                          c=[2, 3.5, 5], g=[.85, 1.1, 1.3], m=[0.02325, 0.02100, 0.02325], dawn=[(6.0, 1.3), (5.5, 1.2), (6.5, 1.5)],
                          day=[.18, .14, .20], dusk=[.25, .30, .20], act=("logou", .55, 2400), sal=("beta", .5)),
    "dev/dataset_3": dict(seed=43, n=[2, 2, 1], A=[[.22, .14, .16], [.14, .24, .16], [.10, .10, .00]],
                          c=[3, 2, 4.5], g=[1.05, .9, 1.25], m=[0.02175, 0.02175, 0.02400], dawn=[(5.0, 1.4), (5.5, 1.3), (6.0, 1.3)],
                          day=[.16, .16, .18], dusk=[.30, .25, .30], act=("semimarkov", .65, 2000), sal=("lnorm", .8, 2.8)),
    "hidden/dataset_1": dict(seed=4101, n=[1, 1, 1], A=[[.00, .18, .15], [.16, .00, .18], [.15, .16, .00]],
                             c=[2, 3, 2.5], g=[.9, 1.2, 1.0], m=[0.02400, 0.02325, 0.02475], dawn=[(5.5, 1.3), (6.0, 1.4), (5.0, 1.3)],
                             day=[.15, .18, .14], dusk=[.30, .25, .35], act=("jump", .6, 2700), sal=("two", .2, 2.5)),
    "hidden/dataset_2": dict(seed=4102, n=[1, 1, 2], A=[[.00, .13, .12], [.13, .00, .12], [.18, .20, .26]],
                             c=[1.5, 3, 5], g=[.82, 1.0, 1.3], m=[0.02400, 0.02400, 0.02100], dawn=[(6.5, 1.5), (6.0, 1.3), (5.5, 1.2)],
                             day=[.20, .16, .14], dusk=[.20, .30, .30], act=("logou", .65, 3000), sal=("beta", .35)),
    "hidden/dataset_3": dict(seed=4103, n=[2, 1, 1], A=[[.26, .20, .18], [.10, .00, .13], [.10, .13, .00]],
                             c=[2.5, 2, 4], g=[1.1, .85, 1.2], m=[0.02100, 0.02400, 0.02400], dawn=[(5.0, 1.3), (5.5, 1.4), (5.0, 1.2)],
                             day=[.14, .18, .16], dusk=[.35, .25, .30], act=("semimarkov", .6, 1600),
                             sal=("three", (.2, 1.0, 2.6), (.4, .4, .2))),
    "hidden/dataset_4": dict(seed=4104, n=[1, 2, 2], A=[[.00, .14, .12], [.18, .24, .16], [.16, .16, .22]],
                             c=[3, 2, 3.5], g=[1.0, .9, 1.1], m=[0.02475, 0.02100, 0.02100], dawn=[(6.0, 1.4), (6.0, 1.3), (6.0, 1.3)],
                             day=[.16, .16, .16], dusk=[.30, .30, .30], act=("jump", .55, 1500), sal=("lnorm", .9, 3.0)),
    "hidden/dataset_5": dict(seed=4105, n=[2, 2, 1], A=[[.24, .14, .16], [.14, .22, .18], [.10, .10, .00]],
                             c=[4.5, 1.5, 2.5], g=[1.3, .85, 1.0], m=[0.02250, 0.02250, 0.02550], dawn=[(5.0, 1.2), (6.5, 1.5), (5.5, 1.3)],
                             day=[.12, .20, .16], dusk=[.35, .20, .30], act=("logou", .6, 2000), sal=("two", .3, 2.2)),
    "hidden/dataset_6": dict(seed=4106, n=[1, 2, 1], A=[[.00, .13, .13], [.18, .22, .18], [.13, .13, .00]],
                             c=[1.5, 3, 6], g=[.8, 1.05, 1.35], m=[0.02400, 0.02100, 0.02400], dawn=[(5.5, 1.3), (5.5, 1.3), (5.5, 1.3)],
                             day=[.16, .16, .16], dusk=[.30, .30, .30], act=("semimarkov", .7, 3600), sal=("beta", .3)),
}


def listeners(n):
    return np.array([[n[i] - (1 if i == j else 0) for j in range(NSP)] for i in range(NSP)])


# ---------------------------------------------------------------- salience laws (mean 1, support in [0, 3])
def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _ln_moment(s, b, r):
    """E[X^r | X <= b], X log-normal(0, s)."""
    return math.exp(0.5 * r * r * s * s) * _phi((math.log(b) - r * s * s) / s) / _phi(math.log(b) / s)


def salience_law(sal):
    """(variance, maximum, E nu^4 / (E nu^2)^2) of the mean-1 law."""
    k = sal[0]
    if k in ("two", "three"):
        if k == "two":
            lo, hi = sal[1], sal[2]
            ph = (1.0 - lo) / (hi - lo)
            v, w = np.array([lo, hi]), np.array([1 - ph, ph])
        else:
            v, w = np.asarray(sal[1], float), np.asarray(sal[2], float)
        assert abs(float(w @ v) - 1.0) < 1e-12 and abs(w.sum() - 1.0) < 1e-12
        m2 = float(w @ v ** 2)
        return m2 - 1.0, float(v.max()), float(w @ v ** 4) / m2 ** 2
    if k == "beta":                      # nu = 3 Beta(a, 2a): E nu^r = 3^r prod_{s<r} (a + s) / (3a + s)
        a = sal[1]
        m = [1.0]
        for r in range(1, 5):
            m.append(m[-1] * NU_TOP * (a + r - 1) / (3.0 * a + r - 1))
        return m[2] - 1.0, NU_TOP, m[4] / m[2] ** 2
    if k == "lnorm":                     # log-normal(0, s) truncated at b, rescaled to mean 1 (max b / m1)
        s, b = sal[1], sal[2]
        m1 = _ln_moment(s, b, 1)
        m2 = _ln_moment(s, b, 2) / m1 ** 2
        return m2 - 1.0, b / m1, _ln_moment(s, b, 4) / m1 ** 4 / m2 ** 2
    raise ValueError(k)


def salience_draw(rng, sal):
    k = sal[0]
    if k == "two":
        lo, hi = sal[1], sal[2]
        return hi if rng.random() < (1.0 - lo) / (hi - lo) else lo
    if k == "three":
        return float(np.asarray(sal[1], float)[rng.choice(3, p=sal[2])])
    if k == "beta":
        return NU_TOP * rng.beta(sal[1], 2.0 * sal[1])
    s, b = sal[1], sal[2]
    x = rng.normal(0.0, s)
    while x > math.log(b):
        x = rng.normal(0.0, s)
    return math.exp(x) / _ln_moment(s, b, 1)


# ---------------------------------------------------------------- activity level, daily shape, delays
def activity(rng, form, sd, tau):
    """Mean-1 piecewise-constant level on [0, T_END): (breakpoints starting at 0, values)."""
    if form == "logou":
        dt = 10.0
        n = int((T_END + WARMUP) / dt)
        a = math.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        z = rng.normal(0.0, sd * math.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + z[k]
        k0 = int(WARMUP / dt)
        return np.arange(n - k0) * dt, np.minimum(np.exp(x[k0:] - 0.5 * sd * sd), LEVEL_CAP)
    bp = [-WARMUP]
    while bp[-1] < T_END:
        bp.append(bp[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    bp = np.asarray(bp[:-1])
    val = np.minimum(np.exp(sd * rng.normal(size=len(bp)) - 0.5 * sd * sd), LEVEL_CAP)
    k0 = np.searchsorted(bp, 0.0, side="right") - 1
    bp, val = bp[k0:].copy(), val[k0:]
    bp[0] = 0.0
    return bp, val


def _circ(h, c):
    d = np.abs(h - c) % 24.0
    return np.minimum(d, 24.0 - d)


def raw_shape(h, dawn, day, dusk):
    plateau = 1.0 / (1.0 + np.exp(-(h - 6.0) / 0.5)) / (1.0 + np.exp(-(19.0 - h) / 0.5))
    return (FLOOR + day * plateau + np.exp(-_circ(h, dawn[0]) ** 2 / (2.0 * dawn[1] ** 2))
            + dusk * np.exp(-_circ(h, 19.5) ** 2 / 2.0))


def daily(h, dawn, day, dusk):
    grid = (np.arange(24 * 60) + 0.5) / 60.0
    return raw_shape(h, dawn, day, dusk) / raw_shape(grid, dawn, day, dusk).mean()


def lomax(rng, c, g):
    z = 1.0 - (1.0 + SUPPORT / c) ** (-g)
    return c * ((1.0 - rng.random() * z) ** (-1.0 / g) - 1.0)


# ---------------------------------------------------------------- simulation
def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    n = spec["n"]
    M = listeners(n)
    assert np.all((M == 0) <= (A == 0)), "A must vanish where nobody can answer"
    q = np.where(M > 0, A / np.maximum(M, 1), 0.0)
    _, top, _ = salience_law(spec["sal"])
    assert top * q.max() <= 1.0, "answer probabilities must stay below 1"
    heap = []                                   # (time, tie, species, male, cause, parent index or -1)
    tie = 0
    for i in range(NSP):
        sh = lambda x: daily((x % DAY) / 3600.0, spec["dawn"][i], spec["day"][i], spec["dusk"][i])
        peak = float(sh(np.linspace(0, DAY, 2881)).max())
        for mm in range(n[i]):                   # every male has his own activity level and rate m_i / n_i
            bp, val = activity(rng, *spec["act"])
            rate = spec["m"][i] / n[i]
            top_rate = val.max() * rate * peak * 1.001
            x = np.sort(rng.uniform(0.0, T_END, rng.poisson(top_rate * T_END)))
            lam = val[np.searchsorted(bp, x, side="right") - 1] * rate * sh(x)
            for t0 in x[rng.random(len(x)) < lam / top_rate]:
                heapq.heappush(heap, (float(t0), tie, i, mm, 0, -1)); tie += 1
    busy = [[-1e9] * n[i] for i in range(NSP)]   # end of each male's current busy period
    times, sp, cause, parent, male, was_held = [], [], [], [], [], []
    held_set = set()
    delayed = [0, 0, 0, 0]                      # delayed spontaneous, delayed answers, merged spontaneous, merged answers
    pending = [[False] * n[i] for i in range(NSP)]
    while heap:
        t, _, j, mm, cs, pa = heapq.heappop(heap)
        held_now = _ in held_set
        if held_now:
            pending[j][mm] = False                # the waiting song is due now
        if t < busy[j][mm] - 1e-9:                # the male is still busy with his previous song
            if pending[j][mm] or held_now:        # a song already waits: this one merges into it (is not sung)
                delayed[2 if cs == 0 else 3] += 1
                continue
            delayed[0 if cs == 0 else 1] += 1     # he starts this song when the busy period ends
            if busy[j][mm] < T_END:
                heapq.heappush(heap, (busy[j][mm], tie, j, mm, cs, pa)); held_set.add(tie); tie += 1
                pending[j][mm] = True
            continue
        busy[j][mm] = t + DEAD + rng.exponential(BUSY_MEAN)
        me = len(times)
        times.append(t); sp.append(j); cause.append(cs); parent.append(pa); male.append(mm); was_held.append(held_now)
        nu = salience_draw(rng, spec["sal"])
        for i in range(NSP):
            for lm in range(n[i]):
                if i == j and lm == mm:
                    continue
                if rng.random() < nu * q[i, j]:
                    ta = t + LATENCY + lomax(rng, spec["c"][j], spec["g"][j])
                    if ta < T_END:
                        heapq.heappush(heap, (ta, tie, i, lm, 2, me)); tie += 1
    times = np.round(np.asarray(times), 3); sp = np.asarray(sp); cause = np.asarray(cause); parent = np.asarray(parent)
    # realised answers per recorded song: R[i, j] = species-i answers to species-j songs / recorded species-j songs
    realised = np.zeros((NSP, NSP))
    np.add.at(realised, (sp[cause == 2], sp[parent[cause == 2]]), 1.0)
    realised /= np.maximum(np.bincount(sp, minlength=NSP), 1)[None, :]
    order = np.lexsort((sp, times))
    simulate.latent = (parent, np.asarray(male), np.asarray(was_held), order)   # development diagnostics only
    return times[order], sp[order], cause[order], delayed, realised


def truth_record(spec, times, sp, cause, delayed, realised):
    A = np.asarray(spec["A"], float)
    var, top, kurt = salience_law(spec["sal"])
    M = listeners(spec["n"])
    hours = (times % DAY) / 3600.0
    grid = (np.arange(48) + 0.5) / 2.0
    half_hour = [float(max(daily(np.linspace(a, a + 0.5, 61), spec["dawn"][i], spec["day"][i], spec["dusk"][i]).max()
                         / daily(np.linspace(a, a + 0.5, 61), spec["dawn"][i], spec["day"][i], spec["dusk"][i]).min()
                         for a in np.arange(0, 24, 0.25))) for i in range(NSP)]
    return {
        # scored: the realised mean number of species-i answers per recorded species-j song (answers that would start after
        # the end of the record are not recorded; A, the expected number, counts them)
        "response_matrix": realised.tolist(),
        "spectral_radius": float(max(abs(np.linalg.eigvals(realised)))),
        "generating_matrix": A.tolist(), "generating_spectral_radius": float(max(abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[sp == i] == 2).mean()) for i in range(NSP)],
        # closed forms rounded to 12 decimals: libm's exp / erf differ in the last bits between platforms
        "salience_variance": round(var, 12),
        "salience_max": round(top, 12), "salience_kurtosis_ratio": round(kurt, 12),
        "census": list(spec["n"]), "answer_probability_max": round(top * float((A / np.maximum(M, 1)).max()), 12),
        "delayed_spontaneous": int(delayed[0]), "delayed_answers": int(delayed[1]), "merged_spontaneous": int(delayed[2]), "merged_answers": int(delayed[3]),
        "night_share": float(((hours >= 22) | (hours < 3)).mean()),
        "shape_max_ratio_half_hour": [round(x, 6) for x in half_hour],
        "n_calls": int(len(times)), "n_by_species": np.bincount(sp, minlength=NSP).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "activity": list(spec["act"]), "salience": list(spec["sal"]),
        "base_rate": spec["m"], "dawn": spec["dawn"], "day": spec["day"], "dusk": spec["dusk"], "seed": spec["seed"],
    }


def write_dataset(folder, times, sp, census, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}census.csv", "w", newline="\n") as fh:
        fh.write("species,individuals\n")
        for i, k in enumerate(census):
            fh.write(f"{i},{k}\n")
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        fh.writelines(f"{t:.3f},{r}\n" for t, r in zip(times, sp))


def run_one(name, out_dir, offset=0):
    """One specification with seed + 1000 * offset, written as a development-style folder with its truth."""
    spec = SPECS[name]
    times, sp, cause, sup, real = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, sp, spec["n"])
    rec = truth_record(spec, times, sp, cause, sup, real)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        times, sp, cause, sup, real = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, sp, spec["n"])
            rec = dev[ds] = truth_record(spec, times, sp, cause, sup, real)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, sp, spec["n"], prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, times, sp, cause, sup, real)
        print(f"{name:18s} calls={rec['n_calls']:6d} rho={rec['spectral_radius']:.3f} V={rec['salience_variance']:.3f} "
              f"census={rec['census']} f={np.round(rec['response_fraction'], 3)}")
    (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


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
        sys.exit("usage: python generate_data.py OUT_DIR [--dev-truth FILE] [--only NAME --seed-offset K]")
    if only:
        print(json.dumps(run_one(only, args[0], off))[:400])
    else:
        main(args[0], dev)
