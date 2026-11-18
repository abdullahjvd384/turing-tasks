"""Synthetic trade records for superseded-reaction reflexivity (task 404488).

Per dataset: the trades of three instruments (labels 0, 1, 2) on one exchange that trades around the clock, a
continuous record of 30 days, trade times in seconds from 00:00 of the first day, rounded to the millisecond.

Generative model
  * Exogenous decisions on instrument i arise as a Cox process with intensity L_i(t) m_i s_i(t):
    s_i(t) = 1 + amp_i cos(2 pi (hour(t) - peak_i) / 24) (the same every day), L_i = C(t) D_i(t) a hidden activity
    level with mean 1: a common factor C shared by the three instruments times an instrument factor D_i; C, D_0, D_1,
    D_2 are mutually independent, exogenous (no trade influences them), D_0, D_1, D_2 have one law; the two factors'
    form (the same for C and D_i in a dataset) differs between datasets:
      jump        a fresh log-normal value at the events of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), constant on a 10-s grid
      semimarkov  gamma(3) regimes of mean length tau, a fresh log-normal value per regime
    Every factor is log-normal with the same law at every time and satisfies corr(X(t), X(t+u)) >= 1 - u/1200 for
    u >= 30 s (jump / semimarkov: corr = P(no switch in u) >= 1 - u/tau with tau >= 1300 s; logou: checked in
    solution/evidence/facts.txt). The common share sd_C^2 / (sd_C^2 + sd_D^2) of the log-variance is the correlation
    of two instruments' log levels. The factors start stationary (3 h burn-in); no trade or decision exists before 0.
  * Bursts. Every decision (exogenous or evoked) is a burst with probability p: its primary (first) trade is
    followed by n further trades (legs), 1 <= n <= 12 (law of n: 1 + Poisson(nu), geometric with the given mean or
    uniform on 1..nmax, each truncated at 12), 0.01-2 s after the primary in true time, instruments drawn
    independently from row mix[i] (i = the primary's instrument), delays from one shape on the window. Legs never
    lead bursts. Every trade of a decision has the decision's cause (exogenous or evoked).
  * Evocation with supersession. Every trade x of instrument j, whatever its role, has potential reactions:
    Poisson(B[i][j]) decisions on instrument i, at delays from g_j, a truncated Lomax shifted by the 0.05-s
    reaction latency (density ~ (1 + (s - 0.05)/c_j)^-(1 + gamma_j) on [0.05, 600.05] s).
  * Imperfect recognition (cuts). Every trade on instrument j after the first is a cut with probability 1 - delta
    if its decision differs from the previous trade's on j, and with probability eps if it is the same decision; the
    draw is made at the trade's time, independently of everything else given that comparison (recog = eps, delta of
    the dataset, the same for the three instruments; stated eps <= 0.5, delta <= 0.15). A trade x of instrument j is
    LIVE until 0.05 s after the first later cut on instrument j (its supersession; infinite if none). A potential
    reaction whose time comes when its parent is no longer live is abandoned (it never happens). The process is
    simulated event by event in true time: every trade pushes its legs and potential reactions onto a heap; a popped
    reaction is dropped if its parent is no longer live. The record does not mark cuts.

Truth (from the generating parameters and the simulated latent structure; nothing is fitted, the oracle plays no
part):
  A = (I + M) B with M[i][k] = p E[n] mix[k][i] (the potential trade-level branching matrix: endogenous trades per
  parent trade that stays live over the whole delay support), its spectral radius; per instrument the realised
  share of endogenous trades and the realised abandoned share, the mean over the instrument's trades x of
  1 - G_j(e_x - t_x), e_x the end of x's liveness (infinite if never superseded), G_j the distribution function
  of g_j. Also recorded (not graded): the recognition errors and the realised misread counts.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]      all development and hidden files + ground_truth.json
  python generate_data.py <out_dir> --only NAME --seed-offset K   one specification, seed + 1000 K, with truth.json
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
N_DAYS = 30
CUT = 600.0
LAT = 0.05                     # reaction latency: reactions come 0.05-600.05 s after their parent
LEG_LO, LEG_HI = 0.01, 2.0
BURN = 3 * 3600.0
NLEG_MAX = 12
EXO, EVO = 0, 1


def R(shape, **kw):
    return dict(shape=shape, **kw)


def M3(*rows):
    return [list(r) for r in rows]


SHIP = {
    "dev/dataset_1": dict(seed=4901, days=N_DAYS, B=[[0.2025, 0.0405, 0.0304], [0.0506, 0.1721, 0.0405], [0.0304, 0.0506, 0.1923]], c=[2.5, 9, 17], g=[0.85, 0.6, 0.43],
        m=[0.0015, 0.0014, 0.0016], amp=[0.5, 0.4, 0.55], peak=[15, 16, 14], level=dict(common=dict(form="jump", sd=0.558, tau=1500), idio=dict(form="jump", sd=0.455, tau=1500)),
        recog=dict(eps=0.18, delta=0.05),
        burst=dict(p=0.44, law="geom", mean=3.5, mix=M3((0.76, 0.14, 0.1), (0.12, 0.74, 0.14), (0.1, 0.14, 0.76)),
                   delay=R('exp', scale=0.5))),
    "dev/dataset_2": dict(seed=4902, days=N_DAYS, B=[[0.18, 0.03, 0.04], [0.04, 0.2, 0.03], [0.05, 0.04, 0.16]], c=[15, 2.2, 6], g=[0.45, 0.9, 0.65],
        m=[0.00132, 0.00141, 0.00141], amp=[0.45, 0.55, 0.5], peak=[16, 15, 17], level=dict(common=dict(form="logou", sd=0.495, tau=2100), idio=dict(form="logou", sd=0.495, tau=2100)),
        recog=dict(eps=0.28, delta=0.09),
        burst=dict(p=0.48, law="poisson", nu=2.6, mix=M3((0.8, 0.12, 0.08), (0.1, 0.7, 0.2), (0.15, 0.1, 0.75)),
                   delay=R('unif'))),
    "dev/dataset_3": dict(seed=4903, days=N_DAYS, B=[[0.1388, 0.0434, 0.0173], [0.1041, 0.1214, 0.0347], [0.0867, 0.0347, 0.1301]], c=[3, 12, 19], g=[0.8, 0.5, 0.42],
        m=[0.00143, 0.00116, 0.00125], amp=[0.55, 0.5, 0.45], peak=[14, 15, 16], level=dict(common=dict(form="semimarkov", sd=0.58, tau=1600), idio=dict(form="semimarkov", sd=0.426, tau=1600)),
        recog=dict(eps=0.1, delta=0.11),
        burst=dict(p=0.4, law="fixed", nmax=9, mix=M3((0.7, 0.2, 0.1), (0.15, 0.65, 0.2), (0.08, 0.12, 0.8)),
                   delay=R('beta', a=2, b=3))),
    "hidden/dataset_1": dict(seed=49011, days=N_DAYS, B=[[0.1972, 0.0394, 0.0296], [0.0493, 0.1676, 0.0394], [0.0296, 0.0493, 0.1873]], c=[2.4, 8, 18], g=[0.85, 0.6, 0.42],
        m=[0.00138, 0.00128, 0.00138], amp=[0.5, 0.45, 0.55], peak=[15, 14, 16], level=dict(common=dict(form="jump", sd=0.573, tau=1400), idio=dict(form="jump", sd=0.468, tau=1400)),
        recog=dict(eps=0.2, delta=0.06),
        burst=dict(p=0.45, law="geom", mean=3.6, mix=M3((0.78, 0.12, 0.1), (0.1, 0.72, 0.18), (0.12, 0.13, 0.75)),
                   delay=R('exp', scale=0.45))),
    "hidden/dataset_2": dict(seed=49012, days=N_DAYS, B=[[0.1782, 0.0297, 0.0396], [0.0396, 0.198, 0.0297], [0.0495, 0.0396, 0.1584]], c=[16, 2.2, 6], g=[0.45, 0.9, 0.65],
        m=[0.00135, 0.00146, 0.00146], amp=[0.45, 0.6, 0.5], peak=[16, 15, 17], level=dict(common=dict(form="logou", sd=0.509, tau=2100), idio=dict(form="logou", sd=0.509, tau=2100)),
        recog=dict(eps=0.32, delta=0.1),
        burst=dict(p=0.5, law="poisson", nu=2.5, mix=M3((0.82, 0.1, 0.08), (0.12, 0.72, 0.16), (0.1, 0.15, 0.75)),
                   delay=R('unif'))),
    "hidden/dataset_3": dict(seed=49013, days=N_DAYS, B=[[0.1375, 0.043, 0.0172], [0.1031, 0.1203, 0.0344], [0.0859, 0.0344, 0.1289]], c=[3, 12, 20], g=[0.8, 0.5, 0.4],
        m=[0.0013, 0.00104, 0.00113], amp=[0.5, 0.55, 0.45], peak=[14, 15, 16], level=dict(common=dict(form="semimarkov", sd=0.619, tau=1700), idio=dict(form="semimarkov", sd=0.405, tau=1700)),
        recog=dict(eps=0.12, delta=0.04),
        burst=dict(p=0.4, law="fixed", nmax=9, mix=M3((0.7, 0.18, 0.12), (0.15, 0.68, 0.17), (0.1, 0.2, 0.7)),
                   delay=R('beta', a=2, b=3))),
    "hidden/dataset_4": dict(seed=49014, days=N_DAYS, B=[[0.1335, 0.0267, 0.0267], [0.0356, 0.1691, 0.089], [0.0267, 0.1068, 0.1513]], c=[20, 2, 9], g=[0.4, 0.85, 0.55],
        m=[0.00175, 0.0014, 0.00151], amp=[0.4, 0.5, 0.55], peak=[15, 16, 14], level=dict(common=dict(form="jump", sd=0.534, tau=1300), idio=dict(form="jump", sd=0.483, tau=1300)),
        recog=dict(eps=0.38, delta=0.03),
        burst=dict(p=0.42, law="poisson", nu=3.0, mix=M3((0.65, 0.2, 0.15), (0.1, 0.8, 0.1), (0.12, 0.18, 0.7)),
                   delay=R('exp', scale=0.3))),
    "hidden/dataset_5": dict(seed=49015, days=N_DAYS, B=[[0.1818, 0.0574, 0.0383], [0.0478, 0.1531, 0.0574], [0.0383, 0.0574, 0.1435]], c=[18, 2.5, 5], g=[0.42, 0.8, 0.7],
        m=[0.00122, 0.00138, 0.0013], amp=[0.55, 0.45, 0.5], peak=[13, 15, 17], level=dict(common=dict(form="logou", sd=0.597, tau=2100), idio=dict(form="logou", sd=0.438, tau=2100)),
        recog=dict(eps=0.25, delta=0.12),
        burst=dict(p=0.38, law="geom", mean=4.5, mix=M3((0.72, 0.14, 0.14), (0.16, 0.7, 0.14), (0.1, 0.1, 0.8)),
                   delay=R('unif'))),
    "hidden/dataset_6": dict(seed=49016, days=N_DAYS, B=[[0.1078, 0.0231, 0.0924], [0.0231, 0.1155, 0.077], [0.0154, 0.0231, 0.1463]], c=[4, 15, 2.2], g=[0.7, 0.45, 0.9],
        m=[0.00094, 0.00103, 0.00119], amp=[0.5, 0.4, 0.6], peak=[16, 14, 15], level=dict(common=dict(form="semimarkov", sd=0.573, tau=1600), idio=dict(form="semimarkov", sd=0.468, tau=1600)),
        recog=dict(eps=0.15, delta=0.08),
        burst=dict(p=0.45, law="fixed", nmax=10, mix=M3((0.75, 0.1, 0.15), (0.12, 0.74, 0.14), (0.18, 0.12, 0.7)),
                   delay=R('exp', scale=0.4))),
}
SPECS = SHIP


def level_path(rng, lev, t_end):
    form, sd, tau = lev["form"], lev["sd"], lev["tau"]
    if form == "logou":
        dt = 10.0
        n = int((t_end + BURN) / dt) + 1
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = rng.normal(0.0, sd)
        z = rng.normal(0.0, sd * np.sqrt(1 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + z[k]
        s0 = int(BURN / dt)
        return np.arange(n - s0) * dt, np.exp(x[s0:] - 0.5 * sd * sd)
    br = [-BURN]
    while br[-1] < t_end:
        br.append(br[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    br = np.asarray(br[:-1])
    v = np.exp(rng.normal(0.0, sd, br.size) - 0.5 * sd * sd)
    k0 = np.searchsorted(br, 0.0, side="right") - 1
    br, v = br[k0:].copy(), v[k0:]
    br[0] = 0.0
    return br, v


def day_shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2 * np.pi * (hour - peak) / 24.0)


def legs_draw(rng, bl):
    if bl["law"] == "poisson":
        while True:
            n = 1 + int(rng.poisson(bl["nu"]))
            if n <= NLEG_MAX:
                return n
    if bl["law"] == "geom":
        while True:                       # geometric truncated at NLEG_MAX
            n = int(rng.geometric(1.0 / bl["mean"]))
            if n <= NLEG_MAX:
                return n
    return int(rng.integers(1, bl["nmax"] + 1))


def legs_pmf(bl):
    """Exact law of the number of further trades of a burst (n = 1..NLEG_MAX), after truncation."""
    n = np.arange(1, NLEG_MAX + 1, dtype=float)
    if bl["law"] == "poisson":
        k = n - 1
        lp = k * np.log(bl["nu"]) - bl["nu"] - np.array([np.sum(np.log(np.arange(1, int(x) + 1))) for x in k])
        w = np.exp(lp)
    elif bl["law"] == "geom":
        p = 1.0 / bl["mean"]
        w = p * (1 - p) ** (n - 1)
    else:
        w = (n <= bl["nmax"]).astype(float)
    return w / w.sum()


def legs_mean(bl):
    """Mean number of further trades per decision (zero when the decision is not a burst)."""
    return bl["p"] * float(np.sum(np.arange(1, NLEG_MAX + 1) * legs_pmf(bl)))


def window_draw(rng, sh, lo, hi, n):
    w = hi - lo
    if sh["shape"] == "exp":
        s = sh["scale"]
        x = -s * np.log(1 - rng.uniform(size=n) * (1 - np.exp(-w / s)))
    elif sh["shape"] == "unif":
        x = rng.uniform(0, w, n)
    else:
        x = w * rng.beta(sh["a"], sh["b"], n)
    return lo + x


def lomax_draw(rng, c, g, n):
    z = 1 - (1 + CUT / c) ** (-g)
    return LAT + c * ((1 - rng.uniform(size=n) * z) ** (-1 / g) - 1)


def lomax_cdf(s, c, g):
    """P(delay <= s) for the shifted truncated Lomax (s may be inf)."""
    s = np.clip(np.asarray(s, float) - LAT, 0.0, CUT)
    z = 1 - (1 + CUT / c) ** (-g)
    return (1 - (1 + s / c) ** (-g)) / z


def simulate(spec, rng):
    """Event-driven simulation in true time. Returns per-trade arrays (sorted by rounded time)."""
    t_end = spec["days"] * DAY
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    mix = np.asarray(bl["mix"], float)
    heap = []
    seq = 0
    ndec = 0
    cbr, cv = level_path(rng, spec["level"]["common"], t_end)      # common factor C, shared by the three pairs
    for i in range(D):
        br, v = level_path(rng, spec["level"]["idio"], t_end)      # pair factor D_i: L_i = C D_i
        lmax = cv.max() * v.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0, t_end, rng.poisson(lmax * t_end)))
        lam = (cv[np.searchsorted(cbr, x, side="right") - 1] * v[np.searchsorted(br, x, side="right") - 1]
               * spec["m"][i] * day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        x = x[rng.uniform(size=x.size) < lam / lmax]
        for t0 in x:
            heapq.heappush(heap, (float(t0), seq, i, EXO, True, ndec, -1))
            seq += 1; ndec += 1
    times, inst, kind, isleg, dec, parent = [], [], [], [], [], []
    sup = []                       # supersession time of each trade (inf while live)
    live = [[] for _ in range(D)]  # trades still live on each instrument (since the last print read as new)
    lastdec = [-1] * D             # decision of the previous print on each instrument
    eps, delta = spec["recog"]["eps"], spec["recog"]["delta"]
    rekey = []                     # was the print read as a new parent?
    nmis = [0, 0, 0, 0]            # same decision: prints, misread as new; other decision: prints, read as continuing
    nlost = 0
    while heap:
        t, _, i, k, primary, d, par = heapq.heappop(heap)
        if t >= t_end:
            break
        if par >= 0 and sup[par] + LAT <= t:   # parent superseded at least 0.05 s ago: reaction abandoned
            nlost += 1
            continue
        x = len(times)
        times.append(t); inst.append(i); kind.append(k); isleg.append(not primary); dec.append(d); parent.append(par)
        sup.append(np.inf)
        u = rng.uniform()                           # recognition draw of this print (one per print)
        if lastdec[i] < 0:
            new = True                              # first print on the instrument: nothing is live before it
        elif lastdec[i] == d:
            new = bool(u < eps)                     # a child of the previous print's parent misread as new
            nmis[0] += 1; nmis[1] += new
        else:
            new = bool(u >= delta)                  # another parent misread as the previous one continuing
            nmis[2] += 1; nmis[3] += not new
        rekey.append(new)
        lastdec[i] = d
        if new:
            for y in live[i]:
                sup[y] = t
            live[i] = [x]
        else:
            live[i].append(x)
        if primary and rng.uniform() < bl["p"]:
            n = legs_draw(rng, bl)
            for r, dl in zip(rng.choice(D, n, p=mix[i]), window_draw(rng, bl["delay"], LEG_LO, LEG_HI, n)):
                heapq.heappush(heap, (t + dl, seq, int(r), k, False, d, -1)); seq += 1
        for i2 in range(D):
            ne = rng.poisson(B[i2, i])
            for dl in lomax_draw(rng, spec["c"][i], spec["g"][i], ne):
                heapq.heappush(heap, (t + dl, seq, i2, EVO, True, ndec, x)); seq += 1; ndec += 1
    times = np.asarray(times)
    out = dict(t=times, inst=np.asarray(inst, np.int64), kind=np.asarray(kind, np.int64),
               leg=np.asarray(isleg, bool), dec=np.asarray(dec, np.int64), parent=np.asarray(parent, np.int64),
               sup=np.asarray(sup), rekey=np.asarray(rekey, bool), nmis=nmis, nlost=nlost)
    return out


def trade_matrix(spec):
    bl = spec["burst"]
    M = legs_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth_record(spec, sim):
    A = trade_matrix(spec)
    t, inst, kind = sim["t"], sim["inst"], sim["kind"]
    surv = sim["sup"] + LAT - t
    q = []
    for j in range(D):
        sel = inst == j
        q.append(float(np.mean(1.0 - lomax_cdf(surv[sel], spec["c"][j], spec["g"][j]))))
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "endogenous_fraction": [float((kind[inst == i] == EVO).mean()) for i in range(D)],
        "abandoned_share": q,
        "leg_share": [float(sim["leg"][inst == i].mean()) for i in range(D)],
        "n_trades": int(t.size), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "abandoned_reactions": int(sim["nlost"]),
        "recognition": spec["recog"],
        "misreads": {"same_decision_prints": sim["nmis"][0], "misread_as_new": sim["nmis"][1],
                     "other_decision_prints": sim["nmis"][2], "read_as_continuing": sim["nmis"][3]},
        "decision_matrix": spec["B"], "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"],
        "burst": spec["burst"], "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"],
        "days": spec["days"], "seed": spec["seed"],
    }


def write_dataset(folder, sim, days, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    tr = np.round(sim["t"], 3)
    o = np.lexsort((sim["inst"], tr))
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{days * DAY:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(tr[o], sim["inst"][o]))


def run_one(name, out_dir, offset=0):
    spec = SPECS[name]
    sim = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir).resolve()
    write_dataset(out, sim, spec["days"])
    rec = truth_record(spec, sim)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir).resolve()
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        sim = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, sim, spec["days"])
            rec = dev[ds] = truth_record(spec, sim)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, sim, spec["days"], prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, sim)
        print(f"{name:18s} trades={rec['n_trades']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} q={np.round(rec['abandoned_share'], 3)}", flush=True)
    (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(Path(dev_truth_path).resolve(), "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = only = None
    off = 0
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
        print(json.dumps(run_one(only, args[0], off))[:400])
    else:
        main(args[0], dev)
