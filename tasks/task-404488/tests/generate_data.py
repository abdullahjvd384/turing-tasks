"""Synthetic trade records for superseded-reaction reflexivity (task 404488).

Per dataset: the trades of three instruments (labels 0, 1, 2) on one exchange that trades around the clock, a
continuous record of 30 days, trade times in seconds from 00:00 of the first day, rounded to the millisecond.

Generative model
  * Exogenous decisions on instrument i arise as a Cox process with intensity L_i(t) m_i s_i(t):
    s_i(t) = 1 + amp_i cos(2 pi (hour(t) - peak_i) / 24) (the same every day), L_i a hidden activity level with
    mean 1, exogenous, independent between instruments, one law for the three; its form differs between datasets:
      jump        a fresh log-normal value at the events of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), constant on a 10-s grid
      semimarkov  gamma(3) regimes of mean length tau, a fresh log-normal value per regime
    Every form is log-normal with the same law at every time and satisfies corr(L(t), L(t+u)) >= 1 - u/1200 for
    u >= 30 s (jump / semimarkov: corr = P(no switch in u) >= 1 - u/tau with tau >= 1500 s; logou: checked in
    solution/evidence/facts.txt). The level starts stationary (3 h burn-in); no trade or decision exists before 0.
  * Bursts. Every decision (exogenous or evoked) is a burst with probability p: its primary (first) trade is
    followed by n further trades (legs), 1 <= n <= 12 (law of n: 1 + Poisson(nu), geometric with the given mean or
    uniform on 1..nmax, each truncated at 12), 0.01-2 s after the primary in true time, instruments drawn
    independently from row mix[i] (i = the primary's instrument), delays from one shape on the window. Legs never
    lead bursts. Every trade of a decision has the decision's cause (exogenous or evoked).
  * Evocation with supersession. Every trade x of instrument j, whatever its role, has potential reactions:
    Poisson(B[i][j]) decisions on instrument i, at delays from g_j, a truncated Lomax shifted by the 0.05-s
    reaction latency (density ~ (1 + (s - 0.05)/c_j)^-(1 + gamma_j) on [0.05, 600.05] s). x is LIVE until 0.05 s
    after the first later trade on instrument j that belongs to a DIFFERENT decision (its supersession); trades of
    the same decision never supersede each other. A potential reaction whose time comes when its parent is no
    longer live is abandoned (it never happens). The process is simulated event by event in true time: every trade
    pushes its legs and potential reactions onto a heap; a popped reaction is dropped if its parent is no longer
    live.

Truth (from the generating parameters and the simulated latent structure; nothing is fitted, the oracle plays no
part):
  A = (I + M) B with M[i][k] = p E[n] mix[k][i] (the potential trade-level branching matrix: endogenous trades per
  parent trade that stays live over the whole delay support), its spectral radius; per instrument the realised
  share of endogenous trades and the realised abandoned share, the mean over the instrument's trades x of
  1 - G_j(e_x - t_x), e_x the end of x's liveness (infinite if never superseded), G_j the distribution function
  of g_j.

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
    "dev/dataset_1": dict(seed=4881, days=N_DAYS, B=[[.26, .06, .04], [.07, .22, .05], [.03, .08, .24]], c=[5, 9, 4], g=[.55, .6, .7],
                          m=[0.00221, 0.00204, 0.00230], amp=[.5, .4, .55], peak=[15, 16, 14], level=dict(form="jump", sd=.6, tau=2400),
                          burst=dict(p=.27, law="poisson", nu=1.8, mix=M3((.75, .15, .10), (.12, .78, .10), (.10, .20, .70)),
                                     delay=R("exp", scale=.5))),
    "dev/dataset_2": dict(seed=4882, days=N_DAYS, B=[[.30, .05, .03], [.18, .24, .04], [.14, .06, .22]], c=[10, 4, 7], g=[.5, .7, .55],
                          m=[0.00213, 0.00178, 0.00195], amp=[.45, .55, .5], peak=[16, 15, 17], level=dict(form="logou", sd=.65, tau=2700),
                          burst=dict(p=.23, law="geom", mean=2.8, mix=M3((.80, .12, .08), (.10, .70, .20), (.15, .10, .75)),
                                     delay=R("unif"))),
    "dev/dataset_3": dict(seed=4883, days=N_DAYS, B=[[.17, .08, .02], [.10, .22, .08], [.03, .12, .15]], c=[3, 14, 6], g=[.8, .45, .6],
                          m=[0.00204, 0.00187, 0.00195], amp=[.55, .5, .45], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(p=.31, law="fixed", nmax=6, mix=M3((.70, .20, .10), (.15, .65, .20), (.08, .12, .80)),
                                     delay=R("beta", a=2, b=3))),
    "hidden/dataset_1": dict(seed=48801, days=N_DAYS, B=[[.28, .05, .04], [.06, .24, .06], [.04, .07, .26]], c=[6, 8, 4], g=[.55, .6, .7],
                             m=[0.00221, 0.00213, 0.00230], amp=[.5, .45, .55], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=2400),
                             burst=dict(p=.27, law="poisson", nu=1.8, mix=M3((.78, .12, .10), (.10, .72, .18), (.12, .13, .75)),
                                        delay=R("exp", scale=.5))),
    "hidden/dataset_2": dict(seed=48802, days=N_DAYS, B=[[.34, .04, .03], [.05, .30, .05], [.03, .06, .28]], c=[12, 6, 16], g=[.45, .6, .42],
                             m=[0.00187, 0.00204, 0.00178], amp=[.45, .6, .5], peak=[16, 15, 17], level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(p=.22, law="geom", mean=2.8, mix=M3((.82, .10, .08), (.12, .76, .12), (.10, .15, .75)),
                                        delay=R("unif"))),
    "hidden/dataset_3": dict(seed=48803, days=N_DAYS, B=[[.18, .03, .02], [.20, .16, .04], [.16, .05, .14]], c=[3, 9, 5], g=[.8, .5, .65],
                             m=[0.00230, 0.00161, 0.00178], amp=[.5, .55, .45], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.6, tau=1800),
                             burst=dict(p=.30, law="fixed", nmax=6, mix=M3((.70, .18, .12), (.15, .68, .17), (.10, .20, .70)),
                                        delay=R("beta", a=2, b=3))),
    "hidden/dataset_4": dict(seed=48804, days=N_DAYS, B=[[.14, .03, .03], [.04, .20, .14], [.03, .16, .18]], c=[2.5, 4, 10], g=[.85, .7, .5],
                             m=[0.00255, 0.00204, 0.00213], amp=[.4, .5, .55], peak=[15, 16, 14], level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(p=.33, law="poisson", nu=1.5, mix=M3((.65, .20, .15), (.10, .80, .10), (.12, .18, .70)),
                                        delay=R("exp", scale=.3))),
    "hidden/dataset_5": dict(seed=48805, days=N_DAYS, B=[[.24, .08, .06], [.07, .22, .08], [.05, .09, .20]], c=[15, 3, 7], g=[.42, .75, .6],
                             m=[0.00195, 0.00221, 0.00213], amp=[.55, .45, .5], peak=[13, 15, 17], level=dict(form="logou", sd=.7, tau=2000),
                             burst=dict(p=.20, law="geom", mean=3.2, mix=M3((.72, .14, .14), (.16, .70, .14), (.10, .10, .80)),
                                        delay=R("unif"))),
    "hidden/dataset_6": dict(seed=48806, days=N_DAYS, B=[[.16, .04, .18], [.03, .18, .15], [.02, .04, .24]], c=[6, 12, 3.5], g=[.6, .45, .8],
                             m=[0.00170, 0.00178, 0.00221], amp=[.5, .4, .6], peak=[16, 14, 15], level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=8, mix=M3((.75, .10, .15), (.12, .74, .14), (.18, .12, .70)),
                                        delay=R("exp", scale=.4))),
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
    for i in range(D):
        br, v = level_path(rng, spec["level"], t_end)
        lmax = v.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0, t_end, rng.poisson(lmax * t_end)))
        lam = v[np.searchsorted(br, x, side="right") - 1] * spec["m"][i] * \
            day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        x = x[rng.uniform(size=x.size) < lam / lmax]
        for t0 in x:
            heapq.heappush(heap, (float(t0), seq, i, EXO, True, ndec, -1))
            seq += 1; ndec += 1
    times, inst, kind, isleg, dec, parent = [], [], [], [], [], []
    sup = []                       # supersession time of each trade (inf while live)
    live = [[] for _ in range(D)]  # trades of the latest decision on each instrument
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
        if live[i] and dec[live[i][0]] != d:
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
               sup=np.asarray(sup), nlost=nlost)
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
