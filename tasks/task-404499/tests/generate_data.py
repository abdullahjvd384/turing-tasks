"""Synthetic trade records for patient-order-reflexivity.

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
    u >= 30 s (jump / semimarkov: corr = P(no switch in u) >= 1 - u/tau, tau >= 1500 s; logou: see #393492's
    generator note, slope at most 0.714/1200 on the shipped sets). The level starts stationary (3 h burn-in).
  * Patience. Each exogenous decision is PATIENT with probability q_i (instrument of the decision), independently
    of everything else. An impatient decision executes when it arises. A patient decision draws a patience tau
    (law per instrument: exp / gamma / lognormal with the given mean) and waits for the first trade on its own
    instrument after it arose, whatever that trade's role; it then executes D seconds after that trade (it is
    RELEASED by that trade), D in [0.05, 3] s from a law per instrument (exp / unif / beta shapes). If no trade on
    its instrument occurs within tau, it executes when tau runs out (TIMED OUT). Patient decisions are exogenous:
    the releasing trade sets the time, not the existence, of the decision.
  * Bursts. Every decision (exogenous of any kind, or evoked) is a burst with probability p: its primary (first)
    trade is followed by n >= 1 later trades 0.01-2 s after it (law of n: 1 + Poisson(nu), geometric, or uniform
    on 1..nmax), on instruments drawn from row mix[i] (i = primary's instrument), with one delay shape. Later trades
    never lead bursts. Every trade of a decision has the decision's kind and cause.
  * Evocation. Every trade of instrument j (any role) evokes Poisson(B[i][j]) decisions on instrument i, whose
    primary trades follow at delays s with density g_j(s) ~ (1 + (s - 0.05)/c_j)^-(1 + gamma_j) on
    [0.05, 600.05] s (a truncated Lomax shifted by the 0.05-s reaction latency that releases share).
  The process is simulated event by event in true time (a heap of arrivals, patience expiries and trades), because
  a release depends on the actual trade times. Nothing exists before time 0; nothing after the end is recorded.

Truth (from the generating parameters and the simulated labels; nothing is fitted, the oracle plays no part):
  A = (I + M) B with M[i][k] = p E[n] mix[k][i]; its spectral radius; per instrument the realised share of
  endogenous trades (trades of evoked decisions) and of released trades (trades of released decisions).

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
T_END = N_DAYS * DAY
CUT = 600.0
LAT = 0.05                     # reaction latency: evoked primaries come 0.05-600.05 s after their parent
LEG_LO, LEG_HI = 0.01, 2.0
REL_LO, REL_HI = 0.05, 3.0
BURN = 3 * 3600.0
# role codes of a trade: kind of its decision + 4 if it is a later trade (leg) of the decision
ROLE_IMPATIENT, ROLE_TIMEOUT, ROLE_RELEASED, ROLE_EVOKED = 0, 1, 2, 3
LEG = 4
RELEASE_LOG = []                # number released by each releasing trade (diagnostic for facts.py; no random draws)


def mixmat(d, skew=0.0):
    """Row-stochastic burst-instrument matrix with diagonal d, off-diagonal mass split (0.5 + skew, 0.5 - skew)."""
    m = np.zeros((D, D))
    for i in range(D):
        m[i, i] = d
        m[i, (i + 1) % D] = (1 - d) * (0.5 + skew)
        m[i, (i + 2) % D] = (1 - d) * (0.5 - skew)
    return m.round(6).tolist()


def P(law, mean, **kw):
    return dict(law=law, mean=mean, **kw)


def R(shape, **kw):
    return dict(shape=shape, **kw)


SPECS = {
    "dev/dataset_1": dict(seed=74, B=[[.22, .06, .02], [.05, .20, .04], [.02, .08, .20]], c=[4, 8, 5], g=[.5, .7, .6],
                          m=[.0014, .0013, .0015], amp=[.5, .4, .6], peak=[15, 16, 14],
                          level=dict(form="jump", sd=.6, tau=1800),
                          burst=dict(p=.25, law="poisson", nu=1.8, mix=mixmat(.75, .1), delay=R("exp", scale=.5)),
                          q=[.45, .4, .5], patience=[P("exp", 300)] * 3, release=[R("exp", scale=.3)] * 3),
    "dev/dataset_2": dict(seed=75, B=[[.30, .04, .04], [.04, .26, .06], [.06, .04, .26]], c=[3, 7, 12], g=[.45, .6, .8],
                          m=[.0010, .0011, .0012], amp=[.5, .6, .4], peak=[16, 15, 17],
                          level=dict(form="logou", sd=.6, tau=2400),
                          burst=dict(p=.22, law="geom", mean=2.8, mix=mixmat(.7, -.15), delay=R("unif")),
                          q=[.55, .35, .5], patience=[P("gamma", 400, k=2), P("gamma", 200, k=2), P("gamma", 500, k=2)],
                          release=[R("unif")] * 3),
    "dev/dataset_3": dict(seed=76, B=[[.15, .12, .00], [.04, .08, .04], [.10, .06, .18]], c=[5, 3.5, 10], g=[.6, .45, .75],
                          m=[.0015, .0016, .0014], amp=[.6, .55, .5], peak=[14, 15, 16],
                          level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(p=.30, law="fixed", nmax=5, mix=mixmat(.8, .2), delay=R("beta", a=2, b=3)),
                          q=[.4, .6, .3], patience=[P("lognormal", 250, s=.8)] * 3,
                          release=[R("beta", a=1.5, b=4), R("exp", scale=.15), R("beta", a=3, b=2)]),
    "hidden/dataset_1": dict(seed=7401, B=[[.25, .04, .07], [.07, .22, .00], [.04, .11, .18]], c=[3, 6, 4], g=[.5, .7, .6],
                             m=[.0013, .0013, .0014], amp=[.6, .5, .55], peak=[15, 14, 16],
                             level=dict(form="jump", sd=.6, tau=2700),
                             burst=dict(p=.25, law="poisson", nu=2.0, mix=mixmat(.75, .15), delay=R("exp", scale=.5)),
                             q=[.5, .4, .55], patience=[P("exp", 300), P("exp", 240), P("exp", 420)],
                             release=[R("exp", scale=.2)] * 3),
    "hidden/dataset_2": dict(seed=7402, B=[[.38, .04, .00], [.04, .30, .04], [.00, .04, .34]], c=[2.5, 5, 12], g=[.42, .6, .85],
                             m=[.0009, .0010, .0009], amp=[.4, .6, .5], peak=[17, 16, 15],
                             level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(p=.22, law="geom", mean=2.8, mix=mixmat(.8, -.2), delay=R("unif")),
                             q=[.35, .55, .45], patience=[P("gamma", 500, k=2), P("gamma", 180, k=2), P("gamma", 360, k=2)],
                             release=[R("unif")] * 3),
    "hidden/dataset_3": dict(seed=7403, B=[[.22, .11, .00], [.15, .26, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
                             m=[.00125, .00107, .00185], amp=[.6, .6, .5], peak=[14, 15, 13],
                             level=dict(form="semimarkov", sd=.6, tau=1600),
                             burst=dict(p=.20, law="fixed", nmax=8, mix=mixmat(.6, .1), delay=R("beta", a=3, b=2)),
                             q=[.6, .45, .0], patience=[P("lognormal", 200, s=.8), P("lognormal", 450, s=.8), P("lognormal", 300, s=.8)],
                             release=[R("beta", a=1.5, b=4)] * 3),
    "hidden/dataset_4": dict(seed=7404, B=[[.11, .00, .04], [.04, .11, .00], [.00, .04, .15]], c=[5, 3, 7], g=[.6, .5, .7],
                             m=[.0020, .00185, .0021], amp=[.45, .45, .45], peak=[15, 15, 15],
                             level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(p=.35, law="poisson", nu=1.5, mix=mixmat(.85, -.1), delay=R("exp", scale=.8)),
                             q=[.3, .3, .35], patience=[P("exp", 150)] * 3,
                             release=[R("exp", scale=.5), R("beta", a=3, b=2), R("exp", scale=.5)]),
    "hidden/dataset_5": dict(seed=7405, B=[[.22, .07, .00], [.07, .18, .07], [.00, .11, .22]], c=[9, 2.5, 4], g=[.8, .45, .6],
                             m=[.0012, .0011, .0012], amp=[.3, .5, .6], peak=[12, 18, 15],
                             level=dict(form="logou", sd=.6, tau=2000),
                             burst=dict(p=.20, law="geom", mean=3.2, mix=mixmat(.6, .2), delay=R("unif")),
                             q=[.55, .6, .4], patience=[P("gamma", 600, k=2)] * 3,
                             release=[R("unif"), R("exp", scale=.15), R("beta", a=3, b=2)]),
    "hidden/dataset_6": dict(seed=7406, B=[[.04, .30, .00], [.00, .04, .30], [.30, .00, .04]], c=[2.2, 6, 16], g=[.45, .65, .88],
                             m=[.0010, .0010, .0010], amp=[.55, .55, .55], peak=[16, 16, 16],
                             level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=6, mix=mixmat(.8, 0), delay=R("exp", scale=.4)),
                             q=[.45, .45, .45], patience=[P("lognormal", 400, s=1.0)] * 3,
                             release=[R("exp", scale=.3)] * 3),
}


def level_path(rng, lev):
    """Piecewise-constant level on [0, T_END): (breakpoints starting at 0, values), mean 1."""
    form, sd, tau = lev["form"], lev["sd"], lev["tau"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt) + 1
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = rng.normal(0.0, sd)
        z = rng.normal(0.0, sd * np.sqrt(1 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + z[k]
        s0 = int(BURN / dt)
        return np.arange(n - s0) * dt, np.exp(x[s0:] - 0.5 * sd * sd)
    br = [-BURN]
    while br[-1] < T_END:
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
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["mean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def legs_mean(bl):
    """Mean number of later trades per decision (zero when the decision is not a burst)."""
    m = {"poisson": 1 + bl.get("nu", 0.0), "geom": bl.get("mean", 0.0), "fixed": (1 + bl.get("nmax", 0)) / 2}[bl["law"]]
    return bl["p"] * m


def legs_var(bl):
    """Variance of the number of later trades per decision (zero when not a burst)."""
    if bl["law"] == "poisson":
        m1, m2 = 1 + bl["nu"], bl["nu"] + (1 + bl["nu"]) ** 2
    elif bl["law"] == "geom":
        m1 = bl["mean"]; m2 = (1 - 1 / m1) * m1 * m1 + m1 * m1     # var (1-p)/p^2 + mean^2
    else:
        k = np.arange(1, bl["nmax"] + 1); m1, m2 = k.mean(), (k * k).mean()
    p = bl["p"]
    return p * m2 - (p * m1) ** 2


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


def patience_draw(rng, pl, n):
    if pl["law"] == "exp":
        return rng.exponential(pl["mean"], n)
    if pl["law"] == "gamma":
        return rng.gamma(pl["k"], pl["mean"] / pl["k"], n)
    s = pl["s"]
    return np.exp(rng.normal(np.log(pl["mean"]) - 0.5 * s * s, s, n))


def lomax_draw(rng, c, g, n):
    z = 1 - (1 + CUT / c) ** (-g)
    return LAT + c * ((1 - rng.uniform(size=n) * z) ** (-1 / g) - 1)


def simulate(spec, rng):
    """Event-driven simulation in true time. Returns (times rounded to ms, instruments, role codes), sorted."""
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    mix = np.asarray(bl["mix"], float)
    heap = []
    seq = 0
    for i in range(D):
        br, v = level_path(rng, spec["level"])
        lmax = v.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0, T_END, rng.poisson(lmax * T_END)))
        lam = v[np.searchsorted(br, x, side="right") - 1] * spec["m"][i] * \
            day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        x = x[rng.uniform(size=x.size) < lam / lmax]
        patient = rng.uniform(size=x.size) < spec["q"][i]
        tau = patience_draw(rng, spec["patience"][i], x.size)
        for t0, pa, ta in zip(x, patient, tau):
            if pa:
                heapq.heappush(heap, (t0, seq, 1, (i, float(ta))))
            else:
                heapq.heappush(heap, (t0, seq, 0, (i, ROLE_IMPATIENT, True)))
            seq += 1
    waiting = [dict() for _ in range(D)]
    times, inst, role = [], [], []
    while heap:
        t, _, typ, dat = heapq.heappop(heap)
        if t >= T_END:
            break
        if typ == 1:                                   # a patient decision arises and waits
            i, ta = dat
            waiting[i][seq] = True
            heapq.heappush(heap, (t + ta, seq + 1, 2, (i, seq)))
            seq += 2
            continue
        if typ == 2:                                   # its patience runs out
            i, wid = dat
            if waiting[i].pop(wid, None):
                heapq.heappush(heap, (t, seq, 0, (i, ROLE_TIMEOUT, True))); seq += 1
            continue
        i, kind, primary = dat                         # a trade
        times.append(t); inst.append(i); role.append(kind if primary else kind + LEG)
        if waiting[i]:                                 # releases every patient decision waiting on instrument i
            nw = len(waiting[i]); waiting[i].clear()
            RELEASE_LOG.append(nw)
            for dl in window_draw(rng, spec["release"][i], REL_LO, REL_HI, nw):
                heapq.heappush(heap, (t + dl, seq, 0, (i, ROLE_RELEASED, True))); seq += 1
        if primary and rng.uniform() < bl["p"]:
            n = legs_draw(rng, bl)
            for r, dl in zip(rng.choice(D, n, p=mix[i]), window_draw(rng, bl["delay"], LEG_LO, LEG_HI, n)):
                heapq.heappush(heap, (t + dl, seq, 0, (int(r), kind, False))); seq += 1
        for i2 in range(D):
            ne = rng.poisson(B[i2, i])
            if ne:
                for dl in lomax_draw(rng, spec["c"][i], spec["g"][i], ne):
                    heapq.heappush(heap, (t + dl, seq, 0, (i2, ROLE_EVOKED, True))); seq += 1
    times = np.round(np.asarray(times), 3); inst = np.asarray(inst, np.int64); role = np.asarray(role, np.int64)
    o = np.lexsort((inst, times))
    return times[o], inst[o], role[o]


def trade_matrix(spec):
    """Trade-level branching matrix A = (I + M) B."""
    bl = spec["burst"]
    M = legs_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth_record(spec, times, inst, role):
    A = trade_matrix(spec)
    kind = role % LEG
    share = lambda k: [float((kind[inst == i] == k).mean()) for i in range(D)]
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "endogenous_fraction": share(ROLE_EVOKED),
        "released_fraction": share(ROLE_RELEASED),
        "timed_out_fraction": share(ROLE_TIMEOUT),
        "leg_share": [float((role[inst == i] >= LEG).mean()) for i in range(D)],
        "n_trades": int(times.size), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "decision_matrix": spec["B"], "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"],
        "burst": spec["burst"], "patient_probability": spec["q"], "patience": spec["patience"],
        "release_delay": spec["release"], "base_rate": spec["m"], "amp": spec["amp"], "peak": spec["peak"],
        "seed": spec["seed"],
    }


def write_dataset(folder, times, inst, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(times, inst))


def run_one(name, out_dir, offset=0):
    spec = SPECS[name]
    times, inst, role = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, inst)
    rec = truth_record(spec, times, inst, role)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden, dev = {}, {}
    for name, spec in SPECS.items():
        times, inst, role = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, inst)
            rec = dev[ds] = truth_record(spec, times, inst, role)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, inst, prefix="hidden_")
            rec = hidden[ds] = truth_record(spec, times, inst, role)
        print(f"{name:18s} trades={rec['n_trades']:6d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['endogenous_fraction'], 3)} r={np.round(rec['released_fraction'], 3)} "
              f"to={np.round(rec['timed_out_fraction'], 3)}", flush=True)
    (out_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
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
