"""Prototype generator for #404488 (decision-level supersession of reactions). Bench specs only.

Model
  * Exogenous decisions on instrument i: Cox process L_i(t) m_i s_i(t), s_i a daily cosine shape, L_i a hidden
    mean-1 level (jump / logou / semimarkov), independent between instruments.
  * Bursts: every decision is a burst with probability p; its primary (first) trade is followed by n >= 1 later trades
    (legs) 0.01-2 s after it, instruments from mix[primary instrument]. Legs never lead bursts. Every trade of a
    decision has the decision's cause.
  * Evocation with supersession: every trade x of instrument j (any role) has potential reactions: Poisson(B[i][j])
    decisions on instrument i at delays from the truncated Lomax g_j shifted by a 0.05-s latency (support
    0.05-600.05 s). A potential reaction is executed only if x is still LIVE at its time; x stops being live
    (is superseded) at the first later trade on instrument j that belongs to a DIFFERENT decision. Trades of the
    same decision never supersede each other.
Truth: A = (I + M) B (per trade not superseded within the kernel support), rho(A), realised endogenous share,
realised abandoned share q_j = mean over j-trades of 1 - G_j(S_x - t_x) (S_x the supersession time, inf if never).
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
CUT = 600.0
LAT = 0.05
LEG_LO, LEG_HI = 0.01, 2.0
BURN = 3 * 3600.0
NLEG_MAX = 12
EXO, EVO = 0, 1


def mixmat(d, skew=0.0):
    m = np.zeros((D, D))
    for i in range(D):
        m[i, i] = d
        m[i, (i + 1) % D] = (1 - d) * (0.5 + skew)
        m[i, (i + 2) % D] = (1 - d) * (0.5 - skew)
    return m.round(6).tolist()


def R(shape, **kw):
    return dict(shape=shape, **kw)


BENCH = {
    "b1": dict(seed=9101, days=21, B=[[.30, .06, .02], [.05, .26, .04], [.02, .08, .24]], c=[6, 10, 4], g=[.5, .6, .7],
               m=[.0028, .0026, .0030], amp=[.5, .4, .5], peak=[15, 16, 14], level=dict(form="jump", sd=.6, tau=2400),
               burst=dict(p=.28, law="poisson", nu=1.8, mix=mixmat(.75, .1), delay=R("exp", scale=.5))),
    "b2": dict(seed=9102, days=21, B=[[.36, .04, .04], [.04, .32, .06], [.06, .04, .30]], c=[12, 5, 16], g=[.45, .6, .42],
               m=[.0022, .0024, .0022], amp=[.5, .6, .4], peak=[16, 15, 17], level=dict(form="logou", sd=.6, tau=2400),
               burst=dict(p=.25, law="geom", mean=2.8, mix=mixmat(.8, -.15), delay=R("unif"))),
    "b3": dict(seed=9103, days=21, B=[[.18, .14, .00], [.06, .12, .06], [.12, .06, .22]], c=[3, 8, 5], g=[.8, .5, .65],
               m=[.0030, .0032, .0028], amp=[.5, .55, .5], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.65, tau=2000),
               burst=dict(p=.32, law="fixed", nmax=6, mix=mixmat(.7, .2), delay=R("beta", a=2, b=3))),
    "b4": dict(seed=9104, days=21, B=[[.20, .04, .03], [.22, .14, .05], [.18, .05, .12]], c=[8, 3, 14], g=[.55, .75, .45],
               m=[.0030, .0022, .0024], amp=[.45, .5, .4], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=3000),
               burst=dict(p=.25, law="poisson", nu=1.5, mix=mixmat(.65, .1), delay=R("exp", scale=.3))),
}


def M3(*rows):
    return [list(r) for r in rows]


SHIP = {
    "dev/dataset_1": dict(seed=4881, days=21, B=[[.26, .06, .04], [.07, .22, .05], [.03, .08, .24]], c=[5, 9, 4], g=[.55, .6, .7],
                          m=[.0026, .0024, .0027], amp=[.5, .4, .55], peak=[15, 16, 14], level=dict(form="jump", sd=.6, tau=2400),
                          burst=dict(p=.27, law="poisson", nu=1.8, mix=M3((.75, .15, .10), (.12, .78, .10), (.10, .20, .70)),
                                     delay=R("exp", scale=.5))),
    "dev/dataset_2": dict(seed=4882, days=21, B=[[.30, .05, .03], [.18, .24, .04], [.14, .06, .22]], c=[10, 4, 7], g=[.5, .7, .55],
                          m=[.0025, .0021, .0023], amp=[.45, .55, .5], peak=[16, 15, 17], level=dict(form="logou", sd=.65, tau=2700),
                          burst=dict(p=.23, law="geom", mean=2.8, mix=M3((.80, .12, .08), (.10, .70, .20), (.15, .10, .75)),
                                     delay=R("unif"))),
    "dev/dataset_3": dict(seed=4883, days=21, B=[[.17, .08, .02], [.10, .22, .08], [.03, .12, .15]], c=[3, 14, 6], g=[.8, .45, .6],
                          m=[.0024, .0022, .0023], amp=[.55, .5, .45], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.65, tau=2000),
                          burst=dict(p=.31, law="fixed", nmax=6, mix=M3((.70, .20, .10), (.15, .65, .20), (.08, .12, .80)),
                                     delay=R("beta", a=2, b=3))),
    "hidden/dataset_1": dict(seed=48801, days=21, B=[[.28, .05, .04], [.06, .24, .06], [.04, .07, .26]], c=[6, 8, 4], g=[.55, .6, .7],
                             m=[.0026, .0025, .0027], amp=[.5, .45, .55], peak=[15, 14, 16], level=dict(form="jump", sd=.6, tau=2400),
                             burst=dict(p=.27, law="poisson", nu=1.8, mix=M3((.78, .12, .10), (.10, .72, .18), (.12, .13, .75)),
                                        delay=R("exp", scale=.5))),
    "hidden/dataset_2": dict(seed=48802, days=21, B=[[.34, .04, .03], [.05, .30, .05], [.03, .06, .28]], c=[12, 6, 16], g=[.45, .6, .42],
                             m=[.0022, .0024, .0021], amp=[.45, .6, .5], peak=[16, 15, 17], level=dict(form="logou", sd=.65, tau=3000),
                             burst=dict(p=.22, law="geom", mean=2.8, mix=M3((.82, .10, .08), (.12, .76, .12), (.10, .15, .75)),
                                        delay=R("unif"))),
    "hidden/dataset_3": dict(seed=48803, days=21, B=[[.18, .03, .02], [.20, .16, .04], [.16, .05, .14]], c=[3, 9, 5], g=[.8, .5, .65],
                             m=[.0027, .0019, .0021], amp=[.5, .55, .45], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.6, tau=1800),
                             burst=dict(p=.30, law="fixed", nmax=6, mix=M3((.70, .18, .12), (.15, .68, .17), (.10, .20, .70)),
                                        delay=R("beta", a=2, b=3))),
    "hidden/dataset_4": dict(seed=48804, days=21, B=[[.14, .03, .03], [.04, .20, .14], [.03, .16, .18]], c=[2.5, 4, 10], g=[.85, .7, .5],
                             m=[.0030, .0024, .0025], amp=[.4, .5, .55], peak=[15, 16, 14], level=dict(form="jump", sd=.55, tau=1500),
                             burst=dict(p=.33, law="poisson", nu=1.5, mix=M3((.65, .20, .15), (.10, .80, .10), (.12, .18, .70)),
                                        delay=R("exp", scale=.3))),
    "hidden/dataset_5": dict(seed=48805, days=21, B=[[.24, .08, .06], [.07, .22, .08], [.05, .09, .20]], c=[15, 3, 7], g=[.42, .75, .6],
                             m=[.0023, .0026, .0025], amp=[.55, .45, .5], peak=[13, 15, 17], level=dict(form="logou", sd=.7, tau=2000),
                             burst=dict(p=.20, law="geom", mean=3.2, mix=M3((.72, .14, .14), (.16, .70, .14), (.10, .10, .80)),
                                        delay=R("unif"))),
    "hidden/dataset_6": dict(seed=48806, days=21, B=[[.16, .04, .18], [.03, .18, .15], [.02, .04, .24]], c=[6, 12, 3.5], g=[.6, .45, .8],
                             m=[.0020, .0021, .0026], amp=[.5, .4, .6], peak=[16, 14, 15], level=dict(form="semimarkov", sd=.7, tau=3600),
                             burst=dict(p=.25, law="fixed", nmax=8, mix=M3((.75, .10, .15), (.12, .74, .14), (.18, .12, .70)),
                                        delay=R("exp", scale=.4))),
}
BENCH_G = {k + "g": dict(v, seed=v["seed"] + 50, g=[.6, .6, .6]) for k, v in BENCH.items()}
SPECS = dict(BENCH)
SPECS.update(BENCH_G)
SPECS.update(SHIP)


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
    levgrid = np.zeros((D, int(np.ceil(t_end / 60.0))))
    for i in range(D):
        br, v = level_path(rng, spec["level"], t_end)
        gmid = (np.arange(levgrid.shape[1]) + 0.5) * 60.0
        levgrid[i] = v[np.searchsorted(br, gmid, side="right") - 1]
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
               sup=np.asarray(sup), nlost=nlost, levgrid=levgrid)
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
    return o


def run_one(name, out_dir, offset=0, save_latent=False):
    spec = SPECS[name]
    sim = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    o = write_dataset(out, sim, spec["days"])
    rec = truth_record(spec, sim)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    if save_latent:
        np.savez(out / "latent.npz", **{k: (v[o] if isinstance(v, np.ndarray) and v.ndim == 1 else v)
                                        for k, v in sim.items()},
                 order=o)
    return rec


if __name__ == "__main__":
    name, out = sys.argv[1], sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    rec = run_one(name, out, off, save_latent=True)
    print(name, rec["n_trades"], rec["n_by_instrument"], "rho", round(rec["spectral_radius"], 3),
          "f", np.round(rec["endogenous_fraction"], 3), "q", np.round(rec["abandoned_share"], 3),
          "legs", np.round(rec["leg_share"], 3), "lost", rec["abandoned_reactions"])
