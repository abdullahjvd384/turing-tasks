"""Kill-fast bench generator for #404499 (patient-order-reflexivity).

Model: #393492's trade process (Cox exogenous decisions with a hidden level and a daily shape, unlabelled bursts
after every decision whose trades inherit its cause, linear evocation with a truncated Lomax delay) plus PATIENT
exogenous decisions: a fraction q_i of the exogenous decisions on instrument i does not execute when it arises; it
waits for the first trade on instrument i after its arrival (any trade, whatever its role) and executes a delay D
after that trade (D on [0.05, 3] s), or, if no such trade comes within its patience tau, it executes when its
patience runs out. A released decision is exogenous: the releasing trade sets its timing, not its existence.

The process is simulated event by event in true time (a heap), because a release depends on the actual trade
times. Every trade carries its decision kind: X impatient exogenous, T patient timed out, R patient released,
E evoked; and whether it is the primary trade or a later trade (leg) of its decision.
"""
import heapq
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
L_CUT = 600.0
LEG_LO, LEG_HI = 0.01, 2.0
REL_LO, REL_HI = 0.05, 3.0
BURN = 3 * 3600.0


def mixmat(d, skew=0.0):
    """Row-stochastic matrix with diagonal d; off-diagonal split unequally by skew."""
    o = 1.0 - d
    m = np.zeros((D, D))
    for i in range(D):
        a, b = (i + 1) % D, (i + 2) % D
        m[i, i] = d
        m[i, a] = o * (0.5 + skew)
        m[i, b] = o * (0.5 - skew)
    return m


def level_path(rng, lev, T):
    form, sd, tau = lev["form"], lev["sd"], lev["tau"]
    if form == "logou":
        dt = 10.0
        n = int((T + BURN) / dt) + 1
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = rng.normal(0.0, sd)
        z = rng.normal(0.0, sd * np.sqrt(1 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + z[k]
        s0 = int(BURN / dt)
        return np.arange(n - s0) * dt, np.exp(x[s0:] - 0.5 * sd * sd)
    br = [-BURN]
    while br[-1] < T:
        br.append(br[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    br = np.array(br[:-1])
    v = np.exp(rng.normal(0.0, sd, br.size) - 0.5 * sd * sd)
    k0 = np.searchsorted(br, 0.0, side="right") - 1
    br, v = br[k0:].copy(), v[k0:]
    br[0] = 0.0
    return br, v


def day_shape(t, amp, peak):
    return 1.0 + amp * np.cos(2 * np.pi * ((t % DAY) / 3600.0 - peak) / 24.0)


def draw_n(rng, law):
    k = law["law"]
    if k == "poisson":
        return 1 + int(rng.poisson(law["nu"]))
    if k == "geom":
        return int(rng.geometric(1.0 / law["mean"]))
    return int(rng.integers(1, law["nmax"] + 1))


def mean_n(law):
    k = law["law"]
    return {"poisson": 1 + law.get("nu", 0), "geom": law.get("mean", 0), "fixed": (1 + law.get("nmax", 0)) / 2}[k]


def draw_window(rng, sh, lo, hi, n):
    w = hi - lo
    if sh["shape"] == "exp":
        s = sh["scale"]
        u = rng.uniform(size=n)
        x = -s * np.log(1 - u * (1 - np.exp(-w / s)))
    elif sh["shape"] == "unif":
        x = rng.uniform(0, w, n)
    else:
        x = w * rng.beta(sh["a"], sh["b"], n)
    return lo + x


def draw_patience(rng, pl, n):
    if pl["law"] == "exp":
        return rng.exponential(pl["mean"], n)
    if pl["law"] == "gamma":
        return rng.gamma(pl["k"], pl["mean"] / pl["k"], n)
    s = pl["s"]                                     # lognormal with the given mean
    return np.exp(rng.normal(np.log(pl["mean"]) - 0.5 * s * s, s, n))


def lomax(rng, c, g, n):
    z = 1 - (1 + L_CUT / c) ** (-g)
    return c * ((1 - rng.uniform(size=n) * z) ** (-1 / g) - 1)


def simulate(spec, rng, T):
    B = np.asarray(spec["B"], float)
    bl = spec["burst"]
    mix = np.asarray(bl["mix"], float)
    heap = []
    seq = 0
    # exogenous decision arrivals
    for i in range(D):
        br, v = level_path(rng, spec["level"], T)
        lmax = v.max() * spec["m"][i] * (1 + spec["amp"][i])
        x = np.sort(rng.uniform(0, T, rng.poisson(lmax * T)))
        lam = v[np.searchsorted(br, x, side="right") - 1] * spec["m"][i] * day_shape(x, spec["amp"][i], spec["peak"][i])
        x = x[rng.uniform(size=x.size) < lam / lmax]
        pat = rng.uniform(size=x.size) < spec["q"][i]
        tau = draw_patience(rng, spec["patience"][i], x.size)
        for t0, p, ta in zip(x, pat, tau):
            if p:
                heapq.heappush(heap, (t0, seq, 1, (i, float(ta)))); seq += 1          # patient arrival
            else:
                heapq.heappush(heap, (t0, seq, 0, (i, "X", 1, -1))); seq += 1         # impatient primary
    pending = [dict() for _ in range(D)]   # id -> expiry
    times, inst, kind, prim, link = [], [], [], [], []
    while heap:
        t, _, typ, dat = heapq.heappop(heap)
        if t >= T:
            break
        if typ == 1:                         # patient arrival: wait
            i, ta = dat
            pid = seq; seq += 1
            pending[i][pid] = t + ta
            heapq.heappush(heap, (t + ta, seq, 2, (i, pid))); seq += 1
            continue
        if typ == 2:                         # patience runs out
            i, pid = dat
            if pid in pending[i]:
                del pending[i][pid]
                heapq.heappush(heap, (t, seq, 0, (i, "T", 1, -1))); seq += 1
            continue
        # a trade
        i, kd, isprim, lk = dat
        k = len(times)
        times.append(t); inst.append(i); kind.append(kd); prim.append(isprim); link.append(lk)
        if pending[i]:                       # release every waiting patient decision on this instrument
            ids = list(pending[i].keys())
            pending[i].clear()
            for dl in draw_window(rng, spec["release"][i], REL_LO, REL_HI, len(ids)):
                heapq.heappush(heap, (t + dl, seq, 0, (i, "R", 1, k))); seq += 1
        if isprim and rng.uniform() < bl["p"]:
            n = draw_n(rng, bl)
            regs = rng.choice(D, n, p=mix[i])
            for r, dl in zip(regs, draw_window(rng, bl["delay"], LEG_LO, LEG_HI, n)):
                heapq.heappush(heap, (t + dl, seq, 0, (int(r), kd, 0, k))); seq += 1
        for i2 in range(D):
            ne = rng.poisson(B[i2, i])
            if ne:
                for dl in lomax(rng, spec["c"][i], spec["g"][i], ne):
                    heapq.heappush(heap, (t + dl, seq, 0, (i2, "E", 1, k))); seq += 1
    return (np.asarray(times), np.asarray(inst), np.asarray(kind), np.asarray(prim), np.asarray(link))


def truth(spec, times, inst, kind, prim):
    bl = spec["burst"]
    M = bl["p"] * mean_n(bl) * np.asarray(bl["mix"], float).T
    A = (np.eye(D) + M) @ np.asarray(spec["B"], float)
    out = dict(branching_matrix=A.round(12).tolist(),
               spectral_radius=round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
               endogenous_fraction=[float((kind[inst == i] == "E").mean()) for i in range(D)],
               released_fraction=[float((kind[inst == i] == "R").mean()) for i in range(D)],
               timeout_fraction=[float((kind[inst == i] == "T").mean()) for i in range(D)],
               leg_share=[float((prim[inst == i] == 0).mean()) for i in range(D)],
               n_trades=int(times.size), n_by_instrument=np.bincount(inst, minlength=D).tolist())
    return out


def write(folder, times, inst, T):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{T:.3f}\n")
    tr = np.round(times, 3)
    o = np.lexsort((inst, tr))
    with open(folder / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(tr[o], inst[o]))


B1 = dict(seed=7301, B=[[.22, .06, .02], [.05, .20, .04], [.02, .08, .20]], c=[4, 8, 5], g=[.5, .7, .6],
          m=[.0016, .0015, .0016], amp=[.6, .4, .7], peak=[15, 16, 14], level=dict(form="jump", sd=.6, tau=1800),
          burst=dict(p=.25, law="poisson", nu=1.8, mix=mixmat(.75, .1).tolist(), delay=dict(shape="exp", scale=.5)),
          q=[.5, .5, .5], patience=[dict(law="exp", mean=300)] * 3,
          release=[dict(shape="exp", scale=.3)] * 3)
B2 = dict(seed=7302, B=[[.30, .04, .04], [.04, .26, .06], [.06, .04, .26]], c=[3, 7, 12], g=[.45, .6, .8],
          m=[.0012, .0013, .0012], amp=[.5, .7, .4], peak=[16, 15, 17], level=dict(form="logou", sd=.6, tau=2400),
          burst=dict(p=.22, law="geom", mean=2.8, mix=mixmat(.7, -.15).tolist(), delay=dict(shape="unif")),
          q=[.6, .4, .55], patience=[dict(law="gamma", k=2, mean=400), dict(law="gamma", k=2, mean=200),
                                    dict(law="gamma", k=2, mean=600)],
          release=[dict(shape="unif")] * 3)
B3 = dict(seed=7303, B=[[.15, .12, .00], [.04, .08, .04], [.10, .06, .18]], c=[5, 3.5, 10], g=[.6, .45, .75],
          m=[.0018, .0019, .0016], amp=[.9, .8, .7], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.65, tau=2000),
          burst=dict(p=.30, law="fixed", nmax=5, mix=mixmat(.8, .2).tolist(), delay=dict(shape="beta", a=2, b=3)),
          q=[.45, .65, .35], patience=[dict(law="lognormal", s=.8, mean=250)] * 3,
          release=[dict(shape="beta", a=1.5, b=4)] * 3)
B4 = dict(seed=7304, B=[[.06, .28, .00], [.00, .06, .26], [.26, .00, .06]], c=[2.2, 6, 15], g=[.45, .65, .85],
          m=[.0015, .0015, .0015], amp=[.8, .8, .8], peak=[16, 16, 16], level=dict(form="jump", sd=.55, tau=3000),
          burst=dict(p=.25, law="poisson", nu=1.5, mix=mixmat(.65, 0).tolist(), delay=dict(shape="exp", scale=.4)),
          q=[.55, .55, .0], patience=[dict(law="exp", mean=500)] * 3,
          release=[dict(shape="exp", scale=1.0)] * 3)
SPECS = dict(b1=B1, b2=B2, b3=B3, b4=B4)

if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(SPECS)
    T = 30 * DAY
    for name in names:
        for off in (0,):
            spec = SPECS[name]
            res = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off), T)
            tr = truth(spec, *res[:3], res[3])
            folder = out / f"{name}"
            write(folder, res[0], res[1], T)
            (folder / "truth.json").write_text(json.dumps(tr, indent=1), encoding="utf-8")
            print(name, tr["n_trades"], tr["n_by_instrument"], "rho", round(tr["spectral_radius"], 3),
                  "f", np.round(tr["endogenous_fraction"], 3), "r", np.round(tr["released_fraction"], 3),
                  "to", np.round(tr["timeout_fraction"], 3), "leg", np.round(tr["leg_share"], 3), flush=True)
