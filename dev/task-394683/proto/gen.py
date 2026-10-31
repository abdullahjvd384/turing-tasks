"""Prototype generator: 393492's model plus trading plans (metaorders).

A trading PLAN is a sequence of decisions on one instrument. Its first decision is exogenous (Cox, level x shape)
or evoked by an earlier trade (Lomax kernel, B[i, j] plans per trade). After each decision the plan places its next
decision on the same instrument a GAP later (gap law per dataset, support [GAP_LO, GAP_HI] s, measured between the
primary trades), with a plan-length law per dataset. Each decision may be a burst (393492). Every trade of every
decision of a plan has the plan's cause (exogenous, or endogenous with the plan's evoking trade as parent).
Every trade evokes. Trade-level matrix A = (I + M) diag(E[K]) B.

cause codes: 0 exo primary, 1 exo follower, 2 endo primary, 3 endo follower; role: 0 plan start, 1 continuation.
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
W_BURST = 2.0
BURST_MIN = 0.01
BURST_SPAN = W_BURST - BURST_MIN
BURN = 3 * 3600.0
GAP_LO, GAP_HI = 30.0, 300.0
KMAX = 12


def _mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


SPECS = {
    "p1": dict(seed=101, B=[[.12, .04, .00], [.04, .10, .02], [.00, .05, .11]], c=[4, 9, 6], g=[.5, .7, .6],
               m=[.0006, .0006, .0006], amp=[.6, .4, .7], peak=[15, 16, 14], level=dict(form="jump", sd=.6, tau=1800),
               burst=dict(p=.25, law="poisson", nu=2.0, mix=_mix(.8), delay="exp", scale=.6),
               plan=dict(law="geom", q=.45, gap="gamma", gmean=90., gshape=6.)),
    "p2": dict(seed=102, B=[[.10, .02, .02], [.02, .08, .03], [.03, .02, .09]], c=[3, 7, 14], g=[.4, .6, .8],
               m=[.0005, .0006, .0005], amp=[.5, .7, .4], peak=[16, 15, 17], level=dict(form="logou", sd=.55, tau=2400),
               burst=dict(p=.20, law="geom", nmean=3.0, mix=_mix(.7), delay="unif"),
               plan=dict(law="fixed", kmax=4, gap="unif", glo=40., ghi=160.)),
    "p3": dict(seed=103, B=[[.08, .07, .00], [.02, .04, .02], [.05, .04, .09]], c=[5, 3.5, 11], g=[.6, .45, .75],
               m=[.0008, .0008, .0007], amp=[.9, .9, .7], peak=[14, 15, 16], level=dict(form="semimarkov", sd=.65, tau=2000),
               burst=dict(p=.30, law="fixed", nmax=5, mix=_mix(.85), delay="beta", a=2.0, b=3.0),
               plan=dict(law="geom", q=.35, gap="lognorm", gmed=60., gsd=.35)),
    "p4": dict(seed=104, B=[[.02, .15, .00], [.00, .02, .15], [.15, .00, .02]], c=[2.2, 6, 16], g=[.45, .65, .88],
               m=[.0006, .0006, .0006], amp=[.8, .8, .8], peak=[16, 16, 16], level=dict(form="semimarkov", sd=.7, tau=3600),
               burst=dict(p=.25, law="fixed", nmax=6, mix=_mix(.8), delay="exp", scale=.4),
               plan=dict(law="poisson", nu=.8, gap="gamma", gmean=150., gshape=4.)),
}


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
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


def burst_size(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def burst_mean(bl):
    return {"poisson": 1.0 + bl.get("nu", 0.0), "geom": bl.get("nmean", 0.0), "fixed": (1.0 + bl.get("nmax", 0)) / 2.0}[bl["law"]]


def burst_delays(rng, bl, n):
    if bl["delay"] == "exp":
        s = bl["scale"]
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-BURST_SPAN / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, BURST_SPAN, n)
    else:
        x = BURST_SPAN * rng.beta(bl["a"], bl["b"], n)
    return BURST_MIN + x


def plan_length(rng, pl):
    if pl["law"] == "geom":
        k = int(rng.geometric(1.0 - pl["q"]))
    elif pl["law"] == "poisson":
        k = 1 + int(rng.poisson(pl["nu"]))
    else:
        k = int(rng.integers(1, pl["kmax"] + 1))
    return min(k, KMAX)


def plan_mean(pl):
    if pl["law"] == "geom":
        q = pl["q"]
        return float(sum(min(k, KMAX) * (1 - q) * q ** (k - 1) for k in range(1, 400)))
    if pl["law"] == "poisson":
        from math import exp, factorial
        nu = pl["nu"]
        return float(sum(min(1 + n, KMAX) * exp(-nu) * nu ** n / factorial(n) for n in range(60)))
    return (1.0 + pl["kmax"]) / 2.0


def gap_draw(rng, pl):
    while True:
        if pl["gap"] == "gamma":
            x = rng.gamma(pl["gshape"], pl["gmean"] / pl["gshape"])
        elif pl["gap"] == "unif":
            x = rng.uniform(pl["glo"], pl["ghi"])
        else:
            x = pl["gmed"] * np.exp(pl["gsd"] * rng.normal())
        if GAP_LO <= x <= GAP_HI:
            return x


def simulate(spec, rng):
    B = np.asarray(spec["B"], float)
    bl, pl = spec["burst"], spec["plan"]
    times, inst, cause, role, plan_id = [], [], [], [], []
    counter = [0]

    def add_plan(t0, i, base):
        """Places every decision of a plan starting at t0; returns indices of all its trades."""
        pid = counter[0]; counter[0] += 1
        out = []
        k = plan_length(rng, pl)
        t = t0
        for pos in range(k):
            if pos > 0:
                t = t + gap_draw(rng, pl)
            if t >= T_END:
                break
            times.append(t); inst.append(i); cause.append(base); role.append(0 if pos == 0 else 1); plan_id.append(pid)
            out.append(len(times) - 1)
            if rng.uniform() < bl["p"]:
                nf = burst_size(rng, bl)
                regs = rng.choice(D, nf, p=bl["mix"][i])
                for r, dl in zip(regs, burst_delays(rng, bl, nf)):
                    if t + dl < T_END:
                        times.append(t + dl); inst.append(int(r)); cause.append(base + 1); role.append(2); plan_id.append(pid)
                        out.append(len(times) - 1)
        return out

    frontier = []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for t0 in x[keep]:
            frontier.extend(add_plan(t0, i, 0))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = inst[k], times[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T_END:
                            nxt.extend(add_plan(tk + dl, i, 2))
        frontier = nxt
    times = np.round(np.asarray(times), 3); inst = np.asarray(inst); cause = np.asarray(cause)
    role = np.asarray(role); plan_id = np.asarray(plan_id)
    order = np.lexsort((inst, times))
    return times[order], inst[order], cause[order], role[order], plan_id[order]


def branching(spec):
    bl, pl = spec["burst"], spec["plan"]
    M = bl["p"] * burst_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ (plan_mean(pl) * np.asarray(spec["B"], float))


def truth_record(spec, times, inst, cause, role):
    A = branching(spec)
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "endogenous_fraction": [float(np.isin(cause[inst == i], (2, 3)).mean()) for i in range(D)],
        "burst_share": [float(np.isin(cause[inst == i], (1, 3)).mean()) for i in range(D)],
        "cont_share": [float((role[inst == i] == 1).mean()) for i in range(D)],
        "n_trades": int(len(times)), "n_by_instrument": np.bincount(inst, minlength=D).tolist(),
        "plan_mean": plan_mean(spec["plan"]), "decision_matrix": spec["B"], "spec": spec,
    }


def write_dataset(folder, times, inst, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        for t, r in zip(times, inst):
            fh.write(f"{t:.3f},{r}\n")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(SPECS)
    for name in names:
        spec = SPECS[name]
        times, inst, cause, role, pid = simulate(spec, np.random.default_rng(spec["seed"]))
        write_dataset(out / name, times, inst)
        rec = truth_record(spec, times, inst, cause, role)
        np.savez_compressed(out / name / "labels.npz", cause=cause, role=role, plan=pid)
        with open(out / name / "truth.json", "w", newline="\n") as fh:
            json.dump(rec, fh, indent=1)
        print(f"{name} trades={rec['n_trades']} rho={rec['spectral_radius']:.3f} f={np.round(rec['endogenous_fraction'], 3)} "
              f"burst={np.round(rec['burst_share'], 3)} cont={np.round(rec['cont_share'], 3)} EK={rec['plan_mean']:.2f}")
