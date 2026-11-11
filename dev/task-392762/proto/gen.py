"""Synthetic trade records with anticipated blocks (proto / bench generator for #392762).

Model (one dataset = three instruments 0, 1, 2 on one venue trading around the clock, 30 days, ms resolution):

  * Decisions. Each trade belongs to one decision; the decision's first trade is its primary trade.
      - exogenous decisions on instrument i: Cox process  m_i * s_i(hour) * L_i(t),
        s_i(h) = 1 + amp_i cos(2 pi (h - peak_i) / 24), L_i a mean-1 log-normal level (jump / logou / semimarkov),
        independent between instruments, stationary from three hours before the record;
      - evoked decisions: every trade of instrument j evokes Poisson(B[i, j]) decisions on i, primary trades at
        truncated-Lomax delays (c_j in [2, 20] s, gamma_j in [0.4, 0.9], support [0, 600] s);
      - anticipatory decisions (new): an exogenous decision executed as a burst (a BLOCK) is preceded by a random
        number of anticipatory decisions, each a single trade, on an instrument drawn from row amix[i] (i the block's
        primary instrument), at lead times in [2, 60] s before the block's primary trade (true clock). Anticipatory
        trades whose time falls before 0 do not occur. Their cause is the block (a LATER decision), so they are
        neither exogenous nor endogenous; they evoke decisions like every trade.
  * Bursts: with probability p an exogenous or evoked decision (never an anticipatory one) is a burst: n >= 1
    later trades ("legs") 0.01-2 s after the primary trade, instruments from mix[i], one count law and one delay
    law for every primary instrument and both causes. Legs never lead bursts. Every trade of a decision has the
    decision's cause (legs of an evoked decision are endogenous with the decision's parent as their parent).
  * Exogenous decisions are simulated up to T_END + 60 s, so a block just after the record can leave anticipatory
    trades inside it (the record is a window on a continuing process).

Truth: A = (I + M) B (trade level, M[i, k] = p E[n] mix[k][i]), its spectral radius, the realised endogenous and
anticipatory fractions per instrument. Nothing is fitted.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
N_DAYS = 30
T_END = N_DAYS * DAY
CUT = 600.0
LEG_LO, LEG_HI = 0.01, 2.0
LEAD_LO, LEAD_HI = 2.0, 60.0
WARM = 3 * 3600.0


def mixrows(stay):
    """Row-stochastic matrix: stay on the row's own instrument with probability stay[i], else split evenly."""
    out = []
    for i, s in enumerate(stay):
        row = [(1.0 - s) / 2.0] * D
        row[i] = s
        out.append(row)
    return out


SPECS = {
    "bench/b1": dict(seed=7101, B=[[.22, .06, .00], [.06, .18, .05], [.00, .08, .20]], c=[4, 8, 6], g=[.5, .7, .6],
                     m=[.0010, .0009, .0010], amp=[.6, .5, .7], peak=[15, 16, 14],
                     level=dict(form="jump", sd=.6, tau=2400),
                     burst=dict(p=.35, law="poisson", nu=1.8, mix=mixrows([.8, .8, .8]), delay="exp", scale=.6),
                     antic=dict(law="poisson", mu=2.0, mix=mixrows([.4, .4, .4]), lead="unif")),
    "bench/b2": dict(seed=7102, B=[[.30, .04, .04], [.04, .26, .06], [.06, .04, .24]], c=[3, 7, 12], g=[.45, .6, .8],
                     m=[.0008, .0008, .0009], amp=[.5, .7, .4], peak=[16, 15, 17],
                     level=dict(form="logou", sd=.6, tau=2400),
                     burst=dict(p=.30, law="geom", nmean=3.0, mix=mixrows([.7, .7, .7]), delay="unif"),
                     antic=dict(law="geom", mu=2.5, mix=mixrows([.2, .3, .5]), lead="beta", a=2.0, b=3.0)),
    "bench/b3": dict(seed=7103, B=[[.15, .12, .00], [.04, .10, .04], [.10, .06, .18]], c=[5, 3.5, 10], g=[.6, .45, .75],
                     m=[.0012, .0012, .0011], amp=[.8, .8, .7], peak=[14, 15, 16],
                     level=dict(form="semimarkov", sd=.65, tau=2000),
                     burst=dict(p=.40, law="fixed", nmax=5, mix=mixrows([.85, .85, .85]), delay="beta", a=2.0, b=3.0),
                     antic=dict(law="zip", w=.3, mu=2.0, mix=mixrows([.6, .3, .3]), lead="exp", scale=12.0)),
    "bench/b4": dict(seed=7104, B=[[.05, .25, .00], [.00, .05, .25], [.25, .00, .05]], c=[2.5, 6, 15], g=[.45, .65, .85],
                     m=[.0010, .0010, .0010], amp=[.7, .7, .7], peak=[16, 16, 16],
                     level=dict(form="jump", sd=.7, tau=3600),
                     burst=dict(p=.30, law="poisson", nu=1.5, mix=mixrows([.75, .75, .75]), delay="exp", scale=.4),
                     antic=dict(law="poisson", mu=1.5, mix=mixrows([.3, .3, .3]), lead="beta", a=4.0, b=1.5)),
}


# ----------------------------------------------------------------------------------------------- laws

def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def day_shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level(rng, lev, horizon):
    """Piecewise-constant mean-1 level on [0, horizon): (breakpoints from 0, values)."""
    sd, tau = lev["sd"], lev["tau"]
    if lev["form"] == "logou":
        dt = 10.0
        n = int((horizon + WARM) / dt) + 1
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(WARM / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-WARM]
    while ts[-1] < horizon:
        ts.append(ts[-1] + (rng.exponential(tau) if lev["form"] == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    k0 = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[k0:].copy(), lv[k0:]
    ts[0] = 0.0
    return ts, lv


def n_legs(rng, bl):
    if bl["law"] == "poisson":
        return 1 + int(rng.poisson(bl["nu"]))
    if bl["law"] == "geom":
        return int(rng.geometric(1.0 / bl["nmean"]))
    return int(rng.integers(1, bl["nmax"] + 1))


def legs_mean(bl):
    return {"poisson": 1.0 + bl.get("nu", 0.0), "geom": bl.get("nmean", 0.0),
            "fixed": (1.0 + bl.get("nmax", 0)) / 2.0}[bl["law"]]


def leg_delays(rng, bl, n):
    span = LEG_HI - LEG_LO
    if bl["delay"] == "exp":
        s = bl["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    elif bl["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(bl["a"], bl["b"], n)
    return LEG_LO + x


def n_antic(rng, al):
    if al["law"] == "poisson":
        return int(rng.poisson(al["mu"]))
    if al["law"] == "geom":                       # geometric on {0, 1, ...} with mean mu
        return int(rng.geometric(1.0 / (1.0 + al["mu"]))) - 1
    if al["law"] == "zip":                        # zero with probability w, else 1 + Poisson(mu - 1)
        return 0 if rng.uniform() < al["w"] else 1 + int(rng.poisson(al["mu"] - 1.0))
    raise ValueError(al["law"])


def antic_mean(al):
    if al["law"] == "zip":
        return (1.0 - al["w"]) * al["mu"]
    return al["mu"]


def antic_var(al):
    if al["law"] == "poisson":
        return al["mu"]
    if al["law"] == "geom":
        return al["mu"] * (1.0 + al["mu"])
    w, mu = al["w"], al["mu"]                     # mixture of 0 and 1 + Poisson(mu - 1)
    m1 = (1.0 - w) * mu
    m2 = (1.0 - w) * ((mu - 1.0) + mu * mu)
    return m2 - m1 * m1


def leads(rng, al, n):
    span = LEAD_HI - LEAD_LO
    if al["lead"] == "unif":
        x = rng.uniform(0.0, span, n)
    elif al["lead"] == "exp":
        s = al["scale"]
        x = -s * np.log(1.0 - rng.uniform(0.0, 1.0, n) * (1.0 - np.exp(-span / s)))
    else:
        x = span * rng.beta(al["a"], al["b"], n)
    return LEAD_LO + x


# ----------------------------------------------------------------------------------------------- simulation

# role codes: 0 exogenous primary, 1 leg of an exogenous decision, 2 evoked primary, 3 leg of an evoked decision,
# 4 anticipatory trade
def simulate(spec, rng):
    B = np.asarray(spec["B"], float)
    bl, al = spec["burst"], spec["antic"]
    tt, ii, rr = [], [], []

    def legs(t0, i, role):
        """Burst draw for a decision with primary trade (t0, i); returns the number of legs drawn."""
        if rng.uniform() >= bl["p"]:
            return 0
        n = n_legs(rng, bl)
        ins = rng.choice(D, n, p=bl["mix"][i])
        for k, dl in zip(ins, leg_delays(rng, bl, n)):
            if t0 + dl < T_END:
                tt.append(t0 + dl); ii.append(int(k)); rr.append(role)
        return n

    horizon = T_END + LEAD_HI
    for i in range(D):
        ts, lv = level(rng, spec["level"], horizon)
        top = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, horizon, rng.poisson(top * horizon)))
        lam = lv[np.searchsorted(ts, x, side="right") - 1] * spec["m"][i] * day_shape((x % DAY) / 3600.0,
                                                                                         spec["amp"][i], spec["peak"][i])
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            if t0 < T_END:
                tt.append(t0); ii.append(i); rr.append(0)
            nl = legs(t0, i, 1)
            if nl > 0:                            # an exogenous block: anticipatory trades before it
                na = n_antic(rng, al)
                if na:
                    ins = rng.choice(D, na, p=al["mix"][i])
                    for k, ld in zip(ins, leads(rng, al, na)):
                        ta = t0 - ld
                        if 0.0 <= ta < T_END:
                            tt.append(ta); ii.append(int(k)); rr.append(4)
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk = ii[k], tt[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc == 0:
                    continue
                for dl in lomax(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + dl >= T_END:
                        continue
                    tt.append(tk + dl); ii.append(i); rr.append(2); nxt.append(len(tt) - 1)
                    k0 = len(tt)
                    legs(tk + dl, i, 3)
                    nxt.extend(range(k0, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); role = np.asarray(rr, np.int64)
    o = np.lexsort((ins, t))
    return t[o], ins[o], role[o]


def trade_matrix(spec):
    bl = spec["burst"]
    M = bl["p"] * legs_mean(bl) * np.asarray(bl["mix"], float).T
    return (np.eye(D) + M) @ np.asarray(spec["B"], float)


def truth(spec, t, ins, role):
    A = trade_matrix(spec)
    by = [role[ins == i] for i in range(D)]
    return {
        "branching_matrix": A.round(12).tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "endogenous_fraction": [float(np.isin(r, (2, 3)).mean()) for r in by],
        "anticipatory_fraction": [float((r == 4).mean()) for r in by],
        "leg_share": [float(np.isin(r, (1, 3)).mean()) for r in by],
        "n_trades": int(len(t)), "n_by_instrument": np.bincount(ins, minlength=D).tolist(),
        "B": spec["B"], "c": spec["c"], "gamma": spec["g"], "level": spec["level"], "burst": spec["burst"],
        "antic": spec["antic"], "m": spec["m"], "amp": spec["amp"], "peak": spec["peak"], "seed": spec["seed"],
    }


def write(folder, t, ins, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        fh.writelines(f"{a:.3f},{b}\n" for a, b in zip(t, ins))


def one(name, out, offset=0):
    spec = SPECS[name]
    t, ins, role = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out)
    write(out, t, ins)
    rec = truth(spec, t, ins, role)
    rec["seed_offset"] = offset
    (out / "truth.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec


if __name__ == "__main__":
    name, out = sys.argv[1], sys.argv[2]
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    r = one(name, out, off)
    print(name, off, r["n_trades"], "rho", round(r["spectral_radius"], 3), "f", np.round(r["endogenous_fraction"], 3),
          "a", np.round(r["anticipatory_fraction"], 3), "legs", np.round(r["leg_share"], 3))
