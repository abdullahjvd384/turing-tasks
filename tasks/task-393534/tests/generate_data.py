"""Generator of every dataset of the task (development and hidden), seeded and deterministic.

Usage: python3 generate_data.py <TASK_DIR>
writes <TASK_DIR>/environment/data/dataset_<i>/{tickets.csv,centre.json} (development) and
<TASK_DIR>/tests/data/hidden_<i>/{hidden_tickets.csv,hidden_centre.json} plus
<TASK_DIR>/tests/data/ground_truth.json (hidden truths, known by construction; nothing is fitted).

Model (times in minutes after opening). A service centre with `servers` counters is open for
`open_minutes` on each of `days` days; tickets can be taken only while it is open, and every ticket
taken is called before the centre empties. Customers arrive as a Poisson process with a random,
piecewise-constant intensity lambda(t) (forms below; each day starts from the stationary law and
days are independent). An arriving customer who finds a free counter takes a ticket and is served at
once. Otherwise the customer counts the N customers physically waiting (ticket taken, not yet called,
not yet gone) and takes a ticket with probability b(N), or leaves unrecorded. Each ticket holder has
an independent patience; one not called within it leaves, and the ticket is recorded as a no-show
when it is called (calls are in ticket order and a no-show call takes no time). Service times are
independent of everything else.

Truth per hidden dataset: lost_share = (customers who left without a ticket) / (all arrivals), the
realised count of the simulation, and join_<n> = b(n) of the generating balking function.
"""
import json
import sys
from pathlib import Path

import numpy as np

LAM_MIN, LAM_MAX = 0.1, 3.0      # stated bounds of lambda (per minute)
MIN_DWELL = 2.0                  # stated: every value of lambda lasts at least 2 minutes
SCORED_N = (2, 6)                # join probabilities scored: b(2), b(6)


# ----------------------------------------------------------------------------- lambda forms
def _dwell(rng, mean):
    """A holding time of at least MIN_DWELL minutes with the given mean (shifted exponential)."""
    return MIN_DWELL + rng.exponential(mean - MIN_DWELL)


def lam_regimes(rng, T, p):
    """Continuous-time Markov chain on a few levels (jump matrix, mean dwell per level)."""
    lv, dw, J, pi = (np.asarray(p[k], float) for k in ("levels", "dwell", "jump", "pi"))
    k = rng.choice(len(lv), p=pi / pi.sum())
    t, br, out = 0.0, [0.0], []
    while t < T:
        out.append(lv[k])
        t += _dwell(rng, dw[k])
        br.append(t)
        k = rng.choice(len(lv), p=J[k] / J[k].sum())
    return br, out


def lam_walk(rng, T, p):
    """Birth-death walk on a geometric grid with occasional redraws from the whole grid."""
    g = np.geomspace(p["lo"], p["hi"], p["n"])
    k = int(rng.integers(len(g)))
    t, br, out = 0.0, [0.0], []
    while t < T:
        out.append(g[k])
        t += _dwell(rng, p["dwell"])
        br.append(t)
        if rng.random() < p["redraw"]:
            k = int(rng.integers(len(g)))
        else:
            k = int(np.clip(k + (1 if rng.random() < 0.5 else -1), 0, len(g) - 1))
    return br, out


def lam_waves(rng, T, p):
    """Alternating calm and wave phases with gamma durations (semi-Markov); each phase draws its level
    from a small set of values."""
    on = rng.random() < p["p_wave"]
    t, br, out = 0.0, [0.0], []
    while t < T:
        if on:
            lev = rng.choice(p["wave_levels"])
            d = MIN_DWELL + rng.gamma(p["wave_shape"], (p["wave_mean"] - MIN_DWELL) / p["wave_shape"])
        else:
            lev = rng.choice(p["calm_levels"])
            d = MIN_DWELL + rng.gamma(p["calm_shape"], (p["calm_mean"] - MIN_DWELL) / p["calm_shape"])
        out.append(lev)
        t += d
        br.append(t)
        on = not on
    return br, out


def lam_twofactor(rng, T, p):
    """Product of a slow factor (redrawn rarely) and a fast two-state factor."""
    slow = list(p["slow_levels"])
    fast = list(p["fast_levels"])
    ks = int(rng.integers(len(slow)))
    kf = int(rng.random() < p["p_fast_hi"])
    ts = _dwell(rng, p["slow_dwell"])
    tf = _dwell(rng, p["fast_dwell"][kf])
    t, br, out = 0.0, [0.0], []
    while t < T:
        out.append(slow[ks] * fast[kf])
        if ts <= tf:
            t = ts
            ks = int(rng.integers(len(slow)))
            ts = t + _dwell(rng, p["slow_dwell"])
        else:
            t = tf
            kf = 1 - kf
            tf = t + _dwell(rng, p["fast_dwell"][kf])
        # no product value may last less than MIN_DWELL: a change due within MIN_DWELL of this one waits
        ts = max(ts, t + MIN_DWELL)
        tf = max(tf, t + MIN_DWELL)
        br.append(t)
    return br, out


def lam_semimarkov(rng, T, p):
    """Levels visited in a random order with lognormal holding times (not memoryless)."""
    lv = np.asarray(p["levels"], float)
    k = int(rng.integers(len(lv)))
    t, br, out = 0.0, [0.0], []
    while t < T:
        out.append(lv[k])
        t += MIN_DWELL + rng.lognormal(np.log(p["med"][k] - MIN_DWELL), p["sd"])
        br.append(t)
        k = int(rng.choice([j for j in range(len(lv)) if j != k]))
    return br, out


LAM_FORMS = {"regimes": lam_regimes, "walk": lam_walk, "waves": lam_waves,
             "twofactor": lam_twofactor, "semimarkov": lam_semimarkov}


# ----------------------------------------------------------------------------- balking and patience
def make_b(p):
    kind = p["kind"]
    if kind == "logistic":
        f = lambda n: p["top"] / (1.0 + np.exp((n - p["mid"]) / p["scale"]))
    elif kind == "linear":
        f = lambda n: p["top"] - p["slope"] * n
    elif kind == "geometric":
        f = lambda n: p["top"] * p["ratio"] ** n
    elif kind == "step":
        f = lambda n: p["top"] if n < p["at"] else p["top"] * p["drop"] ** (n - p["at"] + 1)
    else:
        raise ValueError(kind)
    floor = p["floor"]
    return lambda n: float(min(1.0, max(floor, f(n))))


def draw_patience(rng, p):
    kind = p["kind"]
    if kind == "lognormal":
        return rng.lognormal(np.log(p["med"]), p["sd"])
    if kind == "weibull":
        return p["scale"] * rng.weibull(p["shape"])
    if kind == "mixture":
        if rng.random() < p["w"]:
            return rng.lognormal(np.log(p["med1"]), p["sd1"])
        return rng.lognormal(np.log(p["med2"]), p["sd2"])
    if kind == "gamma":
        return rng.gamma(p["shape"], p["mean"] / p["shape"])
    raise ValueError(kind)


def draw_service(rng, p):
    if p["kind"] == "lognormal":
        return rng.lognormal(np.log(p["mean"]) - 0.5 * p["sd"] ** 2, p["sd"])
    if p["kind"] == "gamma":
        return rng.gamma(p["shape"], p["mean"] / p["shape"])
    raise ValueError(p["kind"])


# ----------------------------------------------------------------------------- simulation
def simulate_day(rng, spec):
    T = spec["open_minutes"]
    ro = spec["roster"]
    nblk = int(round(T / ro["block"]))
    cs = rng.choice(ro["counters"], size=nblk, p=np.asarray(ro["probs"], float) / np.sum(ro["probs"]))
    roster = [(ro["block"] * i, int(cs[i])) for i in range(nblk)]
    br, lv = LAM_FORMS[spec["lam"]["form"]](rng, T, spec["lam"])
    for v in lv:
        assert LAM_MIN <= v <= LAM_MAX, v
    for i in range(len(lv) - 1):                 # stated: every value lasts at least MIN_DWELL minutes
        if br[i + 1] < T and lv[i + 1] != lv[i]:
            assert br[i + 1] - br[i] >= MIN_DWELL - 1e-9, (br[i], br[i + 1])
    arr = []
    for i, v in enumerate(lv):
        a, b = br[i], min(br[i + 1], T)
        if b > a:
            arr.append(np.sort(rng.uniform(a, b, rng.poisson(v * (b - a)))))
    arr = np.concatenate(arr) if arr else np.zeros(0)
    bfun = make_b(spec["b"])
    c = roster[0][1]
    ri = 0
    free = c                      # counters free (negative while the roster has just dropped)
    done = []                     # heap of completion times
    tickets = []                  # [join, leave_time]
    head = 0
    recs = []                     # (ticket, join, call, end or None)
    balked = 0
    import heapq

    def call_next(t):
        nonlocal head, free
        while head < len(tickets) and free > 0:
            j, gone = tickets[head]
            tk = head
            head += 1
            if gone <= t:
                recs.append((tk, j, t, None))
                continue
            s = draw_service(rng, spec["service"])
            free -= 1
            heapq.heappush(done, t + s)
            recs.append((tk, j, t, t + s))

    i = 0
    while i < len(arr) or done:
        ta = arr[i] if i < len(arr) else np.inf
        tc = done[0] if done else np.inf
        tr = roster[ri + 1][0] if ri + 1 < len(roster) else np.inf
        if tr <= min(ta, tc):
            ri += 1
            free += roster[ri][1] - c
            c = roster[ri][1]
            call_next(tr)
            continue
        if tc <= ta:
            heapq.heappop(done)
            free += 1
            call_next(tc)
            continue
        i += 1
        if free > 0 and head == len(tickets):
            tickets.append([ta, ta + draw_patience(rng, spec["patience"])])
            call_next(ta)
            continue
        n_wait = sum(1 for q in range(head, len(tickets)) if tickets[q][1] > ta)
        if rng.random() < bfun(n_wait):
            tickets.append([ta, ta + draw_patience(rng, spec["patience"])])
        else:
            balked += 1
    return recs, balked, len(arr), roster


def simulate(spec):
    rng = np.random.default_rng(spec["seed"])
    rows, B, A, rost = [], 0, 0, []
    for d in range(1, spec["days"] + 1):
        recs, b, a, roster = simulate_day(rng, spec)
        rost += [(d, st, cv) for st, cv in roster]
        B += b
        A += a
        for tk, j, cl, e in recs:
            rows.append((d, tk + 1, j, cl, e))
    rows.sort(key=lambda r: (r[0], r[1]))
    return rows, B, A, rost


def write_dataset(rows, rost, spec, folder, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    lines = ["day,ticket,join,call,end,served"]
    for d, tk, j, cl, e in rows:
        lines.append(f"{d},{tk},{j:.4f},{cl:.4f},{'' if e is None else f'{e:.4f}'},{0 if e is None else 1}")
    (folder / f"{prefix}tickets.csv").write_bytes(("\n".join(lines) + "\n").encode())
    rl = ["day,start,counters"] + [f"{d},{st:.1f},{cv}" for d, st, cv in rost]
    (folder / f"{prefix}roster.csv").write_bytes(("\n".join(rl) + "\n").encode())
    centre = {"open_minutes": spec["open_minutes"], "days": spec["days"]}
    (folder / f"{prefix}centre.json").write_bytes((json.dumps(centre, indent=1) + "\n").encode())


# ----------------------------------------------------------------------------- dataset specs
def _spec(seed, days, counters, probs, lam, b, patience, service):
    return dict(seed=seed, days=days, open_minutes=600.0,
                roster=dict(block=120.0, counters=counters, probs=probs),
                lam=lam, b=b, patience=patience, service=service)


SPECS = {
    # development datasets
    "dataset_1": _spec(5101, 45, [3, 5, 8], [0.4, 0.3, 0.3],
                       dict(form="regimes", levels=[0.4, 1.2, 2.6], dwell=[14.0, 8.0, 6.0],
                            jump=[[0, .7, .3], [.6, 0, .4], [.5, .5, 0]], pi=[.45, .35, .2]),
                       dict(kind="logistic", top=0.97, mid=6.0, scale=1.5, floor=0.03),
                       dict(kind="lognormal", med=3.5, sd=0.7), dict(kind="lognormal", mean=3.0, sd=0.6)),
    "dataset_2": _spec(5102, 50, [3, 4, 7], [0.35, 0.35, 0.3],
                       dict(form="waves", p_wave=0.25, wave_levels=[2.1, 2.8], wave_shape=3.0, wave_mean=9.0,
                            calm_levels=[0.35, 0.7], calm_shape=2.0, calm_mean=22.0),
                       dict(kind="geometric", top=0.98, ratio=0.85, floor=0.03),
                       dict(kind="mixture", w=0.35, med1=1.5, sd1=0.5, med2=7.0, sd2=0.5),
                       dict(kind="gamma", shape=2.0, mean=2.8)),
    "dataset_3": _spec(5103, 45, [2, 4, 6], [0.3, 0.4, 0.3],
                       dict(form="walk", lo=0.3, hi=2.6, n=5, dwell=6.0, redraw=0.2),
                       dict(kind="linear", top=0.95, slope=0.09, floor=0.03),
                       dict(kind="weibull", scale=6.5, shape=1.6), dict(kind="lognormal", mean=2.6, sd=0.5)),
    # hidden datasets
    "hidden_1": _spec(7201, 50, [3, 5, 8], [0.4, 0.3, 0.3],
                      dict(form="regimes", levels=[0.35, 1.1, 2.6], dwell=[14.0, 8.0, 6.0],
                           jump=[[0, .6, .4], [.7, 0, .3], [.4, .6, 0]], pi=[.5, .3, .2]),
                      dict(kind="logistic", top=0.97, mid=5.5, scale=1.3, floor=0.03),
                      dict(kind="lognormal", med=3.2, sd=0.7), dict(kind="lognormal", mean=3.0, sd=0.6)),
    "hidden_2": _spec(7202, 50, [3, 4, 7], [0.35, 0.35, 0.3],
                      dict(form="waves", p_wave=0.25, wave_levels=[2.0, 2.8], wave_shape=3.0, wave_mean=8.0,
                           calm_levels=[0.4, 0.7], calm_shape=2.0, calm_mean=20.0),
                      dict(kind="geometric", top=0.98, ratio=0.84, floor=0.03),
                      dict(kind="mixture", w=0.4, med1=1.4, sd1=0.5, med2=7.0, sd2=0.5),
                      dict(kind="gamma", shape=2.0, mean=2.8)),
    "hidden_3": _spec(7203, 45, [3, 5, 8], [0.35, 0.35, 0.3],
                      dict(form="semimarkov", levels=[0.3, 0.8, 1.5, 2.7], med=[12.0, 8.0, 6.0, 5.0], sd=0.6),
                      dict(kind="linear", top=0.95, slope=0.085, floor=0.03),
                      dict(kind="weibull", scale=4.0, shape=1.5), dict(kind="lognormal", mean=3.2, sd=0.6)),
    "hidden_4": _spec(7204, 60, [3, 6], [0.6, 0.4],
                      dict(form="twofactor", slow_levels=[0.5, 1.0], fast_levels=[0.7, 2.4], p_fast_hi=0.3,
                           slow_dwell=50.0, fast_dwell=[12.0, 5.0]),
                      dict(kind="step", top=0.96, at=4, drop=0.78, floor=0.03),
                      dict(kind="gamma", shape=2.0, mean=3.6), dict(kind="gamma", shape=3.0, mean=3.0)),
    "hidden_5": _spec(7205, 50, [2, 4, 6], [0.3, 0.4, 0.3],
                      dict(form="walk", lo=0.3, hi=2.6, n=5, dwell=6.0, redraw=0.2),
                      dict(kind="logistic", top=0.99, mid=7.0, scale=1.8, floor=0.03),
                      dict(kind="lognormal", med=6.5, sd=0.5), dict(kind="lognormal", mean=2.6, sd=0.5)),
    "hidden_6": _spec(7206, 60, [3, 4, 6], [0.35, 0.35, 0.3],
                      dict(form="regimes", levels=[0.5, 1.4, 3.0], dwell=[10.0, 6.0, 3.5],
                           jump=[[0, .8, .2], [.5, 0, .5], [.3, .7, 0]], pi=[.5, .35, .15]),
                      dict(kind="geometric", top=0.95, ratio=0.78, floor=0.03),
                      dict(kind="mixture", w=0.3, med1=1.2, sd1=0.5, med2=5.5, sd2=0.5),
                      dict(kind="gamma", shape=2.0, mean=2.5)),
}


def main(task_dir):
    task_dir = Path(task_dir).resolve()
    truth = {}
    for name, spec in SPECS.items():
        rows, B, A, rost = simulate(spec)
        J = len(rows)
        assert A == B + J
        bfun = make_b(spec["b"])
        if name.startswith("dataset_"):
            write_dataset(rows, rost, spec, task_dir / "environment" / "data" / name)
        else:
            write_dataset(rows, rost, spec, task_dir / "tests" / "data" / name, prefix="hidden_")
            truth[name] = {"lost_share": B / A, **{f"join_{n}": bfun(n) for n in SCORED_N}}
        print(f"{name}: tickets {J}, no-shows {sum(r[4] is None for r in rows)}, left without a ticket {B}, "
              f"lost_share {B / A:.4f}, " + ", ".join(f"b({n}) {bfun(n):.3f}" for n in SCORED_N))
    (task_dir / "tests" / "data").mkdir(parents=True, exist_ok=True)
    (task_dir / "tests" / "data" / "ground_truth.json").write_bytes(
        (json.dumps(truth, indent=1, sort_keys=True) + "\n").encode())


if __name__ == "__main__":
    main(sys.argv[1])
