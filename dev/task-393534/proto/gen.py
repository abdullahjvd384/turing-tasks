"""Prototype generator: ticket-queue service centre with balking, reneging and a latent arrival intensity.

Times in minutes. Each day: tickets can be taken in [0, T_OPEN); service continues until the list is empty.
"""
import heapq
import numpy as np


def lam_path(rng, form, T, p):
    """Return (breaks, levels): lambda = levels[i] on [breaks[i], breaks[i+1])."""
    br, lv = [0.0], []
    if form == "markov":
        levels, dwell, P = np.asarray(p["levels"]), np.asarray(p["dwell"]), np.asarray(p["jump"])
        pi = np.asarray(p["pi"])
        k = rng.choice(len(levels), p=pi)
        t = 0.0
        while t < T:
            lv.append(levels[k])
            t += rng.exponential(dwell[k])
            br.append(min(t, T))
            k = rng.choice(len(levels), p=P[k])
    elif form == "bursts":
        # baseline level redrawn at Poisson times; bursts of gamma duration on top (semi-Markov)
        t = 0.0
        on = rng.random() < p["p_on0"]
        while t < T:
            if on:
                lev = p["burst_level"] * np.exp(p["burst_sd"] * rng.standard_normal())
                d = rng.gamma(p["burst_shape"], p["burst_mean"] / p["burst_shape"])
            else:
                lev = p["base_level"] * np.exp(p["base_sd"] * rng.standard_normal())
                d = rng.gamma(p["gap_shape"], p["gap_mean"] / p["gap_shape"])
            lv.append(lev)
            t += d
            br.append(min(t, T))
            on = not on
    elif form == "walk":
        grid = np.asarray(p["grid"])
        k = rng.integers(len(grid))
        t = 0.0
        while t < T:
            lv.append(grid[k])
            t += rng.exponential(p["dwell"])
            br.append(min(t, T))
            if rng.random() < p["p_jump"]:
                k = rng.integers(len(grid))
            else:
                k = int(np.clip(k + rng.choice([-1, 1]), 0, len(grid) - 1))
    return np.asarray(br), np.asarray(lv)


def simulate_day(rng, day, cfg):
    T = cfg["T_open"]
    br, lv = lam_path(rng, cfg["form"], T, cfg["lam"])
    arr = []
    for i in range(len(lv)):
        n = rng.poisson(lv[i] * (br[i + 1] - br[i]))
        arr.append(rng.uniform(br[i], br[i + 1], n))
    arr = np.sort(np.concatenate(arr)) if arr else np.zeros(0)
    roster = cfg["roster"](rng) if "roster" in cfg else [(0.0, cfg["c"])]
    rt = [r[0] for r in roster] + [np.inf]
    rc = [r[1] for r in roster]
    ri = 0
    c = rc[0]
    bfun = cfg["b"]
    busy = 0
    free = c                       # free servers
    comp = []                      # heap of completion times
    waitlist = []                  # tickets in order: [ticket, join, deadline]
    head = 0
    recs = []                      # ticket, join, call, end, outcome
    balk = 0
    arrivals = 0
    i = 0
    ticket = 0

    def call_next(t):
        nonlocal head, free
        while head < len(waitlist) and free > 0:
            tk, j, dl = waitlist[head]
            head += 1
            if dl <= t:
                recs.append((tk, j, t, np.nan, 0, dl))
                continue
            s = cfg["service"](rng)
            free -= 1
            heapq.heappush(comp, t + s)
            recs.append((tk, j, t, t + s, 1, dl))

    while i < len(arr) or comp:
        ta = arr[i] if i < len(arr) else np.inf
        tc = comp[0] if comp else np.inf
        tr = rt[ri + 1]
        if tr <= min(ta, tc) and tr < T:
            ri += 1
            free += rc[ri] - c
            c = rc[ri]
            call_next(tr)
            continue
        if tc <= ta:
            heapq.heappop(comp)
            free += 1
            call_next(tc)
            continue
        i += 1
        arrivals += 1
        if free > 0 and head == len(waitlist):
            pat = cfg["patience"](rng)
            waitlist.append([ticket, ta, ta + pat])
            ticket += 1
            call_next(ta)
            continue
        n_true = sum(1 for q in range(head, len(waitlist)) if waitlist[q][2] > ta)
        if rng.random() < bfun(n_true):
            pat = cfg["patience"](rng)
            waitlist.append([ticket, ta, ta + pat])
            ticket += 1
        else:
            balk += 1
    return recs, balk, arrivals, roster


def simulate(seed, cfg):
    rng = np.random.default_rng(seed)
    out, B, A = [], 0, 0
    rosters = []
    for d in range(cfg["days"]):
        recs, b, a, ro = simulate_day(rng, d, cfg)
        rosters.append(ro)
        B += b
        A += a
        for r in recs:
            out.append((d,) + r)
    rec = np.array(out, dtype=float)
    cfg['_rosters'] = rosters
    return rec, B, A
