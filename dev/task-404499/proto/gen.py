"""Prototype generator for #404499 (binned order flow): a three-type linear Hawkes process with a truncated Lomax
kernel, a smooth intraday shape times a hidden Markov-jump activity level, minute-aligned feed outages; only
per-minute counts are released. Returns the events too (truth labels, jitter controls).

Not the shipped generator (that one lives in tasks/task-404499/tests/generate_data.py once the design is fixed).
"""
import numpy as np

D = 3
DAY = 86400.0
OPEN = 34200.0
SESSION = 23400.0
BAR = 60.0
NBAR = int(SESSION / BAR)          # 390 bars per session
L_CUT = 600.0
NL = chr(10)


def shape(tau, depth, skew):
    x = 2.0 * tau / SESSION - 1.0
    return (1.0 + depth * x * x + skew * x) / (1.0 + depth / 3.0)


def lomax_draw(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def immigrants(rng, spec, n_sess):
    m = np.asarray(spec["m"], float)
    t_all, k_all = [], []
    for d in range(n_sess):
        t0 = d * DAY + OPEN
        for i in range(D):
            # level: lognormal regimes (mean 1) redrawn at the open and at Poisson times
            sw = [0.0]
            while True:
                nxt = sw[-1] + rng.exponential(spec["dwell"])
                if nxt >= SESSION:
                    break
                sw.append(nxt)
            sw = np.asarray(sw)
            sd = spec["lev_sd"]
            lv = np.exp(sd * rng.standard_normal(len(sw)) - 0.5 * sd * sd)
            peak = m[i] * lv.max() * max(shape(0.0, spec["depth"][i], spec["skew"][i]),
                                         shape(SESSION, spec["depth"][i], spec["skew"][i]), 1.0)
            n = rng.poisson(peak * SESSION)
            tau = rng.uniform(0.0, SESSION, n)
            rate = m[i] * lv[np.searchsorted(sw, tau, side="right") - 1] * shape(tau, spec["depth"][i], spec["skew"][i])
            keep = rng.uniform(0.0, peak, n) < rate
            t_all.append(t0 + tau[keep]); k_all.append(np.full(keep.sum(), i))
    return np.concatenate(t_all), np.concatenate(k_all)


def cascade(rng, spec, t_imm, k_imm):
    A = np.asarray(spec["A"], float)
    c = np.asarray(spec["c"], float); g = np.asarray(spec["g"], float)
    times, types, trig = [t_imm], [k_imm], [np.zeros(len(t_imm), bool)]
    pt, pk = t_imm, k_imm
    while len(pt):
        close = np.floor(pt / DAY) * DAY + OPEN + SESSION
        nt, nk = [], []
        for i in range(D):
            cnt = rng.poisson(A[i, pk])
            if cnt.sum() == 0:
                continue
            par_t = np.repeat(pt, cnt); par_k = np.repeat(pk, cnt); par_c = np.repeat(close, cnt)
            dl = lomax_draw(rng, c[par_k], g[par_k], len(par_t))
            ct = par_t + dl
            ok = ct < par_c
            nt.append(ct[ok]); nk.append(np.full(ok.sum(), i))
        if not nt:
            break
        pt = np.concatenate(nt); pk = np.concatenate(nk)
        times.append(pt); types.append(pk); trig.append(np.ones(len(pt), bool))
    t = np.concatenate(times); k = np.concatenate(types); tr = np.concatenate(trig)
    o = np.lexsort((k, t))
    return t[o], k[o], tr[o]


def outages(rng, n_sess, frac):
    """Minute-aligned gaps of 10-40 bars, at least 5 bars from the open/close and 3 bars from each other."""
    mask = np.ones((n_sess, NBAR), bool)
    target = int(round(frac * n_sess * NBAR))
    lost = 0
    tries = 0
    while lost < target and tries < 10000:
        tries += 1
        d = int(rng.integers(n_sess)); ln = int(rng.integers(10, 41))
        st = int(rng.integers(5, NBAR - ln - 5))
        lo, hi = max(0, st - 3), min(NBAR, st + ln + 3)
        if not mask[d, lo:hi].all():
            continue
        mask[d, st:st + ln] = False
        lost += ln
    return mask


def simulate(spec, n_sess=20, seed=None):
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)
    ti, ki = immigrants(rng, spec, n_sess)
    t, k, tr = cascade(rng, spec, ti, ki)
    t = np.round(t, 3)
    mask = outages(rng, n_sess, spec["outage_frac"])
    sess = np.floor(t / DAY).astype(int)
    bar = np.floor((t - sess * DAY - OPEN) / BAR).astype(int)
    bar = np.clip(bar, 0, NBAR - 1)
    rec = mask[sess, bar]
    counts = np.zeros((n_sess, NBAR, D), np.int64)
    np.add.at(counts, (sess[rec], bar[rec], k[rec]), 1)
    A = np.asarray(spec["A"], float)
    truth = dict(A=A.tolist(), rho=float(np.max(np.abs(np.linalg.eigvals(A)))),
                 f=[float(tr[rec & (k == i)].mean()) for i in range(D)],
                 n_rec=int(rec.sum()), n_all=int(len(t)))
    return dict(counts=counts, mask=mask, t=t, k=k, trig=tr, rec=rec, truth=truth, n_sess=n_sess)


def _write_frame(sim, folder):
    """sessions.csv and outages.csv in the #381730 input format."""
    S, mask = sim["n_sess"], sim["mask"]
    with open(f"{folder}/sessions.csv", "w", newline=NL) as fh:
        fh.write("session,open,close" + NL)
        for d in range(S):
            fh.write(f"{d},{d * DAY + OPEN:.3f},{d * DAY + OPEN + SESSION:.3f}" + NL)
    with open(f"{folder}/outages.csv", "w", newline=NL) as fh:
        fh.write("start,end" + NL)
        for d in range(S):
            b = 0
            while b < NBAR:
                if mask[d, b]:
                    b += 1
                    continue
                e = b
                while e < NBAR and not mask[d, e]:
                    e += 1
                fh.write(f"{d * DAY + OPEN + b * BAR:.3f},{d * DAY + OPEN + e * BAR:.3f}" + NL)
                b = e


def _write_events(t, k, folder):
    with open(f"{folder}/events.csv", "w", newline=NL) as fh:
        fh.write("time,instrument" + NL)
        for a, b in zip(t, k):
            fh.write(f"{a:.3f},{b}" + NL)


def write_events_format(sim, folder, rng=None):
    """Bars -> the #381730 input format with each bar's events spread uniformly over its minute (jitter control)."""
    import os
    os.makedirs(folder, exist_ok=True)
    rng = np.random.default_rng(0) if rng is None else rng
    counts, S = sim["counts"], sim["n_sess"]
    ts, ks = [], []
    for d in range(S):
        for b in range(NBAR):
            for i in range(D):
                n = counts[d, b, i]
                if n:
                    ts.append(d * DAY + OPEN + b * BAR + rng.uniform(0, BAR, n)); ks.append(np.full(n, i))
    t = np.concatenate(ts); k = np.concatenate(ks)
    o = np.lexsort((k, t))
    _write_events(np.round(t[o], 3), k[o], folder)
    _write_frame(sim, folder)


def write_exact_events(sim, folder):
    """Recorded events at their exact times (complete-information benchmark for the information wall)."""
    import os
    os.makedirs(folder, exist_ok=True)
    _write_events(sim["t"][sim["rec"]], sim["k"][sim["rec"]], folder)
    _write_frame(sim, folder)


# Probe bench: parameter sets deliberately different from #381730's, several with strongly directional
# cross-excitation (where symmetrisation moves rho) and several with heavy within-minute self-excitation.
BENCH = {
    "p1": dict(seed=4401, lev_sd=0.6, dwell=720, A=[[.40, .00, .00], [.35, .20, .00], [.00, .30, .25]], c=[1.5, 3, 2],
               g=[.6, .7, .5], m=[.010, .008, .009], depth=[6, 5, 7], skew=[0, .4, -.3], outage_frac=.06),
    "p2": dict(seed=4402, lev_sd=0.55, dwell=600, A=[[.10, .45, .00], [.00, .10, .45], [.45, .00, .10]], c=[2, 1, 4],
               g=[.5, .8, .6], m=[.010, .010, .010], depth=[5, 5, 5], skew=[0, 0, 0], outage_frac=.07),
    "p3": dict(seed=4403, lev_sd=0.65, dwell=900, A=[[.55, .05, .05], [.05, .50, .05], [.05, .05, .45]], c=[3, 2, 6],
               g=[.5, .6, .7], m=[.006, .007, .006], depth=[4, 6, 3], skew=[.5, 0, -.5], outage_frac=.08),
    "p4": dict(seed=4404, lev_sd=0.6, dwell=480, A=[[.20, .00, .40], [.00, .25, .00], [.00, .40, .20]], c=[1, 2, 1.5],
               g=[.7, .5, .8], m=[.012, .010, .011], depth=[7, 4, 6], skew=[.3, -.3, 0], outage_frac=.05),
    "p5": dict(seed=4405, lev_sd=0.7, dwell=1200, A=[[.30, .10, .00], [.10, .30, .10], [.00, .10, .30]], c=[5, 4, 8],
               g=[.45, .55, .4], m=[.008, .009, .008], depth=[3, 4, 3], skew=[.8, .6, .7], outage_frac=.10),
    "p6": dict(seed=4406, lev_sd=0.55, dwell=600, A=[[.15, .05, .00], [.50, .15, .00], [.00, .50, .15]], c=[1, 1.5, 2],
               g=[.8, .9, .7], m=[.015, .010, .009], depth=[6, 6, 6], skew=[0, .5, -.5], outage_frac=.06),
}
