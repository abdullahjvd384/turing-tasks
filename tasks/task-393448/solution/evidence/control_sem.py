"""Negative science controls for hawk-alarm-silence: the reference (solution/estimate.py) with one
switch each (see MODES; built by dev/task-393448/make_control_sem.py, every other line identical).

MODES: marks (psi fixed at 1), thr:X (seet iff peak >= X kHz, fixed), plain (no seet class, no silence),
norelay (mu = 0), nolevel (level fixed at 1).

The reference docstring follows.


Model fitted (the stated one; the unstated parts are free):
  * every recorded call is a seet alarm call that opens a hawk encounter, a seet call relaying an earlier seet call
    (0.2-3 s later), a spontaneous contact call, or a response to an earlier call (any call, seet calls included);
  * a shared flock level M(t) (Markov jump process on a 31-point log grid, 300-s steps; a step keeps its value with
    probability 1 - p, otherwise draws a fresh log-normal value; the log-sd and p are estimated, p at most
    1 - exp(-STEP / LEVEL_TAU_MIN), the jump rate allowed by the stated correlation bound of the level; the
    5-min steps keep the level from absorbing a 4-5-min freeze, which would stall the seet labels);
  * encounters: rate M(t) * u(time of day) (free 15-min profile); relays: mu * h(delay) after every seet call (free
    7-bin delay histogram on [0.2, 3] s); seet labels drawn from free probabilities w; one free peak-frequency
    histogram G on [6.8, 9.2] kHz (0.1-kHz bins) for all seet calls; seet calls are not silenced;
  * spontaneous calls of species i: M(t) * h_i(time of day) * Phi(t), h_i a free 15-min profile; their peak
    frequency and that of responses from a free histogram F_i on [1.5, 9.0] kHz;
  * responses: a call with label j at t_l adds Phi(t) A[i, j] g_j(t - t_l) to species i, g_j the stated density
    (0.3 s latency, truncated power law on [0, 480] s, 2 <= c_j <= 15 s, 0.5 <= gamma_j <= 1);
  * silence: Phi(t) = psi(t - t_a) with t_a the latest seet call before t (1 beyond 900 s); psi a free
    non-decreasing step function on 18 bins of [0, 900) s, at most 1.

Fit: stochastic EM. Each sweep visits the calls in time order and samples each call's role from its full
conditional given all other roles. The seet option of call k carries G(x_k) w(label), the encounter or relay
intensity, exp(-mu) for the relays it may evoke, and the change of the likelihood of every non-seet call between
t_k and the next seet call when the silence is restarted at t_k (sum of the log Phi changes at those calls minus
the change of the integrated intensity of all calls there, k's own responses included, on a 2-s grid). A seet call
that has relays keeps its class in that step. Then the level path is drawn by forward filtering / backward
sampling (spontaneous calls with the silenced exposure plus encounter-opening seet calls), and the M-step updates
the profiles, w, mu, h, the two mark histograms, psi (closed-form rate ratio per bin of the time since the latest
seet call given the unsilenced intensity, then a weighted isotonic projection), the delay parameters and A (exact
likelihood given the roles, exposure sum over all calls of integral Phi(t_l + s) g_j(s) ds at 25 lag-bin midpoints).
Start: every call at or above 8.45 kHz is a seet call (above 9.0 kHz it cannot be anything else), consecutive ones
0.2-3 s apart as relays; psi = 0.2. 300 sweeps with a fixed seed; the second half is averaged; the shares are the
averaged role probabilities (Rao-Blackwellised).

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

NS = 3
LAT = 0.3
KW = 480.0
REACH = LAT + KW
SPAN = 900.0
DAY = 86400.0
STEP = 300.0
LEVEL_TAU_MIN = 600.0
CELL = 2.0
NPROF = 96
NGRID = 31
LOGSPAN = 2.5
F0, FW, NF = 1.5, 0.1, 77
REG_TOP, SEET_BOTTOM = 9.0, 6.8
RELAY_LO, RELAY_HI, NRELAY = 0.2, 3.0, 7
START_KHZ = 8.45
C_BOUNDS = (2.0, 15.0)
G_BOUNDS = (0.5, 1.0)
SWEEPS = 300
PSI_EDGES = np.array([0., 10., 20., 30., 45., 60., 90., 120., 160., 200., 250., 300., 360., 420., 500., 600., 700.,
                      800., 900.])
LAG_EDGES = np.array([0., .25, .5, 1., 1.5, 2., 3., 4., 5., 7., 10., 14., 20., 28., 40., 55., 75., 100., 130., 170.,
                      210., 255., 300., 360., 420., 480.])


@njit(cache=False)
def bin_of(u, edges):
    lo = 0
    hi = edges.shape[0] - 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if u >= edges[mid]:
            lo = mid
        else:
            hi = mid
    return lo


@njit(cache=False)
def delay_pdf(lag, c, g):
    x = lag - LAT
    if x < 0.0 or x > KW:
        return 0.0
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / (1.0 - (1.0 + KW / c) ** (-g))


@njit(cache=False)
def delay_cdf(lag, c, g):
    x = lag - LAT
    if x <= 0.0:
        return 0.0
    if x >= KW:
        return 1.0
    return (1.0 - (1.0 + x / c) ** (-g)) / (1.0 - (1.0 + KW / c) ** (-g))


@njit(cache=False)
def candidate_parents(t):
    """CSR list of the earlier calls within REACH seconds of each call, with the lags."""
    n = t.shape[0]
    head = np.zeros(n + 1, np.int64)
    p = 0
    for k in range(n):
        while t[k] - t[p] > REACH:
            p += 1
        head[k + 1] = head[k] + (k - p)
    cand = np.zeros(head[n], np.int64)
    lags = np.zeros(head[n])
    p = 0
    q = 0
    for k in range(n):
        while t[k] - t[p] > REACH:
            p += 1
        for l in range(p, k):
            cand[q] = l
            lags[q] = t[k] - t[l]
            q += 1
    return head, cand, lags


@njit(cache=False)
def latest_alarm_before(k, t, is_alarm):
    m = k - 1
    while m >= 0 and t[k] - t[m] < SPAN:
        if is_alarm[m]:
            return t[m]
        m -= 1
    return -1.0


@njit(cache=False)
def silence_end(k, t, is_alarm):
    """Time at which a silence started at t[k] stops mattering: the next alarm or t[k] + SPAN."""
    n = t.shape[0]
    m = k + 1
    while m < n and t[m] - t[k] < SPAN:
        if is_alarm[m] and t[m] > t[k]:
            return t[m]
        m += 1
    return t[k] + SPAN


@njit(cache=False)
def restart_silence(t, k, until, origin, log_psi, at_call, at_cell, ncell):
    """Silence on (t[k], until) is governed by the alarm at time origin (origin < 0: no alarm)."""
    n = t.shape[0]
    m = k + 1
    while m < n and t[m] < until:
        if t[m] > t[k]:
            d = t[m] - origin
            at_call[m] = log_psi[bin_of(d, PSI_EDGES)] if (origin >= 0.0 and d < SPAN) else 0.0
        m += 1
    c = int(t[k] / CELL)
    while c < ncell:
        x = (c + 0.5) * CELL
        if x >= until:
            break
        if x > t[k]:
            d = x - origin
            at_cell[c] = log_psi[bin_of(d, PSI_EDGES)] if (origin >= 0.0 and d < SPAN) else 0.0
        c += 1


@njit(cache=False)
def silence_everywhere(t, is_alarm, log_psi, ncell):
    n = t.shape[0]
    at_call = np.zeros(n)
    at_cell = np.zeros(ncell)
    origin = -1.0
    for m in range(n):
        if origin >= 0.0 and t[m] > origin and t[m] - origin < SPAN:
            at_call[m] = log_psi[bin_of(t[m] - origin, PSI_EDGES)]
        if is_alarm[m]:
            origin = t[m]
    k = 0
    origin = -1.0
    for c in range(ncell):
        x = (c + 0.5) * CELL
        while k < n and t[k] < x:
            if is_alarm[k]:
                origin = t[k]
            k += 1
        if origin >= 0.0 and x - origin < SPAN:
            at_cell[c] = log_psi[bin_of(x - origin, PSI_EDGES)]
    return at_call, at_cell


@njit(cache=False)
def answer_intensity(t, sp, evokes, A, cs, gs, ncell):
    """Unsilenced answer intensity of all species on the cell grid, and the per-cell answer mass table."""
    width = int(REACH / CELL) + 2
    table = np.zeros((NS, width))
    for j in range(NS):
        tot = A[0, j] + A[1, j] + A[2, j]
        before = 0.0
        for q in range(width):
            upto = delay_cdf(min((q + 0.5) * CELL, REACH), cs[j], gs[j])
            table[j, q] = tot * (upto - before) / CELL
            before = upto
    out = np.zeros(ncell)
    for l in range(t.shape[0]):
        if evokes[l]:
            c0 = int(t[l] / CELL)
            for q in range(width):
                if c0 + q >= ncell:
                    break
                out[c0 + q] += table[sp[l], q]
    return out, table


@njit(cache=False)
def role_sweep(t, sp, fbin, may_reg, may_alarm, head, cand, lags, role, parent, kids, is_alarm, log_psi,
               at_call, at_cell, lam, table, evoked_at_start, spont, A, cs, gs, Freg, Gseet, arate, wlab, mu,
               relay_h, draws, p_alarm, p_answer, ncell):
    """Roles: 0 spontaneous, 1 seet call opening an encounter, 3 seet relay (parent = a seet call), 2 answer."""
    n = t.shape[0]
    w = np.zeros(4096)
    kind = np.zeros(4096, np.int64)
    src = np.zeros(4096, np.int64)
    width = table.shape[1]
    rw = (RELAY_HI - RELAY_LO) / NRELAY
    for k in range(n):
        i = sp[k]
        if role[k] == 3:
            kids[parent[k]] -= 1
        was_seet = role[k] == 1 or role[k] == 3
        if was_seet:
            is_alarm[k] = False
            restart_silence(t, k, silence_end(k, t, is_alarm), latest_alarm_before(k, t, is_alarm), log_psi,
                            at_call, at_cell, ncell)
        allow_reg = may_reg[k] and not (kids[k] > 0 and was_seet)
        allow_seet = may_alarm[k]
        phi_k = np.exp(at_call[k])
        fr = Freg[i, fbin[k]] * allow_reg
        w[0] = spont[k] * phi_k * fr
        kind[0] = 0
        src[0] = -1
        total = w[0]
        answer_w = 0.0
        m = 1
        if allow_reg:
            for q in range(head[k], head[k + 1]):
                if m >= 4000:
                    break
                l = cand[q]
                j = sp[l]
                v = A[i, j] * delay_pdf(lags[q], cs[j], gs[j]) * phi_k * fr
                w[m] = v
                kind[m] = 2
                src[m] = l
                total += v
                answer_w += v
                m += 1
        alarm_w = 0.0
        if allow_seet:
            until = silence_end(k, t, is_alarm)
            dlog = 0.0
            mm = k + 1
            while mm < n and t[mm] < until:
                if t[mm] > t[k] and not is_alarm[mm]:
                    d = t[mm] - t[k]
                    dlog += (log_psi[bin_of(d, PSI_EDGES)] if d < SPAN else 0.0) - at_call[mm]
                mm += 1
            c0 = int(t[k] / CELL)
            c = c0
            dint = 0.0
            while c < ncell:
                x = (c + 0.5) * CELL
                if x >= until:
                    break
                if x > t[k]:
                    d = x - t[k]
                    new = np.exp(log_psi[bin_of(d, PSI_EDGES)]) if d < SPAN else 1.0
                    dint += lam[c] * (new - np.exp(at_cell[c]))
                c += 1
            dlog -= dint * CELL
            common = wlab[i] * Gseet[fbin[k]] * np.exp(min(dlog - mu, 60.0))
            v = arate[k] * common
            w[m] = v
            kind[m] = 1
            src[m] = -1
            total += v
            alarm_w += v
            m += 1
            for q in range(head[k], head[k + 1]):
                if m >= 4094:
                    break
                l = cand[q]
                if not is_alarm[l] or lags[q] < RELAY_LO or lags[q] > RELAY_HI:
                    continue
                b = min(int((lags[q] - RELAY_LO) / rw), NRELAY - 1)
                v = mu * relay_h[b] / rw * common
                w[m] = v
                kind[m] = 3
                src[m] = l
                total += v
                alarm_w += v
                m += 1
        if total <= 0.0:
            # cannot happen with the stated supports; keep the previous class
            w[0] = 1.0
            total = 1.0
            kind[0] = 1 if was_seet else 0
            m = 1
        p_alarm[k] = alarm_w / total
        p_answer[k] = answer_w / total
        x = draws[k] * total
        acc = 0.0
        pick = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                pick = r
                break
        role[k] = kind[pick]
        parent[k] = src[pick]
        if kind[pick] == 3:
            kids[src[pick]] += 1
        if kind[pick] == 1 or kind[pick] == 3:
            is_alarm[k] = True
            restart_silence(t, k, silence_end(k, t, is_alarm), t[k], log_psi, at_call, at_cell, ncell)


@njit(cache=False)
def flock_path(stepk, counted, nsteps, expected, grid, prior, p_move, ru, rv, state):
    """Forward filtering / backward sampling of the shared flock level; returns jump statistics.

    counted marks the calls whose intensity carries the level (spontaneous calls of every species and the seet
    calls that open an encounter); expected[s] is their intensity per unit level integrated over step s."""
    nq = grid.shape[0]
    lg = np.log(grid)
    counts = np.zeros(nsteps)
    for k in range(stepk.shape[0]):
        if counted[k]:
            counts[stepk[k]] += 1.0
    fw = np.zeros((nsteps, nq))
    for s in range(nsteps):
        top = -1e300
        for q in range(nq):
            fw[s, q] = counts[s] * lg[q] - grid[q] * expected[s]
            if fw[s, q] > top:
                top = fw[s, q]
        for q in range(nq):
            fw[s, q] = np.exp(fw[s, q] - top)
    z = 0.0
    for q in range(nq):
        fw[0, q] *= prior[q]
        z += fw[0, q]
    for q in range(nq):
        fw[0, q] /= z
    for s in range(1, nsteps):
        z = 0.0
        for q in range(nq):
            fw[s, q] *= (1.0 - p_move) * fw[s - 1, q] + p_move * prior[q]
            z += fw[s, q]
        for q in range(nq):
            fw[s, q] /= z
    acc = 0.0
    cur = nq - 1
    for q in range(nq):
        acc += fw[nsteps - 1, q]
        if rv[nsteps - 1] <= acc:
            cur = q
            break
    state[nsteps - 1] = cur
    moves = 0.0
    sumsq = 0.0
    nfresh = 0.0
    for s in range(nsteps - 2, -1, -1):
        keep = (1.0 - p_move) * fw[s, cur]
        fresh = p_move * prior[cur]
        if ru[s] < fresh / (fresh + keep):
            moves += 1.0
            sumsq += lg[cur] ** 2
            nfresh += 1.0
            acc = 0.0
            nxt = nq - 1
            for q in range(nq):
                acc += fw[s, q]
                if rv[s] <= acc:
                    nxt = q
                    break
            cur = nxt
        state[s] = cur
    sumsq += lg[state[0]] ** 2
    nfresh += 1.0
    return moves, sumsq, nfresh


def monotone_up(y, wt):
    """Weighted least-squares non-decreasing fit (pool adjacent violators)."""
    pools = []
    for v, a in zip(y, wt):
        pools.append([v, a, 1])
        while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
            v2, a2, n2 = pools.pop()
            v1, a1, n1 = pools.pop()
            pools.append([(v1 * a1 + v2 * a2) / max(a1 + a2, 1e-300), a1 + a2, n1 + n2])
    return np.concatenate([[v] * cnt for v, _, cnt in pools])


def delay_negloglik(z, lag, exposure_bins):
    c, g = np.exp(z)
    norm = 1.0 - (1.0 + KW / c) ** (-g)
    x = np.maximum(lag - LAT, 0.0)
    ll = np.sum(np.log(np.maximum((g / c) * (1.0 + x / c) ** (-(1.0 + g)) / norm, 1e-300)))
    cdf = (1.0 - (1.0 + LAG_EDGES / c) ** (-g)) / norm
    return -(ll - len(lag) * np.log(max(float(np.sum(exposure_bins * np.diff(cdf))), 1e-300)))


def silenced_lag_exposure(t, sp, evokes, alarm_times, psi_vals, T):
    """W[j, b] = sum over evoking calls of species j of Phi(t_l + midpoint of lag bin b)."""
    mids = LAT + 0.5 * (LAG_EDGES[1:] + LAG_EDGES[:-1])
    W = np.zeros((NS, len(mids)))
    tl, sl = t[evokes], sp[evokes]
    for b, mid in enumerate(mids):
        x = tl + mid
        ok = x < T
        k = np.searchsorted(alarm_times, x, side="left") - 1
        since = x - alarm_times[np.maximum(k, 0)] if len(alarm_times) else np.full(len(x), SPAN)
        inside = (k >= 0) & (since < SPAN) if len(alarm_times) else np.zeros(len(x), bool)
        idx = np.clip(np.searchsorted(PSI_EDGES, np.where(inside, since, 0.0), side="right") - 1, 0,
                      len(PSI_EDGES) - 2)
        phi = np.where(inside, psi_vals[idx], 1.0)
        W[:, b] = np.bincount(sl[ok], weights=phi[ok], minlength=NS)
    return W


def fit(data_dir, sweeps=SWEEPS, seed=0, start_khz=START_KHZ, cell=None, mode="full"):
    global CELL
    if cell is not None:
        CELL = cell
    rng = np.random.default_rng(seed)
    calls = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = calls["time"].to_numpy(float) - t0
    sp = calls["species"].to_numpy(np.int64)
    khz = calls["peak_khz"].to_numpy(float)
    order = np.lexsort((sp, t))
    t, sp, khz = t[order], sp[order], khz[order]
    n, T = len(t), t1 - t0
    nsteps = int(np.ceil(T / STEP))
    per = int(round(STEP / CELL))
    ncell = nsteps * per
    stepk = np.minimum((t / STEP).astype(np.int64), nsteps - 1)
    tod = (((t + t0) % DAY) / DAY * NPROF).astype(np.int64) % NPROF
    step_prof = ((((np.arange(nsteps) + 0.5) * STEP + t0) % DAY) / DAY * NPROF).astype(np.int64) % NPROF
    cell_step = np.arange(ncell) // per
    fbin = np.clip(np.ceil((khz - F0) / FW - 1e-6).astype(np.int64) - 1, 0, NF - 1)
    may_reg = khz <= REG_TOP + 0.005
    may_alarm = khz >= SEET_BOTTOM - 0.005
    if mode.startswith("thr:"):
        cut = float(mode.split(":")[1])
        may_alarm = (khz >= cut) | ~may_reg
        may_reg = ~may_alarm
        start_khz = cut
    elif mode == "plain":
        may_alarm = np.zeros(len(khz), bool)
        may_reg = np.ones(len(khz), bool)
        start_khz = 99.0
    no_silence = mode in ("marks", "plain")
    head, cand, lags = candidate_parents(t)
    per_label = np.bincount(sp, minlength=NS).astype(float)
    A = np.full((NS, NS), 0.1)
    cs = np.full(NS, 5.0)
    gs = np.full(NS, 0.75)
    prof = np.repeat((1.5 * per_label / T)[:, None], NPROF, 1)
    aprof = np.full(NPROF, 1.0 / 3600.0)
    wlab = np.full(NS, 1.0 / NS)
    mu = 0.3
    relay_h = np.full(NRELAY, 1.0 / NRELAY)
    logsd = 0.6
    p_move = 1.0 - np.exp(-STEP / 1800.0)
    grid = np.exp(np.linspace(-LOGSPAN, LOGSPAN, NGRID))
    state = np.full(nsteps, NGRID // 2, np.int64)
    log_psi = np.full(len(PSI_EDGES) - 1, np.log(0.2))
    if no_silence:
        log_psi[:] = 0.0
    role = np.zeros(n, np.int64)
    parent = np.full(n, -1, np.int64)
    kids = np.zeros(n, np.int64)
    is_alarm = (may_alarm & (khz >= start_khz)) | ~may_reg
    if mode == "plain":
        is_alarm[:] = False
    role[is_alarm] = 1
    last = -1 if mode != "norelay" else 10 ** 12
    for k in np.nonzero(is_alarm)[0]:
        if 0 <= last < n and RELAY_LO <= t[k] - t[last] <= RELAY_HI:
            role[k] = 3
            parent[k] = last
            kids[last] += 1
        last = k if mode != "norelay" else last
    reg_support = (F0 + np.arange(NF) * FW) < REG_TOP - 1e-9
    seet_support = (F0 + (np.arange(NF) + 1) * FW) > SEET_BOTTOM - 1e-9
    Freg = np.zeros((NS, NF))
    Gseet = np.zeros(NF)
    widths = np.diff(PSI_EDGES)
    rw = (RELAY_HI - RELAY_LO) / NRELAY

    def update_marks():
        seet = (role == 1) | (role == 3)
        for i in range(NS):
            h = (np.bincount(fbin[(sp == i) & ~seet], minlength=NF) + 0.3) * reg_support
            Freg[i] = h / h.sum() / FW
        h = (np.bincount(fbin[seet], minlength=NF) + 0.3) * seet_support
        Gseet[:] = h / h.sum() / FW

    update_marks()
    at_call, at_cell = silence_everywhere(t, is_alarm, log_psi, ncell)
    keep_from = sweeps // 2
    sumA = np.zeros((NS, NS))
    sumF = np.zeros(NS)
    sumAl = 0.0
    sumD = 0.0
    sumP = np.zeros(len(PSI_EDGES) - 1)
    kept = 0
    seet = is_alarm.copy()
    for sweep in range(sweeps):
        exposure = np.exp(at_cell).reshape(nsteps, per).sum(1) * CELL
        expected = prof[:, step_prof].sum(0) * exposure + aprof[step_prof] * STEP
        prior = np.exp(-0.5 * (np.log(grid) / logsd) ** 2)
        prior /= prior.sum()
        if mode == "nolevel":
            level = np.ones(nsteps)
            state[:] = NGRID // 2
        else:
            moves, sumsq, nfresh = flock_path(stepk, (role == 0) | (role == 1), nsteps, expected, grid, prior,
                                              p_move, rng.random(nsteps), rng.random(nsteps), state)
            logsd = float(np.sqrt(sumsq / nfresh))
            p_move = min(max(moves / (nsteps - 1), 1e-6), 1.0 - np.exp(-STEP / LEVEL_TAU_MIN))
            level = grid[state]
        sel = role == 0
        num = np.zeros((NS, NPROF))
        np.add.at(num, (sp[sel], tod[sel]), 1.0)
        den = np.bincount(step_prof, weights=level * exposure, minlength=NPROF)
        prof = np.maximum(num / np.maximum(den, 1e-12)[None, :], 1e-12)
        opened = role == 1
        aprof = (np.bincount(tod[opened], minlength=NPROF) + 0.01) / np.maximum(
            np.bincount(step_prof, weights=level * STEP, minlength=NPROF), 1e-9)
        seet = (role == 1) | (role == 3)
        nseet = max(int(seet.sum()), 1)
        wlab = (np.bincount(sp[seet], minlength=NS) + 0.5) / (nseet + 1.5)
        relays = role == 3
        mu = (float(relays.sum()) + 1.0) / (nseet + 2.0)
        if mode == "norelay":
            mu = 0.0
        rl = t[relays] - t[parent[relays]]
        relay_h = np.bincount(np.clip(((rl - RELAY_LO) / rw).astype(np.int64), 0, NRELAY - 1),
                              minlength=NRELAY) + 0.5
        relay_h = relay_h / relay_h.sum()
        spont = level[stepk] * prof[sp, tod]
        arate = level[stepk] * aprof[tod]
        evokes = np.ones(n, bool)
        lam, table = answer_intensity(t, sp, evokes, A, cs, gs, ncell)
        lam += level[cell_step] * prof[:, step_prof[cell_step]].sum(0)
        p_alarm = np.zeros(n)
        p_answer = np.zeros(n)
        role_sweep(t, sp, fbin, may_reg, may_alarm, head, cand, lags, role, parent, kids, is_alarm, log_psi,
                   at_call, at_cell, lam, table, evokes.copy(), spont, A, cs, gs, Freg, Gseet, arate, wlab, mu,
                   relay_h, rng.random(n), p_alarm, p_answer, ncell)
        update_marks()
        # silence: rate ratio per bin of the time since the latest seet call, then non-decreasing and at most 1
        seet = (role == 1) | (role == 3)
        evokes = np.ones(n, bool)
        lam2, _ = answer_intensity(t, sp, evokes, A, cs, gs, ncell)
        lam2 += level[cell_step] * prof[:, step_prof[cell_step]].sum(0)
        seet_times = t[seet]
        if len(seet_times) == 0:
            psi = np.ones(len(PSI_EDGES) - 1)
        else:
            xc = (np.arange(ncell) + 0.5) * CELL
            kk = np.searchsorted(seet_times, xc, side="left") - 1
            since = xc - seet_times[np.maximum(kk, 0)]
            inside = (kk >= 0) & (since < SPAN)
            expected_b = np.bincount(np.searchsorted(PSI_EDGES, since[inside], side="right") - 1,
                                     weights=lam2[inside], minlength=len(PSI_EDGES) - 1) * CELL
            kc = np.searchsorted(seet_times, t, side="left") - 1
            sc = t - seet_times[np.maximum(kc, 0)]
            hit = (kc >= 0) & (sc > 0) & (sc < SPAN) & ~seet
            observed = np.bincount(np.searchsorted(PSI_EDGES, sc[hit], side="right") - 1,
                                   minlength=len(PSI_EDGES) - 1).astype(float)
            psi = (observed + 0.5) / (expected_b + 0.5)
            psi = np.minimum(monotone_up(np.minimum(psi, 1.0), expected_b + 1e-9), 1.0)
        log_psi = np.log(np.maximum(psi, 1e-3))
        if no_silence:
            psi = np.ones_like(psi)
            log_psi[:] = 0.0
        is_alarm = seet.copy()
        at_call, at_cell = silence_everywhere(t, is_alarm, log_psi, ncell)
        # answers: delay law and A given the roles, with the silenced exposure
        W = silenced_lag_exposure(t, sp, evokes, seet_times, np.exp(log_psi), T)
        ans = role == 2
        par = parent[ans]
        lag = t[ans] - t[par]
        for j in range(NS):
            mine = sp[par] == j
            if mine.sum() < 5:
                continue
            res = minimize(delay_negloglik, np.log([cs[j], gs[j]]), args=(lag[mine], W[j]), method="L-BFGS-B",
                           bounds=[tuple(np.log(C_BOUNDS)), tuple(np.log(G_BOUNDS))], options={"maxiter": 30})
            cs[j], gs[j] = np.exp(res.x)
        mass = np.array([np.sum(W[j] * np.diff((1.0 - (1.0 + LAG_EDGES / cs[j]) ** (-gs[j]))
                                               / (1.0 - (1.0 + KW / cs[j]) ** (-gs[j])))) for j in range(NS)])
        counts = np.zeros((NS, NS))
        np.add.at(counts, (sp[ans], sp[par]), 1.0)
        A = counts / np.maximum(mass[None, :], 1e-12)
        if sweep >= keep_from:
            sumA += A
            sumF += np.bincount(sp, weights=p_answer, minlength=NS) / per_label
            sumAl += float(p_alarm.sum()) / n
            sumD += float(np.sum((1.0 - psi) * widths))
            sumP += psi
            kept += 1
    return {"A": sumA / kept, "f": sumF / kept, "alarm_share": sumAl / kept, "deficit": sumD / kept,
            "psi": sumP / kept, "c": cs, "gamma": gs, "mu": mu, "seet": int(seet.sum()),
            "encounters": int((role == 1).sum()), "logsd": logsd, "dwell_s": STEP / p_move}


def estimate(data_dir, **kw):  # noqa: F811 (same output contract as the reference)
    r = fit(data_dir, **kw)
    A = np.where(r["A"] < 1e-4, 0.0, r["A"])
    return {"response_matrix": [[float(v) for v in row] for row in A.round(6)],
            "response_fraction": [float(v) for v in np.clip(r["f"], 0.0, 1.0).round(6)],
            "alarm_share": float(round(min(max(r["alarm_share"], 0.0), 1.0), 6))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="full")
    args = ap.parse_args()
    out = estimate(args.data_dir, mode=args.mode)
    with open(args.output, "w") as fh:
        json.dump(out, fh, indent=1)
