"""Correct alternative for listener-pool-dispersion, independent of solution/estimate.py in every unstated part.

Shares only the stated model (binomial answers of the census listeners after 1.5 s plus a truncated power-law delay on
[0, 120] s, salience i.i.d. per song, a hidden activity level, a daily shape). Differs from the reference in:
  * salience: explicitly SAMPLED per song each sweep from its full conditional (data augmentation), not integrated out;
    the law on a 49-point grid on [0, 3.2] is re-estimated each sweep by EM given the current answer counts, after 30
    sweeps at the dispersed start (the reference: collapsed answer weights, 33 points, from the first sweep);
  * activity level: an 8-state hidden Markov chain per species with FREE state rates (re-estimated each sweep) and one
    switching probability, on 120-s slots (the reference: a jump process on a fixed 31-point log grid, 60-s slots);
  * answer weights use the sampled salience of the candidate parent: (M_ij - h_il) nu_l q_ij g_j(lag) / (1 - nu_l q_ij G_l);
  * q_ij by Newton steps on the binomial score with the sampled saliences; the daily profile on 30-min bins normalised per
    species.
The stated busy period (d = 2 s + Exp(mean 0.5 s) after each onset; a song meant during it is sung at its end) is handled
as the stated model requires: each song carries a sampled flag 'waited behind song l' for the songs l of its species 2-5 s before
it (intended onset then in (t_l, t_k), one male, l excluded as parent, delay interval-censored); otherwise it is scaled by
the expected share of the species' males that are not busy.
Self-contained; nothing is imported from the reference. 500 sweeps (guard 500 s), the second half averaged.

usage: python3 independent.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

S = 3
LAT = 1.5
HORIZON = 120.0
PAUSE = 2.0          # stated busy period of every male: PAUSE + Exp(mean PEXP) s after each onset
PEXP = 0.5
PMAX = 5.0           # longer busy periods (probability e^-6) are ignored
WINDOW = LAT + HORIZON + PMAX
DAYSEC = 86400.0
NPROF = 48
SLOT = 120.0
NSTATE = 8
GRID = np.linspace(0.0, 3.2, 49)
PTOP = 0.995
FREEZE = int(os.environ.get("IND_FREEZE", "30"))
TRACE = bool(os.environ.get("IND_TRACE"))


@njit(cache=False)
def g_pdf(s, c, a):
    x = s - LAT
    if x < 0.0 or x > HORIZON:
        return 0.0
    return (a / c) * (1.0 + x / c) ** (-(1.0 + a)) / (1.0 - (1.0 + HORIZON / c) ** (-a))


@njit(cache=False)
def g_cdf(s, c, a):
    x = s - LAT
    if x <= 0.0:
        return 0.0
    if x >= HORIZON:
        return 1.0
    return (1.0 - (1.0 + x / c) ** (-a)) / (1.0 - (1.0 + HORIZON / c) ** (-a))


@njit(cache=False)
def kernel_cost(x, lags, lower, open_time, wts, inside):
    """inside: total weight of the songs whose delay law lies wholly inside the record; open_time / wts: the others.
    lower >= 0: answers that waited for the end of a busy period (delay only known to lie in [lower, lag])."""
    c = math.exp(x[0]); a = math.exp(x[1])
    tot = 0.0
    for r in range(lags.shape[0]):
        s = lags[r]
        if lower[r] >= 0.0:
            tot += math.log(max(g_cdf(s, c, a) - g_cdf(lower[r], c, a), 1e-300))
        else:
            tot += math.log(max(g_pdf(s, c, a), 1e-300))
    z = inside
    for b in range(open_time.shape[0]):
        z += wts[b] * g_cdf(open_time[b], c, a)
    return -(tot - lags.shape[0] * math.log(z))


@njit(cache=False)
def pause_marks(t, sp):
    """wait[k, :]: up to two songs of k's species 2-3 s before k (k may have waited for the end of their singer's busy
    period); busy[k]: expected number of males of the species busy at t_k (each song of the species in the 3 s before
    counts with P(busy period longer than its age))."""
    n = t.shape[0]
    wait = np.full((n, 4), -1, np.int64); busy = np.zeros(n)
    first = 0
    for k in range(n):
        while t[k] - t[first] > PMAX + 0.0015:
            first += 1
        c = 0
        for l in range(first, k):
            if sp[l] != sp[k]:
                continue
            age = t[k] - t[l]
            if age < PAUSE - 0.0015:
                busy[k] += 1.0
            else:
                busy[k] += math.exp(-max(age - PAUSE, 0.0) / PEXP)
                if c < 4:
                    wait[k, c] = l; c += 1
    return wait, busy


@njit(cache=False)
def window_lists(t):
    n = t.shape[0]
    off = np.zeros(n + 1, np.int64)
    first = 0
    for k in range(n):
        while t[k] - t[first] > WINDOW:
            first += 1
        cnt = 0
        for l in range(first, k):
            if t[k] - t[l] > LAT:
                cnt += 1
        off[k + 1] = off[k] + cnt
    cand = np.empty(off[n], np.int64); dt = np.empty(off[n])
    first = 0; c = 0
    for k in range(n):
        while t[k] - t[first] > WINDOW:
            first += 1
        for l in range(first, k):
            if t[k] - t[l] > LAT:
                cand[c] = l; dt[c] = t[k] - t[l]; c += 1
    return off, cand, dt


@njit(cache=False)
def hmm_draw(counts, base, rates, stay, u):
    """FFBS for one species: slots with counts and base exposure, NSTATE free rates, sticky chain."""
    m = counts.shape[0]; K = rates.shape[0]
    f = np.empty((m, K)); st = np.empty(m, np.int64)
    for s in range(m):
        mx = -1e300
        for k in range(K):
            f[s, k] = counts[s] * math.log(rates[k]) - rates[k] * base[s]
            mx = max(mx, f[s, k])
        z = 0.0
        for k in range(K):
            pr = 1.0 / K if s == 0 else stay * f[s - 1, k] + (1.0 - stay) / K
            f[s, k] = math.exp(f[s, k] - mx) * pr
            z += f[s, k]
        for k in range(K):
            f[s, k] /= z
    acc = 0.0; cur = K - 1
    for k in range(K):
        acc += f[m - 1, k]
        if u[m - 1] <= acc:
            cur = k; break
    st[m - 1] = cur
    for s in range(m - 2, -1, -1):
        z = 0.0
        for k in range(K):
            z += f[s, k] * (stay * (1.0 if k == cur else 0.0) + (1.0 - stay) / K)
        acc = 0.0; nxt = K - 1
        for k in range(K):
            acc += f[s, k] * (stay * (1.0 if k == cur else 0.0) + (1.0 - stay) / K) / z
            if u[s] <= acc:
                nxt = k; break
        cur = nxt; st[s] = cur
    return st


@njit(cache=False)
def label_pass(sp, t, sl, pb, off, cand, dt, rate_sl, prof, q, M, cc, aa, kind, par, way, h, nu, G, u, pans, wait, busy,
               cen):
    n = sp.shape[0]
    w = np.empty(16384); src = np.empty(16384, np.int64); wy = np.empty(16384, np.int64)
    for k in range(n):
        i = sp[k]
        if kind[k] == 1:
            h[par[k], i] -= 1
        base = rate_sl[i, sl[k]] * prof[i, pb[k]]
        avail = max(cen[i] - busy[k], 0.0) / cen[i]
        m = 0; tot = 0.0; sp_w = 0.0
        for opt in range(5):                    # 0: sung when intended; > 0: waited behind wait[k, opt - 1]
            if opt == 0:
                behind = -1; span = 0.0; fd = 1.0
                ws = base * avail
            else:
                behind = wait[k, opt - 1]
                if behind < 0:
                    break
                span = t[k] - t[behind]
                fd = math.exp(-max(span - PAUSE, 0.0) / PEXP) / PEXP
                ws = base * span / cen[i] * fd
            if ws > 0.0:
                w[m] = ws; src[m] = -1; wy[m] = behind; tot += ws; sp_w += ws; m += 1
            for r in range(off[k], off[k + 1]):
                if m >= 16380:
                    break
                l = cand[r]; j = sp[l]
                if l == behind:
                    continue
                fr = M[i, j] - h[l, i]
                if fr <= 0 or nu[l] <= 0.0 or q[i, j] <= 0.0:
                    continue
                p = nu[l] * q[i, j]
                if opt == 0:
                    dens = g_pdf(dt[r], cc[j], aa[j])
                    share = avail
                    if j == i and dt[r] < PMAX:
                        bl = 1.0 if dt[r] < PAUSE else math.exp(-(dt[r] - PAUSE) / PEXP)
                        share = bl * max(cen[i] - 1 - (busy[k] - bl), 0.0) / max(cen[i] - 1, 1) + (1.0 - bl) * avail
                    v = fr * dens * share * p / (1.0 - min(p * G[l], PTOP))
                else:
                    dens = g_cdf(dt[r], cc[j], aa[j]) - g_cdf(dt[r] - span, cc[j], aa[j])
                    v = fr / cen[i] * fd * dens * p / (1.0 - min(p * G[l], PTOP))   # one male; hears l w.p. M_ij / n_i
                if v > 0.0:
                    w[m] = v; src[m] = l; wy[m] = behind; tot += v; m += 1
        if m == 0:
            kind[k] = 0; par[k] = -1; way[k] = -1; pans[k] = 0.0
            continue
        pans[k] = 1.0 - sp_w / tot
        x = u[k] * tot; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += w[r]
            if x <= acc:
                pick = r; break
        way[k] = wy[pick]
        if src[pick] < 0:
            kind[k] = 0; par[k] = -1
        else:
            kind[k] = 1; par[k] = src[pick]
            h[src[pick], i] += 1


@njit(cache=False)
def draw_salience(sp, h, G, q, M, grid, logp, u, nu):
    """Sample every song's salience from its full conditional on the grid."""
    K = grid.shape[0]; lw = np.empty(K)
    for l in range(sp.shape[0]):
        j = sp[l]; mx = -1e300
        for g in range(K):
            v = logp[g]; x = grid[g]
            for i in range(S):
                if M[i, j] == 0:
                    continue
                p = x * q[i, j]
                if h[l, i] > 0:
                    if p <= 0.0:
                        v = -1e300; break
                    v += h[l, i] * math.log(p)
                if M[i, j] > h[l, i]:
                    v += (M[i, j] - h[l, i]) * math.log(1.0 - min(p * G[l], PTOP))
            lw[g] = v; mx = max(mx, v)
        z = 0.0
        for g in range(K):
            lw[g] = math.exp(lw[g] - mx) if lw[g] > -1e299 else 0.0
            z += lw[g]
        x = u[l] * z; acc = 0.0; pick = K - 1
        for g in range(K):
            acc += lw[g]
            if x <= acc:
                pick = g; break
        nu[l] = grid[pick]


def law_em(sp, h, G, q, M, law, iters=25):
    """EM for the salience law on GRID given the current answer counts (salience integrated out per song)."""
    key = (sp * 64 + h[:, 0]) * 4096 + h[:, 1] * 64 + h[:, 2]
    full = G >= 1.0
    uk, inv, cnt = np.unique(key[full], return_inverse=True, return_counts=True)
    rep = np.nonzero(full)[0][np.unique(inv, return_index=True)[1]]
    rows = np.r_[rep, np.nonzero(~full)[0]]
    wts = np.r_[cnt.astype(float), np.ones((~full).sum())]
    ll = np.zeros((len(rows), len(GRID)))
    for i in range(S):
        for j in range(S):
            if M[i, j] == 0:
                continue
            r = sp[rows] == j
            hh = h[rows[r], i][:, None]; p = GRID[None, :] * q[i, j]
            pg = np.minimum(p * G[rows[r]][:, None], PTOP)
            ll[r] += hh * np.log(np.maximum(p, 1e-300)) + (M[i, j] - hh) * np.log1p(-pg)
    lik = np.exp(ll - ll.max(1, keepdims=True))
    for _ in range(iters):
        post = lik * law[None, :]
        post /= post.sum(1, keepdims=True)
        law = (wts[:, None] * post).sum(0) / wts.sum()
    return law


def newton_q(hc, Mij, nu, G, q0, qmax):
    if Mij == 0:
        return 0.0
    if hc.sum() == 0:
        return 1e-7
    q = min(max(q0, 1e-6), qmax)
    rest = Mij - hc
    for _ in range(30):
        p = np.minimum(nu * q * G, PTOP)
        d1 = hc.sum() / q - (rest * nu * G / (1.0 - p)).sum()
        d2 = -hc.sum() / q ** 2 - (rest * (nu * G) ** 2 / (1.0 - p) ** 2).sum()
        step = d1 / d2
        q = min(max(q - step, 1e-7), qmax)
        if abs(step) < 1e-10:
            break
    return q


def run(data_dir, sweeps=500, seed=7, budget=500.0):
    t_go = time.time()
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    cen = pd.read_csv(os.path.join(data_dir, "census.csv")).sort_values("species")["individuals"].to_numpy(int)
    a0, a1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - a0; sp = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, sp = t[o], sp[o]
    n = len(t); T = a1 - a0
    M = np.array([[cen[i] - (i == j) for j in range(S)] for i in range(S)], np.int64)
    nsl = int(np.ceil(T / SLOT))
    sl = np.minimum((t / SLOT).astype(np.int64), nsl - 1)
    pb = (((t + a0) % DAYSEC) / (DAYSEC / NPROF)).astype(np.int64) % NPROF
    slot_pb = ((((np.arange(nsl) + 0.5) * SLOT + a0) % DAYSEC) / (DAYSEC / NPROF)).astype(np.int64) % NPROF
    opent = T - t
    off, cand, dt = window_lists(t)
    wait, busy = pause_marks(t, sp)
    nsp = np.bincount(sp, minlength=S).astype(float)
    q = np.where(M > 0, 0.06 / np.maximum(M, 1), 0.0)
    cc = np.full(S, 2.5); aa = np.full(S, 1.1)
    prof = np.ones((S, NPROF))
    rates = np.tile(np.exp(np.linspace(-1.8, 1.8, NSTATE)), (S, 1)) * (0.6 * nsp / T)[:, None]
    stay = 0.97
    rate_sl = np.repeat((0.6 * nsp / T)[:, None], nsl, 1)
    law = np.where(GRID <= 3.0, 1.0, 1e-9); law[0] = law.sum(); law /= law.sum()
    nu = GRID[rng.choice(len(GRID), n, p=law)]
    kind = np.zeros(n, np.int64); par = np.full(n, -1, np.int64); way = np.full(n, -1, np.int64)
    h = np.zeros((n, S), np.int64); pans = np.zeros(n)
    tail = np.nonzero(opent < WINDOW)[0]
    G = np.ones(n)
    keep = []
    for it in range(sweeps):
        label_pass(sp, t, sl, pb, off, cand, dt, rate_sl, prof, q, M, cc, aa, kind, par, way, h, nu, G, rng.random(n),
                   pans, wait, busy, cen)
        draw_salience(sp, h, G, q, M, GRID, np.log(np.maximum(law, 1e-300)), rng.random(n), nu)
        if it >= FREEZE:
            # the law: EM on the grid given the current answer counts (salience integrated out per song); the sampled
            # saliences serve only the labels and q. Held at the dispersed start for the first FREEZE sweeps so that
            # the labels form before the law is first estimated.
            law = law_em(sp, h, G, q, M, law)
        # activity level: HMM states and free rates per species
        spont = kind == 0
        sw = 0
        for i in range(S):
            cnt = np.bincount(sl[spont & (sp == i)], minlength=nsl).astype(float)
            base = prof[i, slot_pb] * SLOT
            st = hmm_draw(cnt, base, rates[i], stay, rng.random(nsl))
            for k in range(NSTATE):
                sel = st == k
                # conjugate update with a weak gamma prior centred on the current rate (keeps empty states finite)
                rates[i, k] = (cnt[sel].sum() + 0.5) / (base[sel].sum() + 0.5 / max(rates[i, k], 1e-12))
            rate_sl[i] = rates[i, st]
            sw += int((st[1:] != st[:-1]).sum())
        stay = min(max(1.0 - sw / (S * (nsl - 1)) * NSTATE / (NSTATE - 1), 0.5), 0.9999)
        # daily profile (relative to the level), mean 1 per species
        for i in range(S):
            num = np.bincount(pb[spont & (sp == i)], minlength=NPROF).astype(float)
            den = np.bincount(slot_pb, weights=rate_sl[i] * SLOT, minlength=NPROF)
            pr = num / np.maximum(den, 1e-12)
            prof[i] = np.maximum(pr / pr.mean(), 1e-6)
        # answers: q by Newton, kernels by truncated likelihood
        qmax = PTOP / GRID[np.nonzero(law > 1e-4)[0].max()]
        for i in range(S):
            for j in range(S):
                sel = sp == j
                q[i, j] = newton_q(h[sel, i], M[i, j], nu[sel], G[sel], q[i, j], qmax) if M[i, j] > 0 else 0.0
        isa = kind == 1; pa = par[isa]
        wk = way[isa]
        low = np.where(wk >= 0, np.maximum(t[np.maximum(wk, 0)] - t[pa], 0.0), -1.0)
        for j in range(S):
            sel = sp[pa] == j
            if sel.sum() < 5:
                continue
            cj = sp == j
            cut = cj & (opent < WINDOW)
            r = minimize(kernel_cost, np.log([cc[j], aa[j]]),
                         args=(t[isa][sel] - t[pa][sel], low[sel], opent[cut], nu[cut], float(nu[cj & ~cut].sum())),
                         method="L-BFGS-B", bounds=[(0.0, math.log(10.0)), (math.log(0.7), math.log(1.5))],
                         options={"maxiter": 25})
            cc[j], aa[j] = np.exp(r.x)
        G[:] = 1.0
        for k in tail:
            G[k] = g_cdf(opent[k], cc[sp[k]], aa[sp[k]])
        mu = float(nu.mean())
        if TRACE and it % 25 == 0:
            print(it, round(float(nu.var() / mu ** 2), 4), round(float(((GRID - (GRID*law).sum())**2*law).sum()/(GRID*law).sum()**2), 4), flush=True)
        keep.append((M * q * mu, np.bincount(sp, weights=pans, minlength=S) / nsp, float(nu.var() / mu ** 2)))
        if time.time() - t_go > budget and it >= 99:
            break
    half = keep[len(keep) // 2:]
    return (sum(x[0] for x in half) / len(half), sum(x[1] for x in half) / len(half),
            sum(x[2] for x in half) / len(half), len(keep))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    A, f, V, _ = run(a.data_dir, budget=float(os.environ.get("LPD_BUDGET", "500")))
    A = np.where(A < 1e-4, 0.0, A)
    out = {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
           "response_fraction": [float(x) for x in np.clip(f, 0, 1).round(6)],
           "salience_variance": float(round(max(V, 0.0), 6))}
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
