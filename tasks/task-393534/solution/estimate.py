"""Reference estimator: lost demand and joining probabilities of a ticket-queue service centre.

Model used (the stated class): customers arrive as a Poisson process whose intensity lambda(t) is a
latent, exogenous, piecewise-constant process; a customer who finds a free counter always takes a
ticket; otherwise the customer takes one with probability b(N), N = customers physically waiting (no-show
ticket holders who have already left are not counted), b non-increasing. Patience is independent of
everything else; no-shows are recorded at their call.

Method.
1. Patience law G: nonparametric maximum likelihood from current-status data (every ticket holder who
   waited: no-show means patience < wait, served means patience > wait), by isotonic regression.
2. Time is cut into steps of DT minutes. lambda is a K-state Markov chain on the steps (free levels,
   free transition matrix, free initial law per day). The latent state of a step is (lambda state,
   which of the currently pending no-show ticket holders have already left); every pending no-show
   leaves before its call, at a time drawn from G conditioned on that. The exact likelihood of the
   ticket-taking process given the recorded queue is computed by a forward-backward recursion over
   these states (the subset of pending no-shows is enumerated; calls are in ticket order, so pending
   no-shows leave the set at the low end and enter at the high end).
3. The parameters (log lambda levels, transition logits, initial logits, a monotone parametrisation of
   b) maximise the likelihood by L-BFGS with the exact gradient from the same recursion, from two
   starting points; the better optimum is kept.
4. lost_share = E[customers who left without a ticket | data] / (that + tickets), with
   E[...] = sum over steps and states of the posterior probability times lambda_k * integral of
   (1 - b(N_true)) over the step's busy time; join_n = b(n).
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit

DT = 0.25          # minutes per step
ZM = 40            # displayed-queue states: 0 = free counter, 1 + D for D waiting (capped)
NB = 31            # true-queue states for b: 0 = free counter, 1 + N for N waiting, last pooled
K = 6              # lambda states
MAXPEND = 14       # cap on simultaneously pending no-shows (the data stay far below)


# ----------------------------------------------------------------------------- input
def load(data_dir):
    d = Path(data_dir)
    centre = json.loads((d / "centre.json").read_text())
    raw = np.genfromtxt(d / "tickets.csv", delimiter=",", names=True, dtype=float,
                        missing_values="", filling_values=np.nan)
    ros = np.genfromtxt(d / "roster.csv", delimiter=",", names=True, dtype=float)
    ros = np.atleast_1d(ros)
    tk = np.column_stack([raw["day"], raw["ticket"], raw["join"], raw["call"], raw["end"], raw["served"]])
    tk = tk[np.lexsort((tk[:, 1], tk[:, 0]))]
    rs = np.column_stack([ros["day"], ros["start"], ros["counters"]])
    rs = rs[np.lexsort((rs[:, 1], rs[:, 0]))]
    return centre, tk, rs


# ----------------------------------------------------------------------------- step arrays
@njit(cache=True)
def build_steps(days, tk, rs, T, dt, zm):
    """Exposure Tm[s, z] (minutes in displayed state z during step s) and joins Mm[s, z] (state seen
    by the customer just before taking the ticket). z = 0: a counter is free; z = 1 + D otherwise."""
    nst = int(np.round(T / dt))
    Tm = np.zeros((days * nst, zm + 1))
    Mm = np.zeros((days * nst, zm + 1))
    n = tk.shape[0]
    ev_t = np.empty(4 * n + rs.shape[0] + 4)
    ev_k = np.empty(4 * n + rs.shape[0] + 4, dtype=np.int64)     # 0 end, 1 roster, 2 join, 3 call
    ev_v = np.empty(4 * n + rs.shape[0] + 4)
    i0 = 0
    r0 = 0
    for d in range(1, days + 1):
        i1 = i0
        while i1 < n and tk[i1, 0] == d:
            i1 += 1
        r1 = r0
        while r1 < rs.shape[0] and rs[r1, 0] == d:
            r1 += 1
        m = 0
        for i in range(i0, i1):
            ev_t[m] = tk[i, 2]; ev_k[m] = 2; ev_v[m] = 0.0; m += 1
            ev_t[m] = tk[i, 3]; ev_k[m] = 3; ev_v[m] = tk[i, 5]; m += 1
            if tk[i, 5] == 1.0:
                ev_t[m] = tk[i, 4]; ev_k[m] = 0; ev_v[m] = 0.0; m += 1
        cnt = rs[r0, 2]
        for r in range(r0 + 1, r1):
            ev_t[m] = rs[r, 1]; ev_k[m] = 1; ev_v[m] = rs[r, 2]; m += 1
        key = ev_t[:m] + ev_k[:m] * 1e-7
        order = np.argsort(key, kind="mergesort")
        out = 0
        ins = 0
        tprev = 0.0
        base = (d - 1) * nst
        for q in range(m):
            e = order[q]
            t = ev_t[e]
            if t > tprev and tprev < T:
                a = tprev
                b = min(t, T)
                z = 0 if ins < cnt else min(1 + out, zm)
                s0 = int(a / dt)
                while a < b:
                    s_end = min((s0 + 1) * dt, b)
                    Tm[base + min(s0, nst - 1), z] += s_end - a
                    a = s_end
                    s0 += 1
            if t > tprev:
                tprev = t
            k = ev_k[e]
            if k == 0:
                ins -= 1
            elif k == 1:
                cnt = ev_v[e]
            elif k == 2:
                if t < T:
                    z = 0 if ins < cnt else min(1 + out, zm)
                    Mm[base + min(int(t / dt), nst - 1), z] += 1.0
                out += 1
            else:
                out -= 1
                if ev_v[e] == 1.0:
                    ins += 1
        if tprev < T:
            a = tprev
            z = 0 if ins < cnt else min(1 + out, zm)
            s0 = int(a / dt)
            while a < T:
                s_end = min((s0 + 1) * dt, T)
                Tm[base + min(s0, nst - 1), z] += s_end - a
                a = s_end
                s0 += 1
        i0 = i1
        r0 = r1
    return Tm, Mm, nst


def pending_ranges(tk, days, nst, T):
    """No-show ticket holders sorted by (day, ticket); P_s = [lo_s, hi_s) is the set pending in step
    s (joined in or before step s, called in or after step s)."""
    ns = tk[tk[:, 5] == 0]
    S = days * nst
    a = np.empty(len(ns), dtype=np.int64)
    b = np.empty(len(ns), dtype=np.int64)
    for i, (d, _, j, c, _, _) in enumerate(ns):
        base = (int(d) - 1) * nst
        a[i] = base + min(int(j / DT), nst - 1)
        b[i] = base + (nst - 1 if c >= T else min(int(c / DT), nst - 1))
    lo = np.searchsorted(b, np.arange(S), side="left")        # first member with b >= s
    hi = np.searchsorted(a, np.arange(S), side="right")       # members with a <= s
    hi = np.maximum(hi, lo)
    return ns[:, 2].copy(), (ns[:, 3] - ns[:, 2]).copy(), lo.astype(np.int64), hi.astype(np.int64)


# ----------------------------------------------------------------------------- patience
def patience_npmle(tk):
    """Current-status NPMLE of the patience CDF: isotonic (non-decreasing) regression of the no-show
    indicator on the wait, over every ticket holder who waited. Returns knots (u, G) of a strictly
    increasing piecewise-linear CDF through the block ends, starting at (0, 0)."""
    w = tk[:, 3] - tk[:, 2]
    keep = w > 1e-9
    w, y = w[keep], (tk[keep, 5] == 0).astype(float)
    o = np.argsort(w, kind="mergesort")
    w, y = w[o], y[o]
    vals, wts, ends = [], [], []
    for wi, yi in zip(w, y):
        vals.append(yi); wts.append(1.0); ends.append(wi)
        while len(vals) > 1 and vals[-2] >= vals[-1]:
            v = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / (wts[-2] + wts[-1])
            wt = wts[-2] + wts[-1]
            e = ends[-1]
            vals.pop(); wts.pop(); ends.pop()
            vals[-1], wts[-1], ends[-1] = v, wt, e
    u = [0.0]
    g = [0.0]
    for v, e in zip(vals, ends):
        if v > g[-1] and e > u[-1]:
            u.append(e)
            g.append(v)
    u.append(u[-1] + 1e3)
    g.append(1.0)
    return np.array(u), np.array(g)


@njit(cache=True)
def G_at(x, u, g):
    if x <= 0.0:
        return 0.0
    k = np.searchsorted(u, x)
    if k >= u.shape[0]:
        return 1.0
    return g[k - 1] + (g[k] - g[k - 1]) * (x - u[k - 1]) / (u[k] - u[k - 1])


@njit(cache=True)
def q_leave(j, w, s_local, dt, u, g):
    """Probability that a no-show who joined at j (called at j + w), still present at the start of
    local step s_local (or at joining), leaves during that step."""
    t0 = max(s_local * dt - j, 0.0)
    t1 = min((s_local + 1) * dt - j, w)
    if t1 >= w:
        return 1.0
    g0 = G_at(t0, u, g)
    den = G_at(w, u, g) - g0
    if den <= 1e-12:
        return (t1 - t0) / max(w - t0, 1e-12)
    return min(max((G_at(t1, u, g) - g0) / den, 0.0), 1.0)


# ----------------------------------------------------------------------------- forward-backward
@njit(cache=True)
def popcount(x):
    c = 0
    while x:
        x &= x - 1
        c += 1
    return c


def sparse_steps(Tm, Mm):
    """Per step, the displayed states that carry exposure or tickets (usually one to three)."""
    nz = (Tm > 0) | (Mm > 0)
    cnt = nz.sum(1)
    zoff = np.zeros(Tm.shape[0] + 1, dtype=np.int64)
    zoff[1:] = np.cumsum(cnt)
    ss, zz = np.nonzero(nz)
    return zoff, zz.astype(np.int64), Tm[ss, zz].copy(), Mm[ss, zz].copy()


@njit(cache=True, nogil=True)
def emissions(zoff, zz, tv, mv, lb, lo, hi):
    """E[s, g] = sum_z Tm[s, z] b_true(z, g) and J[s, g] = sum_z Mm[s, z] log b_true(z, g) for g pending
    no-shows already gone (true index max(z - g, 1) for z >= 1, 0 for z = 0)."""
    S = zoff.shape[0] - 1
    gmax = 0
    for s in range(S):
        if hi[s] - lo[s] > gmax:
            gmax = hi[s] - lo[s]
    E = np.zeros((S, gmax + 1))
    J = np.zeros((S, gmax + 1))
    nb = lb.shape[0]
    for s in range(S):
        ng = hi[s] - lo[s]
        for gg in range(ng + 1):
            e = 0.0
            jj = 0.0
            for q in range(zoff[s], zoff[s + 1]):
                z = zz[q]
                if z == 0:
                    e += tv[q]
                    continue
                n = z - gg
                if n < 1:
                    n = 1
                if n > nb - 1:
                    n = nb - 1
                e += tv[q] * np.exp(lb[n])
                jj += mv[q] * lb[n]
            E[s, gg] = e
            J[s, gg] = jj
    return E, J


@njit(cache=True, nogil=True, error_model="numpy")
def forward_backward(Tm, Mm, lam, P, pi0, lb, lo, hi, jn, wn, nst, days, dt, u, g, zoff, zz, tv, mv):
    """Exact log-likelihood and expected statistics: A[k, n] (expected minutes in lambda state k with
    true queue index n), C[n] (expected tickets taken at true index n), Gk[k] (expected tickets taken in
    state k), Xi[k, k'] (expected transitions), G0[k] (expected initial states)."""
    S = zoff.shape[0] - 1
    Kk = lam.shape[0]
    nb = lb.shape[0]
    E, J = emissions(zoff, zz, tv, mv, lb, lo, hi)
    M = np.zeros(S)
    for s in range(S):
        for q in range(zoff[s], zoff[s + 1]):
            M[s] += mv[q]
    loglam = np.log(lam)
    # offsets of the stored forward variables
    off = np.zeros(S + 1, dtype=np.int64)
    for s in range(S):
        off[s + 1] = off[s] + Kk * (1 << (hi[s] - lo[s]))
    alpha = np.zeros(off[S])
    scale = np.zeros(S)
    semx = np.zeros(S)
    A = np.zeros((Kk, nb))
    C = np.zeros(nb)
    Gk = np.zeros(Kk)
    Xi = np.zeros((Kk, Kk))
    G0 = np.zeros(Kk)
    ll = 0.0
    big = 1 << MAXPEND
    tmp = np.zeros((Kk, big))
    tmp2 = np.zeros((Kk, big))
    bcur = np.zeros((Kk, big))
    bnext = np.zeros((Kk, big))
    logem = np.zeros((Kk, MAXPEND + 1))
    eem = np.zeros((Kk, MAXPEND + 1))
    for d in range(days):
        s0 = d * nst
        # ---- forward
        for s in range(s0, s0 + nst):
            n = hi[s] - lo[s]
            nsub = 1 << n
            for k in range(Kk):
                for gg in range(n + 1):
                    logem[k, gg] = M[s] * loglam[k] - lam[k] * E[s, gg] + J[s, gg]
            if s == s0:
                for k in range(Kk):
                    for S_ in range(nsub):
                        tmp2[k, S_] = 0.0
                    tmp2[k, 0] = pi0[k]
            else:
                sp = s - 1
                npv = hi[sp] - lo[sp]
                ex = lo[s] - lo[sp]
                for k2 in range(Kk):
                    for S_ in range(1 << npv):
                        v = 0.0
                        for k in range(Kk):
                            v += alpha[off[sp] + k * (1 << npv) + S_] * P[k, k2]
                        tmp[k2, S_] = v
                # flips of continuing present members (bits ex .. npv-1)
                for p in range(ex, npv):
                    i = lo[sp] + p
                    q = q_leave(jn[i], wn[i], sp - s0, dt, u, g)
                    bit = 1 << p
                    for S_ in range(1 << npv):
                        if S_ & bit == 0:
                            for k2 in range(Kk):
                                mov = tmp[k2, S_] * q
                                tmp[k2, S_] -= mov
                                tmp[k2, S_ | bit] += mov
                for k2 in range(Kk):
                    for S_ in range(nsub):
                        tmp2[k2, S_] = 0.0
                    for S_ in range(1 << npv):
                        tmp2[k2, S_ >> ex] += tmp[k2, S_]
            # emissions exponentiated once per (state, number gone), shifted by their maximum; if the mass
            # underflows (the largest emission sits on a state with numerically no mass), redo in log space
            mx = -1e300
            for k in range(Kk):
                for gg in range(n + 1):
                    if logem[k, gg] > mx:
                        mx = logem[k, gg]
            for k in range(Kk):
                for gg in range(n + 1):
                    eem[k, gg] = np.exp(logem[k, gg] - mx)
            tot = 0.0
            for k in range(Kk):
                for S_ in range(nsub):
                    v = tmp2[k, S_] * eem[k, popcount(S_)]
                    alpha[off[s] + k * nsub + S_] = v
                    tot += v
            if not tot > 1e-250:
                mx = -1e300
                for k in range(Kk):
                    for S_ in range(nsub):
                        if tmp2[k, S_] > 0.0:
                            v = np.log(tmp2[k, S_]) + logem[k, popcount(S_)]
                            if v > mx:
                                mx = v
                tot = 0.0
                for k in range(Kk):
                    for S_ in range(nsub):
                        v = 0.0
                        if tmp2[k, S_] > 0.0:
                            v = np.exp(np.log(tmp2[k, S_]) + logem[k, popcount(S_)] - mx)
                        alpha[off[s] + k * nsub + S_] = v
                        tot += v
            for k in range(Kk):
                for S_ in range(nsub):
                    alpha[off[s] + k * nsub + S_] /= tot
            scale[s] = tot
            semx[s] = mx
            ll += np.log(tot) + mx
        # ---- backward with statistics
        s = s0 + nst - 1
        n = hi[s] - lo[s]
        for k in range(Kk):
            for S_ in range(1 << n):
                bcur[k, S_] = 1.0
        for s in range(s0 + nst - 1, s0 - 1, -1):
            n = hi[s] - lo[s]
            nsub = 1 << n
            # posterior of step s
            tot = 0.0
            for k in range(Kk):
                for S_ in range(nsub):
                    tot += alpha[off[s] + k * nsub + S_] * bcur[k, S_]
            for k in range(Kk):
                for S_ in range(nsub):
                    pst = alpha[off[s] + k * nsub + S_] * bcur[k, S_] / tot
                    if pst == 0.0:
                        continue
                    gg = popcount(S_)
                    Gk[k] += pst * M[s]
                    for q in range(zoff[s], zoff[s + 1]):
                        z = zz[q]
                        if z == 0:
                            nn = 0
                        else:
                            nn = z - gg
                            if nn < 1:
                                nn = 1
                            if nn > nb - 1:
                                nn = nb - 1
                        A[k, nn] += pst * tv[q]
                        C[nn] += pst * mv[q]
                    if s == s0:
                        G0[k] += pst
            if s == s0:
                break
            # beta of step s-1 from beta of step s
            sp = s - 1
            npv = hi[sp] - lo[sp]
            ex = lo[s] - lo[sp]
            mx = semx[s]
            for k in range(Kk):
                for gg in range(n + 1):
                    logem[k, gg] = M[s] * loglam[k] - lam[k] * E[s, gg] + J[s, gg]
            for k in range(Kk):
                for gg in range(n + 1):
                    eem[k, gg] = np.exp(logem[k, gg] - mx)
            for k2 in range(Kk):
                for S_ in range(1 << npv):
                    tmp[k2, S_] = bcur[k2, S_ >> ex] * eem[k2, popcount(S_ >> ex)]
            for p in range(ex, npv):
                i = lo[sp] + p
                q = q_leave(jn[i], wn[i], sp - s0, dt, u, g)
                bit = 1 << p
                for S_ in range(1 << npv):
                    if S_ & bit == 0:
                        for k2 in range(Kk):
                            tmp[k2, S_] = (1.0 - q) * tmp[k2, S_] + q * tmp[k2, S_ | bit]
            # the stored scale includes exp(mx) only through normalisation: rescale consistently
            c = scale[s]
            for k in range(Kk):
                for S_ in range(1 << npv):
                    v = 0.0
                    for k2 in range(Kk):
                        v += P[k, k2] * tmp[k2, S_]
                    bnext[k, S_] = v / c
            for k in range(Kk):
                for k2 in range(Kk):
                    acc = 0.0
                    for S_ in range(1 << npv):
                        acc += alpha[off[sp] + k * (1 << npv) + S_] * tmp[k2, S_]
                    Xi[k, k2] += P[k, k2] * acc / c
            for k in range(Kk):
                for S_ in range(1 << npv):
                    bcur[k, S_] = bnext[k, S_]
    return ll, A, C, Gk, Xi, G0


# ----------------------------------------------------------------------------- parametrisation
def unpack(th, K):
    loglam = th[:K]
    P = th[K:K + K * K].reshape(K, K)
    P = np.exp(P - P.max(1, keepdims=True))
    P /= P.sum(1, keepdims=True)
    r = th[K + K * K:K + K * K + K]
    pi0 = np.exp(r - r.max())
    pi0 /= pi0.sum()
    bt = th[K + K * K + K:]
    lb = np.zeros(NB)
    lb[1] = -np.logaddexp(0.0, -bt[0])
    for n in range(2, NB):
        lb[n] = lb[n - 1] - np.logaddexp(0.0, bt[n - 1])
    return np.exp(loglam), P, pi0, lb, bt


def objective(th, ctx):
    K = ctx["K"]
    lam, P, pi0, lb, bt = unpack(th, K)
    ll, A, C, Gk, Xi, G0 = forward_backward(*ctx["fb"](lam, P, pi0, lb))
    beta = np.exp(lb)
    gr = np.zeros_like(th)
    gr[:K] = Gk - lam * (A * beta[None, :]).sum(1)
    gr[K:K + K * K] = (Xi - P * Xi.sum(1, keepdims=True)).ravel()
    gr[K + K * K:K + K * K + K] = G0 - pi0 * G0.sum()
    dlb = C - beta * (lam[:, None] * A).sum(0)
    dlb[0] = 0.0
    cum = np.cumsum(dlb[::-1])[::-1]
    gb = np.zeros(NB - 1)
    gb[0] = cum[1] * expit(-bt[0])
    for n in range(2, NB):
        gb[n - 1] = -cum[n] * expit(bt[n - 1])
    gr[K + K * K + K:] = gb
    ctx["last"] = (ll, A, lam, beta)
    ctx["nfev"] = ctx.get("nfev", 0) + 1
    return -ll, -gr


def start(Tm, Mm, levels_scale, K):
    """Starting point: levels spread around the free-counter ticket rate, sticky chain, b from the naive
    exposure ratio (made non-increasing)."""
    rate0 = Mm[:, 0].sum() / max(Tm[:, 0].sum(), 1e-9)
    lam = rate0 * np.exp(levels_scale * np.linspace(-1.0, 1.4, K))
    th = np.zeros(K + K * K + K + NB - 1)
    th[:K] = np.log(lam)
    A = np.full((K, K), np.log(0.01 / max(K - 1, 1)))
    np.fill_diagonal(A, np.log(0.99))
    th[K:K + K * K] = A.ravel()
    nz = np.zeros(NB)
    dz = np.zeros(NB)
    Z = Tm.shape[1]
    for z in range(1, Z):
        n = min(z, NB - 1)
        nz[n] += Mm[:, z].sum()
        dz[n] += Tm[:, z].sum() * rate0 * 1.5
    b = np.clip(np.where(dz > 0, nz / np.maximum(dz, 1e-9), 0.5), 0.05, 0.98)
    b[1:] = np.minimum.accumulate(b[1:])
    b = np.maximum(b, 0.01)
    th[K + K * K + K] = np.log(b[1] / (1 - b[1]))
    for n in range(2, NB):
        dd = max(np.log(b[n - 1]) - np.log(b[n]), 1e-3)
        th[K + K * K + K + n - 1] = np.log(np.expm1(min(dd, 20.0)))
    return th


def fit(Tm, Mm, ctx):
    """Two starting points, optimised in two threads (the recursion releases the GIL: 2 CPUs)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(sc):
        c = dict(ctx)
        th = start(Tm, Mm, sc, ctx["K"])
        return minimize(objective, th, args=(c,), jac=True, method="L-BFGS-B",
                        options=dict(maxiter=4000, maxcor=30, ftol=1e-11, gtol=1e-5))
    with ThreadPoolExecutor(2) as ex:
        res = list(ex.map(one, (0.9, 1.4)))
    best = min(res, key=lambda r: r.fun)
    ctx["nfev"] = sum(r.nfev for r in res)
    objective(best.x, ctx)
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    centre, tk, rs = load(args.data_dir)
    out = estimate(tk, rs, centre, K)
    Path(args.output).write_text(json.dumps(out))


def prepare(tk, rs, centre):
    T = float(centre["open_minutes"])
    days = int(centre["days"])
    Tm, Mm, nst = build_steps(days, tk, rs, T, DT, ZM)
    jn, wn, lo, hi = pending_ranges(tk, days, nst, T)
    if (hi - lo).max(initial=0) > MAXPEND:
        raise SystemExit("too many pending no-shows for the exact recursion")
    u, g = patience_npmle(tk)
    return dict(Tm=Tm, Mm=Mm, nst=nst, days=days, jn=jn, wn=wn, lo=lo, hi=hi, u=u, g=g, T=T)


def estimate(tk, rs, centre, K, ghosts=True):
    p = prepare(tk, rs, centre)
    lo, hi = p["lo"], p["hi"]
    if not ghosts:                                       # (control) no pending no-show is ever gone
        lo = hi = np.zeros_like(lo)
    sp = sparse_steps(p["Tm"], p["Mm"])
    ctx = {"K": K, "fb": lambda lam, P, pi0, lb: (p["Tm"], p["Mm"], lam, P, pi0, lb, lo, hi, p["jn"], p["wn"],
                                                   p["nst"], p["days"], DT, p["u"], p["g"], *sp)}
    fit(p["Tm"], p["Mm"], ctx)
    ll, A, lam, beta = ctx["last"]
    lost = float((lam[:, None] * A * (1.0 - beta)[None, :]).sum())
    tickets = float(len(tk))
    return {"lost_share": lost / (lost + tickets), "join_2": float(beta[3]), "join_6": float(beta[7])}


if __name__ == "__main__":
    main()
