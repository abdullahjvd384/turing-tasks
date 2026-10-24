"""Structurally independent comparator for the ticket-queue task (solution/evidence/comparator.py).

Same data model as the reference (stated in the instruction) but a different model class and different estimators:
  * arrival intensity: a fixed geometric grid of L = 12 levels spanning the stated bounds [0.1, 3.0] per minute,
    a stationary law w over the grid (free weights), and a reversible two-mechanism kernel: at rate r the level is
    redrawn from w, at rate m it moves to a neighbouring grid level with a Metropolis acceptance that keeps w
    stationary; each day starts from w. (The reference: K = 6 free levels, a free transition matrix, a free initial
    law per day.)
  * patience law: a monotone piecewise-linear CDF on fixed knots (wait quantiles) fitted by maximum likelihood to the
    current-status data (no-show iff patience < wait) (the reference: the isotonic NPMLE);
  * time step 10 s (the reference: 15 s); one start from the empirical exposure ratio, L-BFGS on (w, r, m, b) with
    the transition matrix expm(Q dt) and its derivative by central differences in the 14 kernel parameters.
The exact likelihood over (intensity level, subset of pending no-shows already gone) is the stated model's, so its
recursion has the same structure as the reference's.
"""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from numba import njit
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.special import expit

DT = 1.0 / 6.0     # minutes per step (10 s)
ZM = 40
NB = 31
MAXPEND = 14
GRID = np.geomspace(0.1, 3.0, 12)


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



# ----------------------------------------------------------------------------- patience (spline MLE)
def patience_spline(tk, nk=12):
    w = tk[:, 3] - tk[:, 2]
    keep = w > 1e-9
    w, y = w[keep], (tk[keep, 5] == 0).astype(float)
    knots = np.unique(np.r_[0.0, np.quantile(w, np.linspace(0.05, 1.0, nk))])
    L = len(knots)

    def cdf(th, x):
        inc = np.exp(th[:L - 1])
        gv = np.r_[0.0, np.cumsum(inc)]
        gv = gv / (gv[-1] + np.exp(th[L - 1]))            # mass beyond the last knot
        return np.interp(x, knots, gv), gv

    def nll(th):
        G, _ = cdf(th, w)
        G = np.clip(G, 1e-9, 1 - 1e-9)
        return -np.sum(y * np.log(G) + (1 - y) * np.log1p(-G))
    th = np.zeros(L)
    th[L - 1] = 2.0
    th = minimize(nll, th, method="L-BFGS-B").x
    _, gv = cdf(th, knots)
    u = np.r_[knots, knots[-1] + 1e3]
    g = np.r_[np.maximum.accumulate(gv), 1.0]
    for i in range(1, len(g)):                           # strictly increasing for the conditional hazard
        g[i] = max(g[i], g[i - 1] + 1e-9)
    g = np.minimum(g, 1.0)
    return u, g


# ----------------------------------------------------------------------------- intensity kernel
def generator(theta):
    L = len(GRID)
    w = np.exp(theta[:L] - theta[:L].max())
    w /= w.sum()
    r, m = np.exp(theta[L]), np.exp(theta[L + 1])
    Q = r * np.tile(w, (L, 1))
    for i in range(L):
        for j in (i - 1, i + 1):
            if 0 <= j < L:
                Q[i, j] += 0.5 * m * min(1.0, w[j] / w[i])
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(1))
    return Q, w


def kernel(theta):
    Q, w = generator(theta)
    return expm(Q * DT), w


def blogs(bt):
    lb = np.zeros(NB)
    lb[1] = -np.logaddexp(0.0, -bt[0])
    for n in range(2, NB):
        lb[n] = lb[n - 1] - np.logaddexp(0.0, bt[n - 1])
    return lb


def objective(th, ctx):
    L = len(GRID)
    kt, bt = th[:L + 2], th[L + 2:]
    P, w = kernel(kt)
    lb = blogs(bt)
    ll, A, C, Gk, Xi, G0 = forward_backward(*ctx["fb"](GRID, P, w, lb))
    beta = np.exp(lb)
    gr = np.zeros_like(th)
    R = Xi / np.maximum(P, 1e-300)
    eps = 1e-6
    for k in range(L + 2):
        e = np.zeros(L + 2)
        e[k] = eps
        Pp, wp = kernel(kt + e)
        Pm, wm = kernel(kt - e)
        gr[k] = np.sum(R * (Pp - Pm)) / (2 * eps) + np.sum(G0 / np.maximum(w, 1e-300) * (wp - wm)) / (2 * eps)
    dlb = C - beta * (GRID[:, None] * A).sum(0)
    dlb[0] = 0.0
    cum = np.cumsum(dlb[::-1])[::-1]
    gr[L + 2] = cum[1] * expit(-bt[0])
    for n in range(2, NB):
        gr[L + 1 + n] = -cum[n] * expit(bt[n - 1])
    ctx["last"] = (ll, A, beta)
    return -ll, -gr


def estimate_dir(data_dir):
    centre, tk, rs = load(data_dir)
    T = float(centre["open_minutes"])
    days = int(centre["days"])
    Tm, Mm, nst = build_steps(days, tk, rs, T, DT, ZM)
    jn, wn, lo, hi = pending_ranges(tk, days, nst, T)
    if (hi - lo).max(initial=0) > MAXPEND:
        raise SystemExit("too many pending no-shows for the exact recursion")
    u, g = patience_spline(tk)
    nz = (Tm > 0) | (Mm > 0)
    zoff = np.zeros(Tm.shape[0] + 1, dtype=np.int64)
    zoff[1:] = np.cumsum(nz.sum(1))
    ss, zz = np.nonzero(nz)
    sp = (zoff, zz.astype(np.int64), Tm[ss, zz].copy(), Mm[ss, zz].copy())
    ctx = {"fb": lambda lam, P, pi0, lb: (Tm, Mm, lam, P, pi0, lb, lo, hi, jn, wn, nst, days, DT, u, g, *sp)}
    L = len(GRID)
    th = np.zeros(L + 2 + NB - 1)
    th[L] = np.log(0.05)          # redraw rate per minute
    th[L + 1] = np.log(0.2)       # neighbour-move rate per minute
    rate0 = Mm[:, 0].sum() / max(Tm[:, 0].sum(), 1e-9)
    b = np.full(NB, 0.9)
    for n in range(2, NB):
        b[n] = b[n - 1] * 0.9
    th[L + 2] = np.log(b[1] / (1 - b[1]))
    th[L + 3:] = np.log(np.expm1(-np.log(0.9)))
    th[:L] = -0.5 * (np.log(GRID / rate0)) ** 2
    r = minimize(objective, th, args=(ctx,), jac=True, method="L-BFGS-B",
                 options=dict(maxiter=4000, maxcor=30, ftol=1e-11, gtol=1e-5))
    objective(r.x, ctx)
    ll, A, beta = ctx["last"]
    lost = float((GRID[:, None] * A * (1.0 - beta)[None, :]).sum())
    return {"lost_share": lost / (lost + len(tk)), "join_2": float(beta[3]), "join_6": float(beta[7])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    Path(args.output).write_text(json.dumps(estimate_dir(args.data_dir)))


if __name__ == "__main__":
    main()
