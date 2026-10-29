"""Latent sub-threshold-event stochastic EM for ETAS (prototype of the reference).

Complete process: events with m >= m0, ETAS (mu, K, alpha, c, p; truncated Omori on (0, H]), GR b untruncated.
Recorded: m >= md.  Latent: events with m in [m0, md), imputed per time block by an independence MH move whose
proposal is the Poisson process with intensity (1 - qrec) * lambda_{-B}(t) (all events except the block's latent ones).
"""
import numpy as np, sys, time
from numba import njit
from etas_core import em_fit, bvalue, LN10, NB, LS_LO
from scipy.optimize import minimize, minimize_scalar


def simulate_flags(mu, K, alpha, b, c, p, H, T, m0, rng):
    beta = b * LN10
    nb = rng.poisson(mu * T)
    gt = rng.uniform(0, T, nb); gm = m0 + rng.exponential(1 / beta, nb)
    ts, ms, bgs = [gt], [gm], [np.ones(nb, bool)]
    Zc = 1 - (1 + H / c) ** (1 - p)
    while gt.size:
        k = rng.poisson(K * 10 ** (alpha * (gm - m0)))
        par = np.repeat(np.arange(gt.size), k)
        if par.size == 0:
            break
        u = rng.random(par.size) * Zc
        nt = gt[par] + c * ((1 - u) ** (-1.0 / (p - 1)) - 1)
        gt = nt[nt < T]; gm = m0 + rng.exponential(1 / beta, gt.size)
        ts.append(gt); ms.append(gm); bgs.append(np.zeros(gt.size, bool))
    t = np.concatenate(ts); m = np.concatenate(ms); bg = np.concatenate(bgs)
    o = np.argsort(t)
    return t[o], m[o], bg[o]


@njit(cache=False)
def kern(s, c, p, pref):
    return pref * (1.0 + s / c) ** (-p)


@njit(cache=False)
def Fcdf(s, c, p, Z):
    return (1.0 - (1.0 + s / c) ** (1.0 - p)) / Z


@njit(cache=False)
def lam_all(t, m, mu, K, al, c, p, H, m0):
    n = t.size
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    pref = (p - 1.0) / c / Z
    out = np.empty(n)
    kp = np.empty(n)
    for j in range(n):
        kp[j] = K * 10.0 ** (al * (m[j] - m0)) * pref
    j0 = 0
    for i in range(n):
        while t[i] - t[j0] > H:
            j0 += 1
        lam = mu
        for j in range(j0, i):
            s = t[i] - t[j]
            if s > 0:
                lam += kp[j] * np.exp(-p * np.log1p(s / c))
        out[i] = lam
    return out


@njit(cache=False)
def sweep(rt, rm, rlam, rstart, lt, lm, llam, ln, Bw, nblk, T, mu, K, al, c, p, H, m0, md, b, seed_arr):
    np.random.seed(seed_arr[0])
    seed_arr[0] += 1
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    pref = (p - 1.0) / c / Z
    beta = b * np.log(10.0)
    qrec = np.exp(-beta * (md - m0))
    ph = 1.0 - qrec
    nH = int(np.ceil(H / Bw)) + 1
    cap = lt.shape[1]
    acc = 0
    newt = np.empty(cap); newm = np.empty(cap); newl = np.empty(cap); newmB = np.empty(cap)
    oldmB = np.empty(cap)
    for k in range(nblk):
        a = k * Bw
        bb = min(a + Bw, T)
        # ---- proposal ----
        cnt = 0
        ok = True
        nmu = np.random.poisson(ph * mu * (bb - a))
        for r in range(nmu):
            if cnt >= cap:
                ok = False
                break
            newt[cnt] = a + np.random.random() * (bb - a); cnt += 1
        # recorded parents in [a - H, bb)
        lo_idx = rstart[max(k - nH, 0)]
        hi_idx = rstart[k + 1]
        for j in range(lo_idx, hi_idx):
            if not ok:
                break
            tj = rt[j]
            if tj < a - H:
                continue
            lo = max(a, tj) - tj; hi = min(bb - tj, H)
            if hi <= lo:
                continue
            kap = K * 10.0 ** (al * (rm[j] - m0))
            F0 = Fcdf(lo, c, p, Z); F1 = Fcdf(hi, c, p, Z)
            nn = np.random.poisson(ph * kap * (F1 - F0))
            for r in range(nn):
                if cnt >= cap:
                    ok = False
                    break
                u = F0 + np.random.random() * (F1 - F0)
                s = c * ((1.0 - u * Z) ** (-1.0 / (p - 1.0)) - 1.0)
                newt[cnt] = tj + s; cnt += 1
        # latent parents in earlier blocks
        for kk in range(max(k - nH, 0), k):
            for s_ in range(ln[kk]):
                if not ok:
                    break
                tj = lt[kk, s_]
                if tj < a - H:
                    continue
                lo = a - tj; hi = min(bb - tj, H)
                if hi <= lo:
                    continue
                kap = K * 10.0 ** (al * (lm[kk, s_] - m0))
                F0 = Fcdf(lo, c, p, Z); F1 = Fcdf(hi, c, p, Z)
                nn = np.random.poisson(ph * kap * (F1 - F0))
                for r in range(nn):
                    if cnt >= cap:
                        ok = False
                        break
                    u = F0 + np.random.random() * (F1 - F0)
                    s = c * ((1.0 - u * Z) ** (-1.0 / (p - 1.0)) - 1.0)
                    newt[cnt] = tj + s; cnt += 1
        if not ok:
            continue
        # sort proposal times, draw marks
        ordr = np.argsort(newt[:cnt])
        tmp = newt[:cnt][ordr].copy()
        for i in range(cnt):
            newt[i] = tmp[i]
            uu = np.random.random()
            newm[i] = m0 - np.log(1.0 - uu * ph) / beta
        # lambda_{-B} at proposed points and the full new lambda
        term1 = 0.0
        term2 = 0.0
        for i in range(cnt):
            ti = newt[i]
            lamb = mu
            for j in range(lo_idx, hi_idx):
                s = ti - rt[j]
                if s > 0 and s <= H:
                    lamb += K * 10.0 ** (al * (rm[j] - m0)) * kern(s, c, p, pref)
            for kk in range(max(k - nH, 0), k):
                for s_ in range(ln[kk]):
                    s = ti - lt[kk, s_]
                    if s > 0 and s <= H:
                        lamb += K * 10.0 ** (al * (lm[kk, s_] - m0)) * kern(s, c, p, pref)
            newmB[i] = lamb
            lamf = lamb
            for i2 in range(i):
                s = ti - newt[i2]
                if s > 0:
                    lamf += K * 10.0 ** (al * (newm[i2] - m0)) * kern(s, c, p, pref)
            newl[i] = lamf
            term1 += np.log(lamf / lamb)
            term2 -= K * 10.0 ** (al * (newm[i] - m0)) * Fcdf(min(H, T - ti), c, p, Z)
        # old block
        no = ln[k]
        for i in range(no):
            ti = lt[k, i]
            w = 0.0
            for i2 in range(i):
                s = ti - lt[k, i2]
                if s > 0:
                    w += K * 10.0 ** (al * (lm[k, i2] - m0)) * kern(s, c, p, pref)
            oldmB[i] = llam[k, i] - w
            term1 -= np.log(llam[k, i] / oldmB[i])
            term2 += K * 10.0 ** (al * (lm[k, i] - m0)) * Fcdf(min(H, T - ti), c, p, Z)
        # affected events: recorded in [a, bb + H], latent in blocks k+1 .. k+nH
        term3 = 0.0
        r_lo = rstart[k]
        r_hi = rstart[min(k + nH + 1, nblk)]
        for j in range(r_lo, r_hi):
            tj = rt[j]
            d = 0.0
            for i in range(cnt):
                s = tj - newt[i]
                if s > 0 and s <= H:
                    d += K * 10.0 ** (al * (newm[i] - m0)) * kern(s, c, p, pref)
            for i in range(no):
                s = tj - lt[k, i]
                if s > 0 and s <= H:
                    d -= K * 10.0 ** (al * (lm[k, i] - m0)) * kern(s, c, p, pref)
            term3 += np.log(1.0 + d / rlam[j])
        for kk in range(k + 1, min(k + nH + 1, nblk)):
            for s_ in range(ln[kk]):
                tj = lt[kk, s_]
                d = 0.0
                for i in range(cnt):
                    s = tj - newt[i]
                    if s > 0 and s <= H:
                        d += K * 10.0 ** (al * (newm[i] - m0)) * kern(s, c, p, pref)
                for i in range(no):
                    s = tj - lt[k, i]
                    if s > 0 and s <= H:
                        d -= K * 10.0 ** (al * (lm[k, i] - m0)) * kern(s, c, p, pref)
                term3 += np.log(1.0 + d / llam[kk, s_])
        la = term1 + term2 + term3
        if np.log(np.random.random()) < la:
            acc += 1
            # apply updates
            for j in range(r_lo, r_hi):
                tj = rt[j]
                d = 0.0
                for i in range(cnt):
                    s = tj - newt[i]
                    if s > 0 and s <= H:
                        d += K * 10.0 ** (al * (newm[i] - m0)) * kern(s, c, p, pref)
                for i in range(no):
                    s = tj - lt[k, i]
                    if s > 0 and s <= H:
                        d -= K * 10.0 ** (al * (lm[k, i] - m0)) * kern(s, c, p, pref)
                rlam[j] += d
            for kk in range(k + 1, min(k + nH + 1, nblk)):
                for s_ in range(ln[kk]):
                    tj = lt[kk, s_]
                    d = 0.0
                    for i in range(cnt):
                        s = tj - newt[i]
                        if s > 0 and s <= H:
                            d += K * 10.0 ** (al * (newm[i] - m0)) * kern(s, c, p, pref)
                    for i in range(no):
                        s = tj - lt[k, i]
                        if s > 0 and s <= H:
                            d -= K * 10.0 ** (al * (lm[k, i] - m0)) * kern(s, c, p, pref)
                    llam[kk, s_] += d
            for i in range(cnt):
                lt[k, i] = newt[i]; lm[k, i] = newm[i]; llam[k, i] = newl[i]
            ln[k] = cnt
    return acc


@njit(cache=False)
def estep_full(t, m, mu, K, al, c, p, H, m0, nbins, lslo):
    n = t.size
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    pref = (p - 1.0) / c / Z
    S = np.zeros(n); hist = np.zeros(nbins); bgp = np.zeros(n)
    lshi = np.log(H); w = (lshi - lslo) / nbins
    kp = np.empty(n)
    for j in range(n):
        kp[j] = K * 10.0 ** (al * (m[j] - m0)) * pref
    buf = np.empty(n)
    j0 = 0
    for i in range(n):
        while t[i] - t[j0] > H:
            j0 += 1
        lam = mu
        for j in range(j0, i):
            s = t[i] - t[j]
            v = 0.0
            if s > 0:
                v = kp[j] * np.exp(-p * np.log1p(s / c))
            buf[j] = v
            lam += v
        bgp[i] = mu / lam
        for j in range(j0, i):
            s = t[i] - t[j]
            if s > 0:
                r = buf[j] / lam
                S[j] += r
                bi = int((np.log(s) - lslo) / w)
                bi = min(max(bi, 0), nbins - 1)
                hist[bi] += r
    return bgp, S, hist


def comp_F(t, T, c, p, H):
    Z = 1 - (1 + H / c) ** (1 - p)
    return (1 - (1 + np.minimum(H, T - t) / c) ** (1 - p)) / Z


def mstep(t, m, th, m0, T, H, inner=3):
    mu, K, al, c, p = th
    lsb = LS_LO + (np.log(H) - LS_LO) * (np.arange(NB) + 0.5) / NB
    sb = np.exp(lsb); dm = m - m0
    for _ in range(inner):
        bgp, S, hist = estep_full(t, m, mu, K, al, c, p, H, m0, NB, LS_LO)
        F = comp_F(t, T, c, p, H)
        mu = bgp.sum() / T
        St = S.sum()
        nal = lambda a: -(a * LN10 * (S * dm).sum() - St * np.log(((10 ** (a * dm)) * F).sum()))
        al = minimize_scalar(nal, bounds=(0.0, 1.5), method="bounded", options=dict(xatol=1e-6)).x
        g = 10 ** (al * dm); K = St / (g * F).sum(); kap = K * g
        def ncp(x):
            cc, pp = np.exp(x[0]), 1 + np.exp(x[1])
            Z = 1 - (1 + H / cc) ** (1 - pp)
            lf = np.log((pp - 1) / cc / Z) - pp * np.log1p(sb / cc)
            return -((hist * lf).sum() - (kap * comp_F(t, T, cc, pp, H)).sum())
        r = minimize(ncp, [np.log(c), np.log(p - 1)], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-8, maxiter=300))
        c, p = np.exp(r.x[0]), 1 + np.exp(r.x[1])
    return (mu, K, al, c, p), bgp


def sem(rt, rm, m0, md, T, H, th0, iters=150, burn=40, Bw=0.5, seed=1, cap=256, verbose=True):
    b = bvalue(rm, md)
    nblk = int(np.ceil(T / Bw))
    rstart = np.searchsorted(rt, np.arange(nblk + 1) * Bw).astype(np.int64)
    rstart[-1] = rt.size
    lt = np.zeros((nblk, cap)); lm = np.zeros((nblk, cap)); llam = np.ones((nblk, cap)); ln = np.zeros(nblk, np.int64)
    th = tuple(th0)
    seed_arr = np.array([seed], np.int64)
    hist = []
    nR = rt.size
    for it in range(iters):
        mu, K, al, c, p = th
        # recompute lambdas of all events under current theta and current latent set
        at = np.concatenate([rt] + [lt[k, :ln[k]] for k in range(nblk)])
        am = np.concatenate([rm] + [lm[k, :ln[k]] for k in range(nblk)])
        isR = np.zeros(at.size, bool); isR[:nR] = True
        o = np.argsort(at, kind="stable")
        lam = lam_all(at[o], am[o], mu, K, al, c, p, H, m0)
        lam_un = np.empty_like(lam); lam_un[o] = lam
        rlam = lam_un[:nR].copy()
        pos = nR
        for k in range(nblk):
            llam[k, :ln[k]] = lam_un[pos:pos + ln[k]]; pos += ln[k]
        acc = sweep(rt, rm, rlam, rstart, lt, lm, llam, ln, Bw, nblk, T, mu, K, al, c, p, H, m0, md, b, seed_arr)
        at = np.concatenate([rt] + [lt[k, :ln[k]] for k in range(nblk)])
        am = np.concatenate([rm] + [lm[k, :ln[k]] for k in range(nblk)])
        isR = np.zeros(at.size, bool); isR[:nR] = True
        o = np.argsort(at, kind="stable")
        th, bgp = mstep(at[o], am[o], th, m0, T, H, inner=5)
        fbg = bgp[isR[o]].mean()
        n = th[1] * b / (b - th[2])
        hist.append((n, fbg) + tuple(th) + (ln.sum(), acc / nblk))
        if verbose and (it % 20 == 0 or it == iters - 1):
            print(f"   it {it}: n {n:.3f} fbg {fbg:.3f} mu {th[0]:.3f} K {th[1]:.4f} al {th[2]:.3f} c {th[3]:.4f} p {th[4]:.3f} latent {ln.sum()} acc {acc/nblk:.2f}", flush=True)
    h = np.array(hist)
    return h[burn:, 0].mean(), h[burn:, 1].mean(), h


if __name__ == "__main__":
    seed = int(sys.argv[1]); alpha = float(sys.argv[2]); delta = float(sys.argv[3]); ntar = float(sys.argv[4])
    start = sys.argv[5] if len(sys.argv) > 5 else "naive"
    T = float(sys.argv[6]) if len(sys.argv) > 6 else 3650.0
    rng = np.random.default_rng(seed)
    m0, b, c, p, H, mu = 2.0, 1.0, 0.005, 1.15, 30.0, 2.0
    K = ntar * (b - alpha) / b
    t, m, bg = simulate_flags(mu, K, alpha, b, c, p, H, T, m0, rng)
    md = m0 + delta
    rec = m >= md
    rt, rm = t[rec], m[rec]
    fbg_true = bg[rec].mean()
    print(f"seed {seed} a {alpha} d {delta} n {ntar}: complete {t.size} recorded {rec.sum()} fbg_true {fbg_true:.3f} n_true {ntar}", flush=True)
    t0 = time.time()
    thn, _, _ = em_fit(rt, rm, md, T, H)
    bh = bvalue(rm, md)
    print(f"  naive: n_app {thn[1]*bh/(bh-thn[2]):.3f} fbg {thn[0]*T/rt.size:.3f} ({time.time()-t0:.0f}s)", flush=True)
    q = 10 ** (-bh * delta)
    if start == "naive":
        th0 = (thn[0] / q, thn[1] * 10 ** (-thn[2] * delta), thn[2], thn[3], thn[4])
    elif start == "low":
        th0 = (rt.size / T / q * 0.8, 0.2 * (bh - 0.5) / bh, 0.5, 0.01, 1.2)
    else:
        th0 = (rt.size / T / q * 0.15, 0.9 * (bh - 0.5) / bh, 0.5, 0.01, 1.2)
    t0 = time.time()
    n_hat, fbg_hat, h = sem(rt, rm, m0, md, T, H, th0, iters=int(sys.argv[7]) if len(sys.argv) > 7 else 150)
    print(f"  SEM ({start}): n {n_hat:.3f} (err {n_hat-ntar:+.3f})  fbg {fbg_hat:.3f} (err {fbg_hat-fbg_true:+.3f})  {time.time()-t0:.0f}s", flush=True)
