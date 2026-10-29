"""Reference estimator: ETAS with unrecorded small earthquakes imputed as latent events (stochastic EM).

Model (stated in the instruction): every earthquake with magnitude >= M0 belongs to a temporal ETAS process with
background rate mu, productivity K 10^(alpha (m - M0)), Omori-Utsu delay density truncated to (0, 30] days and
Gutenberg-Richter magnitudes (b-value b); only earthquakes with magnitude >= Mr are recorded, and unrecorded ones
still trigger.  The likelihood of the recorded catalogue integrates over the unrecorded earthquakes, so the estimator
augments the data with them:

  * b from the recorded magnitudes (Aki-Utsu maximum likelihood; GR holds above Mr);
  * the unrecorded earthquakes of each time block (blocks hold at most two recorded earthquakes and span at most half
    a day) are re-drawn by an independence Metropolis-Hastings move whose proposal is the Poisson process with
    intensity (1 - q) lambda_{-B}(t), q = 10^(-b (Mr - M0)), lambda_{-B} the intensity created by every earthquake
    outside the block's latent set; magnitudes from GR restricted to [M0, Mr); the acceptance ratio carries the
    block's own triggering, every later earthquake's intensity and the compensator;
  * the M-step maximises the complete-data ETAS likelihood (EM over the branching structure, exact for mu, K, alpha
    given the branching probabilities; c, p numerically on a fine log-lag histogram);
  * branching ratio n = K b / (b - alpha); background share = mean posterior background probability of the recorded
    earthquakes; both averaged over the post-burn-in iterations.
  * burn-in: SQUAREM steps (Varadhan & Roland 2008) on block means of the parameters, because the imputation-maximisation
    map converges slowly when much of the triggering runs through unrecorded earthquakes; then 20 iterations of burn-in
    and averaging in blocks of 20 until three consecutive block means agree within 0.01 (at most 400 iterations).

Usage: python3 estimate.py --data-dir DIR --output FILE
"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import json
import time

import numpy as np
from numba import njit, prange
from scipy.optimize import minimize, minimize_scalar

H = 30.0                       # support of the Omori-Utsu density (days), stated
LN10 = np.log(10.0)
NB = 600                       # log-lag histogram bins for the (c, p) M-step
LS_LO = np.log(1e-7)
NCHUNK = 16


# ----------------------------------------------------------------------------------------------- E-step (parallel)
@njit(parallel=True, cache=False)
def lam_all(t, kp, j0, mu, c, p):
    n = t.size
    out = np.empty(n)
    for i in prange(n):
        lam = mu
        for j in range(j0[i], i):
            s = t[i] - t[j]
            if s > 0.0:
                lam += kp[j] * np.exp(-p * np.log1p(s / c))
        out[i] = lam
    return out


@njit(parallel=True, cache=False)
def branch_stats(t, kp, j1, lam, c, p, lslo, lshi, nbins):
    """Expected direct-offspring counts S_j and the log-lag histogram of branching probabilities."""
    n = t.size
    S = np.zeros(n)
    hist = np.zeros((NCHUNK, nbins))
    w = (lshi - lslo) / nbins
    step = (n + NCHUNK - 1) // NCHUNK
    for ch in prange(NCHUNK):
        for j in range(ch * step, min(n, (ch + 1) * step)):
            acc = 0.0
            for i in range(j + 1, j1[j]):
                s = t[i] - t[j]
                if s > 0.0:
                    r = kp[j] * np.exp(-p * np.log1p(s / c)) / lam[i]
                    acc += r
                    bi = int((np.log(s) - lslo) / w)
                    if bi < 0:
                        bi = 0
                    elif bi >= nbins:
                        bi = nbins - 1
                    hist[ch, bi] += r
            S[j] = acc
    return S, hist.sum(axis=0)


def windows(t):
    return (np.searchsorted(t, t - H, side="left").astype(np.int64),
            np.searchsorted(t, t + H, side="right").astype(np.int64))


def comp_F(t, T, c, p):
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    return (1.0 - (1.0 + np.minimum(H, T - t) / c) ** (1.0 - p)) / Z


def mstep(t, m, th, m0, T, inner):
    """inner EM iterations of the complete-data ETAS likelihood; returns theta and background probabilities."""
    mu, K, al, c, p = th
    lsb = LS_LO + (np.log(H) - LS_LO) * (np.arange(NB) + 0.5) / NB
    sb = np.exp(lsb)
    dm = m - m0
    j0, j1 = windows(t)
    bgp = None
    for _ in range(inner):
        Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
        kp = K * 10.0 ** (al * dm) * (p - 1.0) / c / Z
        lam = lam_all(t, kp, j0, mu, c, p)
        S, hist = branch_stats(t, kp, j1, lam, c, p, LS_LO, np.log(H), NB)
        bgp = mu / lam
        F = comp_F(t, T, c, p)
        mu = bgp.sum() / T
        St = S.sum()
        Sdm = (S * dm).sum()

        def nal(a):
            return -(a * LN10 * Sdm - St * np.log((10.0 ** (a * dm) * F).sum()))
        al = minimize_scalar(nal, bounds=(0.0, 1.5), method="bounded", options=dict(xatol=1e-6)).x
        g = 10.0 ** (al * dm)
        K = St / (g * F).sum()
        kap = K * g

        def ncp(x):
            cc, pp = np.exp(x[0]), 1.0 + np.exp(x[1])
            Zc = 1.0 - (1.0 + H / cc) ** (1.0 - pp)
            lf = np.log((pp - 1.0) / cc / Zc) - pp * np.log1p(sb / cc)
            return -((hist * lf).sum() - (kap * comp_F(t, T, cc, pp)).sum())
        r = minimize(ncp, [np.log(c), np.log(p - 1.0)], method="Nelder-Mead",
                     options=dict(xatol=1e-6, fatol=1e-8, maxiter=300))
        c, p = float(np.exp(r.x[0])), float(1.0 + np.exp(r.x[1]))
    return (mu, K, al, c, p), bgp


def em_fit(t, m, m0, T, th, iters=300, tol=1e-8):
    """Plain ETAS EM (used for the starting point on the recorded catalogue)."""
    prev = None
    for _ in range(iters):
        th, _ = mstep(t, m, th, m0, T, 1)
        if prev is not None and max(abs(a - b) / max(abs(b), 1e-12) for a, b in zip(th, prev)) < 1e-5:
            break
        prev = th
    return th


# ----------------------------------------------------------------------------------------------- latent moves
@njit(cache=False)
def sweep(rt, rm, rlam, rstart, edges, blo, bhi, lt, lm, llam, ln, T, mu, K, al, c, p, m0, mr, b, seed):
    np.random.seed(seed)
    Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
    pref = (p - 1.0) / c / Z
    beta = b * np.log(10.0)
    ph = 1.0 - np.exp(-beta * (mr - m0))
    nblk = edges.size - 1
    cap = lt.shape[1]
    acc = 0
    newt = np.empty(cap); newm = np.empty(cap); newl = np.empty(cap); newk = np.empty(cap)
    oldk = np.empty(cap)
    for k in range(nblk):
        a = edges[k]
        bb = edges[k + 1]
        cnt = 0
        ok = True
        nmu = np.random.poisson(ph * mu * (bb - a))
        if nmu > cap:
            continue
        for r in range(nmu):
            newt[cnt] = a + np.random.random() * (bb - a)
            cnt += 1
        lo_idx = rstart[blo[k]]
        hi_idx = rstart[k + 1]
        for j in range(lo_idx, hi_idx):
            tj = rt[j]
            lo = max(a, tj) - tj
            hi = min(bb - tj, H)
            if hi <= lo:
                continue
            kap = K * 10.0 ** (al * (rm[j] - m0))
            F0 = (1.0 - (1.0 + lo / c) ** (1.0 - p)) / Z
            F1 = (1.0 - (1.0 + hi / c) ** (1.0 - p)) / Z
            nn = np.random.poisson(ph * kap * (F1 - F0))
            if cnt + nn > cap:
                ok = False
                break
            for r in range(nn):
                u = F0 + np.random.random() * (F1 - F0)
                newt[cnt] = tj + c * ((1.0 - u * Z) ** (-1.0 / (p - 1.0)) - 1.0)
                cnt += 1
        if not ok:
            continue
        for kk in range(blo[k], k):
            if not ok:
                break
            for s_ in range(ln[kk]):
                tj = lt[kk, s_]
                lo = a - tj
                hi = min(bb - tj, H)
                if hi <= lo:
                    continue
                kap = K * 10.0 ** (al * (lm[kk, s_] - m0))
                F0 = (1.0 - (1.0 + lo / c) ** (1.0 - p)) / Z
                F1 = (1.0 - (1.0 + hi / c) ** (1.0 - p)) / Z
                nn = np.random.poisson(ph * kap * (F1 - F0))
                if cnt + nn > cap:
                    ok = False
                    break
                for r in range(nn):
                    u = F0 + np.random.random() * (F1 - F0)
                    newt[cnt] = tj + c * ((1.0 - u * Z) ** (-1.0 / (p - 1.0)) - 1.0)
                    cnt += 1
        if not ok:
            continue
        if cnt > 1:
            tmp = np.sort(newt[:cnt])
            newt[:cnt] = tmp
        for i in range(cnt):
            newm[i] = m0 - np.log(1.0 - np.random.random() * ph) / beta
            newk[i] = K * 10.0 ** (al * (newm[i] - m0)) * pref
        term = 0.0
        # proposed block: own-triggering factor and compensator
        for i in range(cnt):
            ti = newt[i]
            lamb = mu
            for j in range(lo_idx, hi_idx):
                s = ti - rt[j]
                if s > 0.0 and s <= H:
                    lamb += K * 10.0 ** (al * (rm[j] - m0)) * pref * np.exp(-p * np.log1p(s / c))
            for kk in range(blo[k], k):
                for s_ in range(ln[kk]):
                    s = ti - lt[kk, s_]
                    if s > 0.0 and s <= H:
                        lamb += K * 10.0 ** (al * (lm[kk, s_] - m0)) * pref * np.exp(-p * np.log1p(s / c))
            lamf = lamb
            for i2 in range(i):
                s = ti - newt[i2]
                if s > 0.0:
                    lamf += newk[i2] * np.exp(-p * np.log1p(s / c))
            newl[i] = lamf
            term += np.log(lamf / lamb)
            term -= newk[i] / pref * (1.0 - (1.0 + min(H, T - ti) / c) ** (1.0 - p)) / Z
        no = ln[k]
        for i in range(no):
            oldk[i] = K * 10.0 ** (al * (lm[k, i] - m0)) * pref
        for i in range(no):
            ti = lt[k, i]
            w = 0.0
            for i2 in range(i):
                s = ti - lt[k, i2]
                if s > 0.0:
                    w += oldk[i2] * np.exp(-p * np.log1p(s / c))
            term -= np.log(llam[k, i] / (llam[k, i] - w))
            term += oldk[i] / pref * (1.0 - (1.0 + min(H, T - ti) / c) ** (1.0 - p)) / Z
        # every later earthquake within H
        r_lo = rstart[k]
        r_hi = rstart[bhi[k] + 1]
        for j in range(r_lo, r_hi):
            tj = rt[j]
            d = 0.0
            for i in range(cnt):
                s = tj - newt[i]
                if s > 0.0 and s <= H:
                    d += newk[i] * np.exp(-p * np.log1p(s / c))
            for i in range(no):
                s = tj - lt[k, i]
                if s > 0.0 and s <= H:
                    d -= oldk[i] * np.exp(-p * np.log1p(s / c))
            term += np.log1p(d / rlam[j])
        for kk in range(k + 1, bhi[k] + 1):
            for s_ in range(ln[kk]):
                tj = lt[kk, s_]
                d = 0.0
                for i in range(cnt):
                    s = tj - newt[i]
                    if s > 0.0 and s <= H:
                        d += newk[i] * np.exp(-p * np.log1p(s / c))
                for i in range(no):
                    s = tj - lt[k, i]
                    if s > 0.0 and s <= H:
                        d -= oldk[i] * np.exp(-p * np.log1p(s / c))
                term += np.log1p(d / llam[kk, s_])
        if np.log(np.random.random()) < term:
            acc += 1
            for j in range(r_lo, r_hi):
                tj = rt[j]
                d = 0.0
                for i in range(cnt):
                    s = tj - newt[i]
                    if s > 0.0 and s <= H:
                        d += newk[i] * np.exp(-p * np.log1p(s / c))
                for i in range(no):
                    s = tj - lt[k, i]
                    if s > 0.0 and s <= H:
                        d -= oldk[i] * np.exp(-p * np.log1p(s / c))
                rlam[j] += d
            for kk in range(k + 1, bhi[k] + 1):
                for s_ in range(ln[kk]):
                    tj = lt[kk, s_]
                    d = 0.0
                    for i in range(cnt):
                        s = tj - newt[i]
                        if s > 0.0 and s <= H:
                            d += newk[i] * np.exp(-p * np.log1p(s / c))
                    for i in range(no):
                        s = tj - lt[k, i]
                        if s > 0.0 and s <= H:
                            d -= oldk[i] * np.exp(-p * np.log1p(s / c))
                    llam[kk, s_] += d
            for i in range(cnt):
                lt[k, i] = newt[i]
                lm[k, i] = newm[i]
                llam[k, i] = newl[i]
            ln[k] = cnt
    return acc


def block_edges(rt, T, wmax=0.5, per=2):
    """Block edges: at most `per` recorded earthquakes and at most `wmax` days per block."""
    edges = [0.0]
    cnt = 0
    for x in rt:
        while x - edges[-1] > wmax:
            edges.append(edges[-1] + wmax)
            cnt = 0
        if cnt >= per:
            edges.append(0.5 * (x + prev))
            cnt = 0
            while x - edges[-1] > wmax:
                edges.append(edges[-1] + wmax)
        cnt += 1
        prev = x
    while T - edges[-1] > wmax:
        edges.append(edges[-1] + wmax)
    edges.append(T)
    return np.asarray(edges)


def to_u(th):
    mu, K, al, c, p = th
    return np.array([np.log(mu), np.log(K), al, np.log(c), np.log(p - 1.0)])


def from_u(u, b):
    al = float(np.clip(u[2], 0.0, b - 0.05))
    return (float(np.exp(u[0])), float(np.exp(u[1])), al, float(np.exp(u[3])), float(1.0 + np.exp(u[4])))


def squarem(m0_, m1_, m2_):
    """SQUAREM step (Varadhan & Roland 2008) from three successive block means of the transformed parameters."""
    r = m1_ - m0_
    v = m2_ - 2.0 * m1_ + m0_
    nv = np.linalg.norm(v)
    a = -np.linalg.norm(r) / nv if nv > 0 else -1.0
    a = float(np.clip(a, -8.0, -1.0))
    return m0_ - 2.0 * a * r + a * a * v


def estimate(rt, rm, T, m0, mr, seed=12345, burn=20, block=20, max_iter=400, accel_len=8, accel_cycles=8,
             verbose=False):
    t_start = time.time()
    b = 1.0 / (LN10 * (rm.mean() - mr))
    q = 10.0 ** (-b * (mr - m0))
    # starting point: plain ETAS on the recorded catalogue, mapped to the complete process
    th = em_fit(rt, rm, mr, T, (0.5 * rt.size / T, 0.1, 0.5, 0.01, 1.15))
    th = (th[0] / q, th[1] * 10.0 ** (-th[2] * (mr - m0)), th[2], th[3], th[4])
    edges = block_edges(rt, T)
    nblk = edges.size - 1
    blo = (np.searchsorted(edges, edges[:-1] - H, side="right") - 1).clip(0).astype(np.int64)
    bhi = (np.searchsorted(edges, edges[1:] + H, side="left") - 1).clip(0, nblk - 1).astype(np.int64)
    rstart = np.searchsorted(rt, edges, side="left").astype(np.int64)
    rstart[-1] = rt.size
    cap = 400
    lt = np.zeros((nblk, cap)); lm = np.zeros((nblk, cap)); llam = np.ones((nblk, cap))
    ln = np.zeros(nblk, np.int64)
    nR = rt.size
    rng = np.random.default_rng(seed)
    trace = []
    means = []
    accel, cyc, cycles = accel_cycles > 0, [], 0
    for it in range(max_iter):
        mu, K, al, c, p = th
        Z = 1.0 - (1.0 + H / c) ** (1.0 - p)
        at = np.concatenate([rt] + [lt[k, :ln[k]] for k in range(nblk)])
        am = np.concatenate([rm] + [lm[k, :ln[k]] for k in range(nblk)])
        o = np.argsort(at, kind="stable")
        kp = K * 10.0 ** (al * (am[o] - m0)) * (p - 1.0) / c / Z
        j0, _ = windows(at[o])
        lam_s = lam_all(at[o], kp, j0, mu, c, p)
        lam = np.empty_like(lam_s); lam[o] = lam_s
        rlam = lam[:nR].copy()
        pos = nR
        for k in range(nblk):
            llam[k, :ln[k]] = lam[pos:pos + ln[k]]
            pos += ln[k]
        acc = sweep(rt, rm, rlam, rstart, edges, blo, bhi, lt, lm, llam, ln, T, mu, K, al, c, p, m0, mr, b,
                    int(rng.integers(1, 2 ** 31 - 1)))
        at = np.concatenate([rt] + [lt[k, :ln[k]] for k in range(nblk)])
        am = np.concatenate([rm] + [lm[k, :ln[k]] for k in range(nblk)])
        isR = np.zeros(at.size, bool); isR[:nR] = True
        o = np.argsort(at, kind="stable")
        th, bgp = mstep(at[o], am[o], th, m0, T, 3)
        n_it = th[1] * b / (b - th[2])
        f_it = float(bgp[isR[o]].mean())
        if verbose and it % 10 == 0:
            print(f"it {it}: n {n_it:.4f} fbg {f_it:.4f} theta {np.round(th, 5)} latent {ln.sum()} "
                  f"acc {acc / nblk:.2f} {'accel' if accel else 'avg'} {time.time() - t_start:.0f}s", flush=True)
        if accel:
            # burn-in: the imputation-maximisation map converges slowly when much of the triggering runs through
            # unrecorded earthquakes; SQUAREM steps on block means of the parameters jump along the slow direction
            cyc.append(to_u(th))
            if len(cyc) == 3 * accel_len:
                bm = [np.mean(cyc[i * accel_len:(i + 1) * accel_len], axis=0) for i in range(3)]
                th_old = from_u(bm[2], b)
                th = from_u(squarem(*bm), b)
                step = abs(th[1] * b / (b - th[2]) - th_old[1] * b / (b - th_old[2]))
                cycles += 1
                cyc = []
                if verbose:
                    print(f"squarem {cycles}: n {th_old[1] * b / (b - th_old[2]):.4f} -> {th[1] * b / (b - th[2]):.4f}",
                          flush=True)
                if step < 0.01 or cycles >= accel_cycles:
                    accel = False
            continue
        trace.append((n_it, f_it))
        k_avg = len(trace)
        if k_avg >= burn + block and (k_avg - burn) % block == 0:
            means.append(np.mean(trace[-block:], axis=0))
            if len(means) >= 3 and np.all(np.ptp(np.asarray(means[-3:]), axis=0) < 0.01):
                break
    post = np.asarray(trace[burn:] if len(trace) > burn else trace)
    return float(post[:, 0].mean()), float(post[:, 1].mean()), dict(iterations=it + 1, squarem_cycles=cycles, b=b,
                                                                    seconds=time.time() - t_start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    d = a.data_dir
    net = json.load(open(os.path.join(d, "network.json")))
    cat = np.loadtxt(os.path.join(d, "catalog.csv"), delimiter=",", skiprows=1, ndmin=2)
    o = np.argsort(cat[:, 0], kind="stable")
    rt, rm = cat[o, 0].astype(float), cat[o, 1].astype(float)
    n_hat, f_hat, info = estimate(rt, rm, float(net["days"]), float(net["triggering_magnitude"]),
                                  float(net["recording_magnitude"]), verbose=a.verbose)
    with open(a.output, "w") as fh:
        json.dump({"branching_ratio": n_hat, "background_fraction": f_hat}, fh)
    if a.verbose:
        print(json.dumps({"branching_ratio": n_hat, "background_fraction": f_hat, **info}))


if __name__ == "__main__":
    main()
