"""Particle filter with path sufficient statistics carried through resampling."""
import numpy as np
from numba import njit


@njit(cache=False)
def pf_stats(ts, K, tau, lS, hz, da, dwell, lsd, det, nu, P, seed, D):
    """Statistics: 0 recorded machine starts, 1 unrecorded starts, 2 spurious events, 3 sum excess, 4 sum log excess,
    5 excess count, 6 regimes, 7 sum level, 8 sum level^2."""
    np.random.seed(seed)
    nD = len(D); Ds = 86400.0 / nD
    nage = len(lS); NS = 9
    ages = np.zeros((P, K)); ready = np.zeros((P, K)); logm = np.zeros(P)
    S = np.zeros((P, NS)); newS = np.zeros((P, NS))
    for p in range(P):
        logm[p] = lsd * np.random.normal() - 0.5 * lsd * lsd
        S[p, 6] = 1.0; S[p, 7] = logm[p]; S[p, 8] = logm[p] * logm[p]
        for j in range(K):
            ages[p, j] = np.random.random() * da * nage * 0.2
            ready[p, j] = -np.random.random() * tau
    w = np.zeros(P); ll = 0.0; t_prev = 0.0
    idx = np.zeros(P, np.int64)
    new_ages = np.zeros((P, K)); new_ready = np.zeros((P, K)); new_logm = np.zeros(P)
    for e in range(len(ts)):
        t = ts[e]
        for p in range(P):
            lw = -nu * (t - t_prev)
            tc = t_prev; lm = logm[p]
            while True:
                t2 = min(tc + np.random.exponential(dwell), t)
                mv = np.exp(lm) * D[int(tc / Ds) % nD]
                for j in range(K):
                    st = max(tc, ready[p, j])
                    while t2 > st:
                        a0 = ages[p, j]; a1 = a0 + mv * (t2 - st)
                        l0 = lS[min(int(a0 / da), nage - 1)]; l1 = lS[min(int(a1 / da), nage - 1)]
                        target = l0 + np.log(np.random.random()) / (1.0 - det)
                        if target <= l1:
                            lw += det * (l1 - l0)
                            ages[p, j] = a1
                            break
                        lo = min(int(a0 / da), nage - 1); hi = min(int(a1 / da), nage - 1)
                        while hi - lo > 1:
                            mid = (lo + hi) // 2
                            if lS[mid] > target:
                                lo = mid
                            else:
                                hi = mid
                        astar = max(hi * da, a0)
                        lw += det * (lS[hi] - l0)
                        S[p, 1] += 1.0
                        if astar > 0.0:
                            S[p, 3] += astar; S[p, 4] += np.log(astar); S[p, 5] += 1.0
                        ready[p, j] = st + (astar - a0) / mv + tau
                        ages[p, j] = 0.0
                        st = ready[p, j]
                tc = t2
                if tc >= t:
                    break
                lm = lsd * np.random.normal() - 0.5 * lsd * lsd
                S[p, 6] += 1.0; S[p, 7] += lm; S[p, 8] += lm * lm
            logm[p] = lm
            mv = np.exp(lm) * D[int(t / Ds) % nD]
            tot = 0.0
            for j in range(K):
                if ready[p, j] <= t:
                    tot += hz[min(int(ages[p, j] / da), nage - 1)]
            mach = mv * det * tot
            lam = nu + mach
            lw += np.log(lam)
            w[p] = lw
            if np.random.random() * lam < mach:
                u = np.random.random() * tot; c = 0.0; ch = -1
                for j in range(K):
                    if ready[p, j] <= t:
                        c += hz[min(int(ages[p, j] / da), nage - 1)]; ch = j
                        if c >= u:
                            break
                x = ages[p, ch]
                S[p, 0] += 1.0
                if x > 0.0:
                    S[p, 3] += x; S[p, 4] += np.log(x); S[p, 5] += 1.0
                ages[p, ch] = 0.0; ready[p, ch] = t + tau
            else:
                S[p, 2] += 1.0
        mx = w.max(); s = 0.0
        for p in range(P):
            w[p] = np.exp(w[p] - mx); s += w[p]
        ll += mx + np.log(s / P)
        u0 = np.random.random() / P; cum = 0.0; q = 0
        for p in range(P):
            cum += w[p] / s
            while q < P and u0 + q / P <= cum:
                idx[q] = p; q += 1
        while q < P:
            idx[q] = P - 1; q += 1
        for p in range(P):
            i = idx[p]; new_logm[p] = logm[i]
            for j in range(K):
                new_ages[p, j] = ages[i, j]; new_ready[p, j] = ready[i, j]
            for k in range(NS):
                newS[p, k] = S[i, k]
        ages, new_ages = new_ages, ages
        ready, new_ready = new_ready, ready
        logm, new_logm = new_logm, logm
        S, newS = newS, S
        t_prev = t
    out = np.zeros(NS)
    for k in range(NS):
        out[k] = S[:, k].mean()
    return ll, out
