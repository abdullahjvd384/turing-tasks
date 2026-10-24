@nb.njit(parallel=True, cache=False)
def estep(R, X, ag, lw, PW, b, g, e0, e1, pinit, keep, nch):
    N, T1 = R.shape; K = ag.shape[0]; J = lw.shape[0]
    p1 = np.empty((K, J, 2, 2))
    for k in range(K):
        for j in range(J):
            for x in range(2):
                for ap in range(2):
                    p1[k, j, x, ap] = 1.0 / (1.0 + np.exp(-(ag[k] + lw[j] + b * x + g * ap)))
    em = np.empty((2, 2)); em[0, 0] = 1 - e0; em[0, 1] = e0; em[1, 0] = e1; em[1, 1] = 1 - e1
    LL = np.zeros(nch); P0 = np.zeros((nch, K, J, 2)); N1 = np.zeros((nch, K, J, 2, 2)); N0 = np.zeros((nch, K, J, 2, 2))
    CW = np.zeros((nch, J, J)); CM = np.zeros((nch, 2, 2))
    for c in nb.prange(nch):
        fa = np.empty((K, T1, J, 2)); ba = np.empty((K, T1, J, 2)); ck = np.empty((K, T1)); lk = np.empty(K)
        tr = np.empty((J, 2, J, 2))
        for i in range(c, N, nch):
            for k in range(K):
                lk[k] = -1e300
                if not keep[k]:
                    continue
                tot = 0.0
                for j in range(J):
                    for a in range(2):
                        v = pinit[k, j, a] * em[a, R[i, 0]]; fa[k, 0, j, a] = v; tot += v
                if tot <= 0:
                    continue
                for j in range(J):
                    for a in range(2):
                        fa[k, 0, j, a] /= tot
                lsum = np.log(tot); ck[k, 0] = tot
                for t in range(1, T1):
                    x = X[i, t]; tot = 0.0
                    for j2 in range(J):
                        for a in range(2):
                            acc = 0.0
                            for j in range(J):
                                pw = PW[j, j2]
                                acc += pw * (fa[k, t - 1, j, 0] * (p1[k, j2, x, 0] if a == 1 else 1 - p1[k, j2, x, 0])
                                             + fa[k, t - 1, j, 1] * (p1[k, j2, x, 1] if a == 1 else 1 - p1[k, j2, x, 1]))
                            v = acc * em[a, R[i, t]]; fa[k, t, j2, a] = v; tot += v
                    for j2 in range(J):
                        for a in range(2):
                            fa[k, t, j2, a] /= tot
                    ck[k, t] = tot; lsum += np.log(tot)
                lk[k] = lsum
            m = lk.max(); z = 0.0
            for k in range(K):
                if lk[k] > -1e299:
                    z += np.exp(lk[k] - m)
            lli = m + np.log(z); LL[c] += lli
            for k in range(K):
                if lk[k] < -1e299:
                    continue
                wk = np.exp(lk[k] - lli)
                if wk < 1e-10:
                    continue
                for j in range(J):
                    for a in range(2):
                        ba[k, T1 - 1, j, a] = 1.0
                for t in range(T1 - 1, 0, -1):
                    x = X[i, t]; rt = R[i, t]; inv = 1.0 / ck[k, t]
                    for j in range(J):
                        for ap in range(2):
                            acc = 0.0
                            for j2 in range(J):
                                pw = PW[j, j2]
                                q1 = p1[k, j2, x, ap]
                                v1 = pw * q1 * em[1, rt] * ba[k, t, j2, 1] * inv
                                v0 = pw * (1 - q1) * em[0, rt] * ba[k, t, j2, 0] * inv
                                tr[j, ap, j2, 1] = v1; tr[j, ap, j2, 0] = v0
                                acc += v1 + v0
                            ba[k, t - 1, j, ap] = acc
                    for j in range(J):
                        for ap in range(2):
                            f = wk * fa[k, t - 1, j, ap]
                            if f == 0:
                                continue
                            for j2 in range(J):
                                q1 = f * tr[j, ap, j2, 1]; q0 = f * tr[j, ap, j2, 0]
                                CW[c, j, j2] += q1 + q0
                                N1[c, k, j2, x, ap] += q1; N0[c, k, j2, x, ap] += q0
                for t in range(T1):
                    rt = R[i, t]
                    for j in range(J):
                        for a in range(2):
                            q = wk * fa[k, t, j, a] * ba[k, t, j, a]
                            CM[c, a, rt] += q
                            if t == 0:
                                P0[c, k, j, a] += q
    return LL.sum(), P0.sum(0), N1.sum(0), N0.sum(0), CW.sum(0), CM.sum(0)
