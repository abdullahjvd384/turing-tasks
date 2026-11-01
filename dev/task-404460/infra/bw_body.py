def baum_welch(cnt, expo, Lk, P, pi0, u):
    """One Baum-Welch pass for one instrument: counts cnt[t] ~ Poisson(L_state * expo[t]).
    Returns one level path drawn from the posterior (backward sampling with uniforms u), new Lk, P, pi0
    and the log-likelihood."""
    T = cnt.shape[0]; K = Lk.shape[0]
    al = np.zeros((T, K)); be = np.zeros((T, K)); em = np.zeros((T, K)); sc = np.zeros(T)
    for t in range(T):
        mx = -1e300
        for k in range(K):
            v = cnt[t] * np.log(Lk[k]) - Lk[k] * expo[t]
            em[t, k] = v
            if v > mx:
                mx = v
        for k in range(K):
            em[t, k] = np.exp(em[t, k] - mx)
        sc[t] = mx
    ll = 0.0
    tot = 0.0
    for k in range(K):
        al[0, k] = pi0[k] * em[0, k]; tot += al[0, k]
    for k in range(K):
        al[0, k] /= tot
    ll += np.log(tot) + sc[0]
    for t in range(1, T):
        tot = 0.0
        for k in range(K):
            v = 0.0
            for j in range(K):
                v += al[t - 1, j] * P[j, k]
            al[t, k] = v * em[t, k]; tot += al[t, k]
        for k in range(K):
            al[t, k] /= tot
        ll += np.log(tot) + sc[t]
    for k in range(K):
        be[T - 1, k] = 1.0
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for j in range(K):
            v = 0.0
            for k in range(K):
                v += P[j, k] * em[t + 1, k] * be[t + 1, k]
            be[t, j] = v; tot += v
        for j in range(K):
            be[t, j] /= tot
        z = 0.0
        for j in range(K):
            for k in range(K):
                z += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k]
        for j in range(K):
            for k in range(K):
                xi[j, k] += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k] / z
    num = np.zeros(K); den = np.zeros(K); g0 = np.zeros(K)
    for t in range(T):
        tot = 0.0
        for k in range(K):
            tot += al[t, k] * be[t, k]
        for k in range(K):
            g = al[t, k] * be[t, k] / tot
            num[k] += g * cnt[t]; den[k] += g * expo[t]
            if t == 0:
                g0[k] = g
    # backward sampling of one path from the filtered probabilities
    EL = np.zeros(T)
    acc = 0.0; cur = K - 1
    for k in range(K):
        acc += al[T - 1, k]
        if u[T - 1] <= acc:
            cur = k; break
    EL[T - 1] = Lk[cur]
    w = np.zeros(K)
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for k in range(K):
            w[k] = al[t, k] * P[k, cur]; tot += w[k]
        x = u[t] * tot; acc = 0.0; nk = K - 1
        for k in range(K):
            acc += w[k]
            if x <= acc:
                nk = k; break
        cur = nk
        EL[t] = Lk[cur]
    Lnew = np.empty(K)
    for k in range(K):
        Lnew[k] = (num[k] + 0.05) / (den[k] + 0.05 / Lk[k])
    Pn = np.empty((K, K))
    for j in range(K):
        s = 0.0
        for k in range(K):
            Pn[j, k] = xi[j, k] + 0.1
            s += Pn[j, k]
        for k in range(K):
            Pn[j, k] /= s
        # the stated bound corr(L(t), L(t + u)) >= 1 - u / 1200 caps the probability of leaving a state
        # within one step at DT / 1200 (a chain that leaves faster decorrelates faster than the bound)
        off = 1.0 - Pn[j, j]
        if off > LEAVE_MAX:
            for k in range(K):
                if k != j:
                    Pn[j, k] *= LEAVE_MAX / off
            Pn[j, j] = 1.0 - LEAVE_MAX
    return EL, Lnew, Pn, g0 * 0.9 + 0.1 / K, ll

