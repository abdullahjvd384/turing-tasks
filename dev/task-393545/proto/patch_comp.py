"""Patch est.py: add LEVELMODE=ar1 (log-AR(1) level, full transition forward-backward) and EFFMODE=product."""
s = open("est.py", encoding="utf-8").read()

s = s.replace('''def eff_classes(t, c, outs, opens):''', '''PROD_EDGES = np.array([0.0, 10, 25, 50, 100, 175, 250, 350, WIN + 1e-9])
NPB = len(PROD_EDGES) - 1


def prod_features(t, c, outs):
    """F[l] = counts of own recorded spikes per age bin in the preceding 500 ms, plus an artifact flag."""
    N = len(t); F = np.zeros((N, NPB + 1)); last = [[] for _ in range(D)]
    oa = outs[:, 0] if len(outs) else np.zeros(0); ob = outs[:, 1] if len(outs) else np.zeros(0)
    for k in range(N):
        j = c[k]; h = last[j]
        while h and t[k] - h[0] >= WIN:
            h.pop(0)
        for s_ in h:
            F[k, int(np.searchsorted(PROD_EDGES, t[k] - s_, side="right") - 1)] += 1
        F[k, NPB] = float(np.any((ob > t[k] - WIN) & (oa < t[k])))
        h.append(t[k])
    return F


def eff_classes(t, c, outs, opens):''', 1)

s = s.replace('''    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo, sbin=sbin, nst=nst, nsteps=S * nst,
                ca=ca, cb=cb, cn=cn, kptr=kptr, pl=pl, lag=lag, lagbin=lagbin, cls=cls)''', '''    F = prod_features(t, c, outs) if MODE == "product" else None
    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo, sbin=sbin, nst=nst, nsteps=S * nst,
                ca=ca, cb=cb, cn=cn, kptr=kptr, pl=pl, lag=lag, lagbin=lagbin, cls=cls, F=F)''', 1)

LEVEL_CODE = '''LEVELMODE = os.environ.get("LEVELMODE", "jump")


@njit(cache=False, parallel=True)
def level_posterior_mat(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, Tm, pri):
    """Forward-backward with a general transition matrix Tm (AR(1) on log level); fresh draw from pri at each
    block start. Returns r, zeta, EL, expected transition counts XI (Q x Q), expected initial counts, ll."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    logem = np.zeros((D, nsteps, Qn))
    for n in range(N):
        i = c[n]; ph = phi[i, binidx[n]]
        for q in range(Qn):
            logem[i, step[n], q] += np.log(Lq[q] * ph + e[n])
    post = np.zeros((D, nsteps, Qn)); EL = np.zeros((D, nsteps))
    XI = np.zeros((D * S, Qn, Qn)); INI = np.zeros((D * S, Qn)); ch_ll = np.zeros(D * S)
    for ch in prange(D * S):
        i = ch // S; o = (ch % S) * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        tmp = np.zeros(Qn)
        ll = 0.0
        for t in range(nst):
            Ph = phi[i, sbin[o + t]] * expo[o + t]
            mx = -1e300
            for q in range(Qn):
                v = logem[i, o + t, q] - Lq[q] * Ph
                em[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                em[t, q] = np.exp(em[t, q] - mx)
            ll += mx
        tot = 0.0
        for q in range(Qn):
            al[0, q] = pri[q] * em[0, q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        ll += np.log(tot)
        for t in range(1, nst):
            tot = 0.0
            for q2 in range(Qn):
                v = 0.0
                for q in range(Qn):
                    v += al[t - 1, q] * Tm[q, q2]
                al[t, q2] = v * em[t, q2]; tot += al[t, q2]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        for t in range(nst - 2, -1, -1):
            for q2 in range(Qn):
                tmp[q2] = em[t + 1, q2] * be[t + 1, q2]
            tot = 0.0; z = 0.0
            for q in range(Qn):
                v = 0.0
                for q2 in range(Qn):
                    v += Tm[q, q2] * tmp[q2]
                be[t, q] = v; tot += v; z += al[t, q] * v
            for q in range(Qn):
                aq = al[t, q] / z
                for q2 in range(Qn):
                    XI[ch, q, q2] += aq * Tm[q, q2] * tmp[q2]
            for q in range(Qn):
                be[t, q] /= tot
        for t in range(nst):
            tot = 0.0
            for q in range(Qn):
                post[i, o + t, q] = al[t, q] * be[t, q]; tot += post[i, o + t, q]
            v = 0.0
            for q in range(Qn):
                post[i, o + t, q] /= tot
                v += post[i, o + t, q] * Lq[q]
            EL[i, o + t] = v
        for q in range(Qn):
            INI[ch, q] = post[i, o, q]
        ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        i = c[n]; ph = phi[i, binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[i, s, q] / den; eta += post[i, s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    return r, zeta, EL, XI.sum(axis=0), INI.sum(axis=0), ch_ll.sum()


def ar1_mats(logL, a, sig):
    mu = -0.5 * sig * sig
    pri = np.exp(-0.5 * ((logL - mu) / sig) ** 2); pri /= pri.sum()
    sd = sig * np.sqrt(max(1.0 - a * a, 1e-8))
    Tm = np.exp(-0.5 * ((logL[None, :] - mu - a * (logL[:, None] - mu)) / sd) ** 2)
    Tm /= Tm.sum(axis=1, keepdims=True)
    return Tm, pri


def ar1_mstep(logL, XI, INI, a, sig):
    def nq(x):
        aa = 1 / (1 + np.exp(-x[0])); ss = np.exp(x[1])
        Tm, pri = ar1_mats(logL, aa, ss)
        return -(np.sum(XI * np.log(np.maximum(Tm, 1e-300))) + np.sum(INI * np.log(np.maximum(pri, 1e-300))))
    a = min(max(a, 1e-4), 1 - 1e-6)
    res = minimize(nq, np.array([np.log(a / (1 - a)), np.log(sig)]), method="Nelder-Mead",
                   options={"maxiter": 80, "xatol": 1e-4, "fatol": 1e-3})
    return 1 / (1 + np.exp(-res.x[0])), float(np.exp(res.x[1]))


def prod_mstep(F, wl, al_, phi_prod, n_newton=8):
    """Maximise sum_l w_l log e_l - a_l e_l with log e_l = F_l . phi (concave)."""
    x = phi_prod.copy()
    for _ in range(n_newton):
        le = np.clip(F @ x, -30, 5); e = np.exp(le)
        g = F.T @ (wl - al_ * e)
        H = (F * (al_ * e)[:, None]).T @ F + 1e-6 * np.eye(len(x))
        x = np.clip(x + np.linalg.solve(H, g), -10, 2)
    return x


def fit(P, use_eff=True'''
s = s.replace('''def fit(P, use_eff=True''', LEVEL_CODE, 1)

s = s.replace('''    eff = np.ones((D, NCLS)); tmU''', '''    phi_prod = np.zeros((D, NPB + 1)); Fm = P["F"]; ar_a = np.exp(-DT / dwell0)
    eff = np.ones((D, NCLS)); tmU''', 1)
s = s.replace('''        if not (use_eff and MODE == "tm"):
            effl = eff[c, cls]''', '''        if use_eff and MODE == "product":
            effl = np.exp(np.clip(np.einsum("nb,nb->n", Fm, phi_prod[c]), -30, 5))
        elif not (use_eff and MODE == "tm"):
            effl = eff[c, cls]''', 1)
s = s.replace('''        r, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p)''',
'''        if LEVELMODE == "ar1":
            Tm, pri = ar1_mats(logL, ar_a, sigma)
            r, zeta, EL, XI, INI, ll = level_posterior_mat(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, Tm, pri)
        else:
            r, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p)''', 1)
s = s.replace('''        sigma = float(np.sqrt(ss2 / ndraw))
        p = min(max(jumps / ntrans, 1e-5), 0.5)''', '''        if LEVELMODE == "ar1":
            ar_a, sigma = ar1_mstep(logL, XI, INI, ar_a, sigma)
            p = 1.0 - ar_a
        else:
            sigma = float(np.sqrt(ss2 / ndraw))
            p = min(max(jumps / ntrans, 1e-5), 0.5)''', 1)
s = s.replace('''        for _ in range(0 if (use_eff and MODE == "tm") else 20):''', '''        if use_eff and MODE == "product":
            wl = parent_w(c, kptr, pl, lag, A, cpar, gpar, zeta, effl)
            for _ in range(4):
                colA = A.sum(axis=0)
                for j in range(D):
                    sel = c == j
                    phi_prod[j] = prod_mstep(Fm[sel], wl[sel], colA[j] * ml[sel], phi_prod[j])
                effl = np.exp(np.clip(np.einsum("nb,nb->n", Fm, phi_prod[c]), -30, 5))
                Mj = np.bincount(c, weights=effl * ml, minlength=D)
                A = T / np.maximum(Mj[None, :], 1e-12)
        for _ in range(0 if (use_eff and MODE in ("tm", "product")) else 20):''', 1)
s = s.replace('''tmU=tmU.tolist(), tmT=tmT.tolist())''', '''tmU=tmU.tolist(), tmT=tmT.tolist(), phi_prod=phi_prod.round(3).tolist())''', 1)
assert s.count("LEVELMODE") >= 3 and "prod_mstep(Fm" in s and "level_posterior_mat(c, binidx" in s
open("est.py", "w", encoding="utf-8", newline="\n").write(s)
print("patched")
