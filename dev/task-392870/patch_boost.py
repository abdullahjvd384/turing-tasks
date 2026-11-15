"""One-off: add news-boosted reactivity (kappa) to solution/estimate.py."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-392870" / "solution" / "estimate.py"
s = p.read_text(encoding="utf-8")


def rep(a, b, cnt=1):
    global s
    assert s.count(a) == cnt, (a[:80], s.count(a))
    s = s.replace(a, b)


# docstring
rep("""  2  evoked primary trade, parent an earlier trade within 600 s: B[i][j] g_j(lag), g_j the stated truncated power
     law;""", """  2  evoked primary trade, parent an earlier trade within 600 s: (1 + kappa b_l) B[i][j] g_j(lag), g_j the stated
     truncated power law and b_l = 1 if the parent lies within 600 s after a news event (the stated after-news
     window), else 0;""")
rep("""Fit: stochastic EM. M-step per sweep: factor paths by FFBS from the base exogenous primaries, daily profile,
(c_j, gamma_j) with B profiled out, B, burst law, news rate nu, loadings a, size shape alpha, profile psi.""",
    """The window flags b_l follow the current event times; an event-time update carries the change of the evocation
likelihood of every trade whose flag it flips (births and deaths inside the role sweep use the flags of the start
of the sweep, an approximation measured in the README).
Fit: stochastic EM. M-step per sweep: factor paths by FFBS from the base exogenous primaries, daily profile,
(c_j, gamma_j) with B profiled out, B and kappa (closed-form alternation), burst law, news rate nu, loadings a,
size shape alpha, profile psi.""")
rep("""  branching_matrix[i][j] = endogenous instrument-i trades (evoked primaries and their legs) whose parent is of
                           instrument j, divided by the kernel mass of the instrument-j trades;""",
    """  branching_matrix[i][j] = endogenous instrument-i trades (evoked primaries and their legs) whose parent is of
                           instrument j, divided by the kernel mass of the instrument-j trades outside the
                           after-news windows plus (1 + kappa) times that of the ones inside (the calm-market A);""")
rep("PSI_MAX = 1.0 / 30.0\n", "PSI_MAX = 1.0 / 30.0\nNEWS_WINDOW = 600.0\nK_HI = 1.0\n")

# sweep: boosted evocation weight
rep("""          st, sid, nal, u, u2, u3, pendE, pendN, frozen):""",
    """          st, sid, nal, u, u2, u3, pendE, pendN, frozen, bst, kap):""")
rep("""            b = B[i, j]
            if b > 0.0:""", """            b = B[i, j] * (1.0 + kap * bst[l])
            if b > 0.0:""")


# coverage helpers + tau update with the fertility term
rep('''@njit(cache=False)
def tau_update(t, order, start, cnt_e, ids, ev_t, T, alpha, a, edges, dens, st, sid, nal, ur, uj):
    """Re-sample every event time on a grid given its members (members of event ids[g] are
    order[start[g]:start[g] + cnt_e[g]])."""
    for g in range(ids.shape[0]):
        e = ids[g]''', '''@njit(cache=False)
def coverage(t, st, nal, cov):
    """cov[l] = number of current events whose after-news window (tau, tau + NEWS_WINDOW] holds trade l."""
    cov[:] = 0
    N = t.shape[0]
    for x in range(nal):
        tau = st[x]
        lo = np.searchsorted(t, tau, side="right")
        hi = np.searchsorted(t, tau + NEWS_WINDOW, side="right")
        for l in range(lo, min(hi, N)):
            cov[l] += 1


@njit(cache=False)
def tau_update(t, order, start, cnt_e, ids, ev_t, T, alpha, a, edges, dens, st, sid, nal, ur, uj,
               cov, nkid, fmass, kap):
    """Re-sample every event time on a grid given its members (members of event ids[g] are
    order[start[g]:start[g] + cnt_e[g]]). The weight of a time also carries, for every trade l whose after-news flag
    it changes, nkid[l] log(1 + kappa) - kappa fmass[l] (nkid: decisions evoked by l, fmass: its expected number
    without boost); cov is kept current."""
    N = t.shape[0]
    lk = math.log(1.0 + kap)
    for g in range(ids.shape[0]):
        e = ids[g]
        # remove this event's coverage
        lo0 = np.searchsorted(t, ev_t[e], side="right")
        hi0 = min(np.searchsorted(t, ev_t[e] + NEWS_WINDOW, side="right"), N)
        for l in range(lo0, hi0):
            cov[l] -= 1''')
rep('''        if hi_t <= lo_t:
            continue
        ng = 120''', '''        if hi_t <= lo_t:
            for l in range(lo0, hi0):
                cov[l] += 1
            continue
        ng = 120''')
rep('''            v -= (alpha + n) * math.log(alpha + lam_of(tau, T, a, edges, dens))
            w[r] = v''', '''            v -= (alpha + n) * math.log(alpha + lam_of(tau, T, a, edges, dens))
            if kap > 0.0:
                lo1 = np.searchsorted(t, tau, side="right")
                hi1 = min(np.searchsorted(t, tau + NEWS_WINDOW, side="right"), N)
                for l in range(lo1, hi1):
                    if cov[l] == 0:
                        v += nkid[l] * lk - kap * fmass[l]
            w[r] = v''')
rep('''        tau = lo_t + (pick + uj[g]) * width
        nal = ev_remove(st, sid, nal, e)
        ev_t[e] = tau
        nal = ev_insert(st, sid, nal, tau, e)
    return nal''', '''        tau = lo_t + (pick + uj[g]) * width
        nal = ev_remove(st, sid, nal, e)
        ev_t[e] = tau
        nal = ev_insert(st, sid, nal, tau, e)
        lo1 = np.searchsorted(t, tau, side="right")
        hi1 = min(np.searchsorted(t, tau + NEWS_WINDOW, side="right"), N)
        for l in range(lo1, hi1):
            cov[l] += 1
    return nal''')

# kernel likelihood with weighted exposures
rep('''@njit(cache=False)
def kernel_negll(x, lags, expo):
    c = np.exp(x[0]); g = x[1]
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    v = 0.0
    for s in lags:
        v += np.log(g / (c * z)) - (1.0 + g) * np.log(1.0 + s / c)
    ex = 0.0
    for e in expo:
        ex += lomax_mass(e, c, g)''', '''@njit(cache=False)
def kernel_negll(x, lags, expo, wexp):
    """Minus the log-likelihood of (log c, gamma) of one parent instrument with B profiled out:
    sum log g(lags) - n log(sum_l w_l G_l), w_l = 1 + kappa b_l."""
    c = np.exp(x[0]); g = x[1]
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    v = 0.0
    for s in lags:
        v += np.log(g / (c * z)) - (1.0 + g) * np.log(1.0 + s / c)
    ex = 0.0
    for k in range(expo.shape[0]):
        ex += wexp[k] * lomax_mass(expo[k], c, g)''')

# fit: boost switch, state, sweep call, tau update call, M-steps, accumulation
rep("""        level_model=FactorLevel, level=True, draw=False, count_fractions=False, psi_monotone=True, detect=False):""",
    """        level_model=FactorLevel, level=True, draw=False, count_fractions=False, psi_monotone=True, detect=False,
        boost=True):""")
rep("""    probabilities), psi_monotone=False (free histogram profile), detect=True (the spike detector's trades are
    news, frozen; no news sampler).\"\"\"""", """    probabilities), psi_monotone=False (free histogram profile), detect=True (the spike detector's trades are
    news, frozen; no news sampler), boost=False (no after-news reactivity: kappa fixed at 0).\"\"\"""")
rep("""    pendE = np.zeros(N); pendN = np.zeros(N)
    gm = masses(expo, c, kc, kg)""", """    pendE = np.zeros(N); pendN = np.zeros(N)
    cov = np.zeros(N, np.int64); kap = 0.3 if boost else 0.0
    gm = masses(expo, c, kc, kg)""")
rep("""    for sw in range(sweeps):
        nfree, nal = sweep(""", """    for sw in range(sweeps):
        coverage(t, st, nal, cov)
        bst = (cov > 0).astype(np.int64)
        nfree, nal = sweep(""")
rep("""                           pendE, pendN, frozen)""", """                           pendE, pendN, frozen, bst, kap)""")
rep("""            ids, start, cnt_e = np.unique(evid[order], return_index=True, return_counts=True)
            nal = tau_update(t, order, start.astype(np.int64), cnt_e.astype(np.int64), ids.astype(np.int64), ev_t,
                             T, alpha, a, PSI_EDGES, dens, st, sid, nal, rng.uniform(size=len(ids)),
                             rng.uniform(size=len(ids)))""", """            ids, start, cnt_e = np.unique(evid[order], return_index=True, return_counts=True)
            coverage(t, st, nal, cov)
            nkid = nch.sum(1).astype(np.float64)
            fmass = B.sum(0)[c] * gm
            nal = tau_update(t, order, start.astype(np.int64), cnt_e.astype(np.int64), ids.astype(np.int64), ev_t,
                             T, alpha, a, PSI_EDGES, dens, st, sid, nal, rng.uniform(size=len(ids)),
                             rng.uniform(size=len(ids)), cov, nkid, fmass, kap)""")
rep("""        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        for j in range(D):""", """        coverage(t, st, nal, cov)
        bst = (cov > 0).astype(np.int64)
        wexp = 1.0 + kap * bst
        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        for j in range(D):""")
rep("""args=(lg[sel], expo[c == j]),""", """args=(lg[sel], expo[c == j], wexp[c == j]),""")
rep("""        em = np.bincount(c, weights=gm, minlength=D)
        nz = np.zeros((D, D)); np.add.at(nz, (c[ev], c[pa]), 1.0)
        if draw:
            B = rng.gamma(nz + 0.5 / D) / np.maximum(em, 1e-9)[None, :]
        else:
            B = (nz + 0.5 / D) / np.maximum(em, 1e-9)[None, :]""", """        e_c = np.bincount(c, weights=gm * (1 - bst), minlength=D)
        e_b = np.bincount(c, weights=gm * bst, minlength=D)
        nz = np.zeros((D, D)); np.add.at(nz, (c[ev], c[pa]), 1.0)
        n_b = np.zeros((D, D)); np.add.at(n_b, (c[ev], c[pa]), bst[pa].astype(float))
        for _ in range(20 if boost else 1):
            em = e_c + (1.0 + kap) * e_b
            if draw:
                B = rng.gamma(nz + 0.5 / D) / np.maximum(em, 1e-9)[None, :]
            else:
                B = (nz + 0.5 / D) / np.maximum(em, 1e-9)[None, :]
            if boost:
                kap = float(np.clip(n_b.sum() / max((B * e_b[None, :]).sum(), 1e-12) - 1.0, 0.0, K_HI))
        em = e_c + (1.0 + kap) * e_b""")
rep("""    diag = dict(B=B.round(4).tolist(), c=kc.round(3).tolist(), gamma=kg.round(4).tolist(),""",
    """    diag = dict(B=B.round(4).tolist(), kappa=round(kap, 4), c=kc.round(3).tolist(), gamma=kg.round(4).tolist(),""")
p.write_text(s, encoding="utf-8", newline="\n")
print("patched", p)
