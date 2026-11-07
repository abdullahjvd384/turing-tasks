"""Reference estimator (v1): multivariate Hawkes EM with
  * the stated kernel family: A[i, j] * g_j(s), g_j a truncated Lomax (power law) on [0, 600] s
    with unknown (c_j, gamma_j), fitted exactly;
  * a doubly stochastic background  mu_i(t) = L(t) * profile_i(time in the shift): a per-station
    shift profile shared by all shifts (piecewise constant, 15-min bins) times ONE line-condition
    LEVEL L(t), shared by the three stations, modelled as a hidden Markov jump process: it is
    redrawn at every shift start and at the times of a Poisson process (unknown rate), each time
    independently from one lognormal distribution (unknown log-sd). The level path of every shift
    is integrated out of the likelihood by a forward-backward recursion on a 30-s time grid and a
    61-point log grid of levels, with the stops of all three stations in the emission of the one
    chain (in the code below, instrument means station and session means shift). Treating the levels as
    independent per station reads the common swings as cross-excitation; treating them as
    independent per fixed block (random or fixed effects on 15- or 5-minute blocks) ignores
    that a regime persists across block boundaries, so the persistence is read as
    self-excitation, while free levels absorb part of the excitation (Neyman-Scott);
  * the likelihood restricted to recorded time (shifts minus outages), excitation reset at
    every shift end.

EM: E-step = posterior over each shift's level path (forward-backward) and over each event's
parent (stochastic declustering); M-step = closed form for the profiles, the switching
probability, the level log-sd and the branching matrix, and a 2-parameter numerical
maximisation per triggering instrument for (c_j, gamma_j) using a weighted lag histogram as the
sufficient statistic.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import argparse
import json

import numba
import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.optimize import minimize

numba.set_num_threads(min(2, numba.config.NUMBA_NUM_THREADS))   # grading: 2 CPUs

D = 3
L_CUT = 600.0                                    # kernel support (s)
DT = 30.0                                        # time step of the level recursion (s)
K = 26                                           # time-of-day profile bins (15 min)
Q = 61                                           # grid points for the level posterior
LOG_RANGE = 3.0                                  # level grid: log L in [-3, 3]
LAG_EDGES = np.concatenate([[0.0], np.logspace(np.log10(0.005), np.log10(L_CUT), 300)])
NB = len(LAG_EDGES) - 1
NCHUNK = 64                                      # work chunks for the parallel pair loops


# ----------------------------------------------------------------------------- data
def load(data_dir):
    ev = pd.read_csv(f"{data_dir}/stops.csv")
    ses = pd.read_csv(f"{data_dir}/shifts.csv")
    out = pd.read_csv(f"{data_dir}/outages.csv")
    t = ev["time"].to_numpy(float)
    c = ev["station"].to_numpy(np.int64)
    order = np.argsort(t, kind="stable")
    t, c = t[order], c[order]
    opens = ses["start"].to_numpy(float); closes = ses["end"].to_numpy(float)
    outs = [tuple(o) for o in out[["start", "end"]].to_numpy(float)]
    # recorded windows: each session minus the outages inside it
    win, win_sess = [], []
    for s, (a, b) in enumerate(zip(opens, closes)):
        cur = a
        for oa, ob in sorted(o for o in outs if o[1] > a and o[0] < b):
            if oa > cur:
                win.append((cur, oa)); win_sess.append(s)
            cur = max(cur, ob)
        if cur < b:
            win.append((cur, b)); win_sess.append(s)
    return t, c, opens, closes, np.asarray(win), np.asarray(win_sess)


def comp_offsets(t, opens, closes, win, win_sess):
    """For each event: offsets [a, b) of the recorded windows after it, up to its session close."""
    N = len(t)
    sess = np.searchsorted(opens, t, side="right") - 1
    maxw = max(1, np.bincount(win_sess).max())
    ca = np.zeros((N, maxw)); cb = np.zeros((N, maxw)); cn = np.zeros(N, np.int64)
    by_sess = [np.where(win_sess == s)[0] for s in range(len(opens))]
    for k in range(N):
        w = 0
        for idx in by_sess[sess[k]]:
            a, b = win[idx]
            if b <= t[k]:
                continue
            ca[k, w] = max(a, t[k]) - t[k]; cb[k, w] = b - t[k]; w += 1
        cn[k] = w
    return sess, ca, cb, cn


def prep(data_dir, dt=DT):
    t, c, op, cl, win, ws = load(data_dir)
    sess, ca, cb, cn = comp_offsets(t, op, cl, win, ws)
    S = len(op); L = cl[0] - op[0]
    tau = t - op[sess]
    binidx = np.minimum((tau / L * K).astype(np.int64), K - 1)
    nst = int(round(L / dt))                     # level steps per session
    step = sess * nst + np.minimum((tau / dt).astype(np.int64), nst - 1)
    expo = np.zeros(S * nst)                     # recorded exposure of every step
    edges = np.arange(nst + 1) * dt
    for (a, b), s in zip(win, ws):
        lo, hi = a - op[s], b - op[s]
        expo[s * nst:(s + 1) * nst] += np.clip(np.minimum(hi, edges[1:]) - np.maximum(lo, edges[:-1]), 0, None)
    mids = (edges[:-1] + edges[1:]) / 2
    sbin = np.tile(np.minimum((mids / L * K).astype(np.int64), K - 1), S)
    kptr, pl, lag = make_pairs(t, sess)
    pk = np.repeat(np.arange(len(t)), np.diff(kptr))
    lagbin = np.minimum(np.searchsorted(LAG_EDGES, lag, side="right") - 1, NB - 1)
    return dict(t=t, c=c, binidx=binidx, step=step, expo=expo, sbin=sbin, nst=nst, nsteps=S * nst,
                ca=ca, cb=cb, cn=cn, kptr=kptr, pk=pk, pl=pl, lag=lag, lagbin=lagbin)


@njit(cache=False)
def make_pairs(t, sess):
    """All (child k, parent l) pairs with 0 <= t_k - t_l <= L_CUT inside the same session,
    grouped by child: the parents of k are pl[kptr[k]:kptr[k + 1]]."""
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        n = 0
        for l in range(ptr, k):
            if sess[l] == sess[k]:
                n += 1
        kptr[k + 1] = kptr[k] + n
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            if sess[l] == sess[k]:
                pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


# ----------------------------------------------------------------------------- kernel family
@njit(cache=False)
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s >= L_CUT:
        return 1.0
    if s <= 0.0:
        return 0.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def masses(c, ca, cb, cn, cpar, gpar):
    """M[j] = total recorded kernel mass (until the close) summed over type-j events."""
    N = c.shape[0]; M = np.zeros(D)
    for l in range(N):
        j = c[l]; v = 0.0
        for w in range(cn[l]):
            v += gcdf(cb[l, w], cpar[j], gpar[j]) - gcdf(ca[l, w], cpar[j], gpar[j])
        M[j] += v
    return M


@njit(cache=False, parallel=True)
def excite(c, kptr, pl, lag, A, cpar, gpar):
    """e[k] = excitation intensity at event k from recorded earlier events."""
    N = c.shape[0]; e = np.zeros(N)
    for k in prange(N):
        v = 0.0
        for p in range(kptr[k], kptr[k + 1]):
            j = c[pl[p]]
            v += A[c[k], j] * gdens(lag[p], cpar[j], gpar[j])
        e[k] = v
    return e


@njit(cache=False, parallel=True)
def pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta):
    """Expected numbers of children by (child type, parent type) and the weighted lag histogram."""
    N = c.shape[0]
    Tc = np.zeros((NCHUNK, D, D)); Hc = np.zeros((NCHUNK, D, NB)); Sc = np.zeros((NCHUNK, D, NB))
    size = (N + NCHUNK - 1) // NCHUNK
    for ch in prange(NCHUNK):
        for k in range(ch * size, min(N, (ch + 1) * size)):
            i = c[k]
            for p in range(kptr[k], kptr[k + 1]):
                j = c[pl[p]]
                rho = A[i, j] * gdens(lag[p], cpar[j], gpar[j]) * zeta[k]
                Tc[ch, i, j] += rho; Hc[ch, j, lagbin[p]] += rho; Sc[ch, j, lagbin[p]] += rho * lag[p]
    return Tc.sum(axis=0), Hc.sum(axis=0), Sc.sum(axis=0)


@njit(cache=False)
def kernel_obj(x, hist, lagmean, Tj, j_sel, c, ca, cb, cn):
    """Negative profile objective for triggering type j (A[:, j] profiled out):
       sum_b hist_b log g(lagmean_b; c, gamma) - T_j log M_j(c, gamma)."""
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for b in range(hist.shape[0]):
        if hist[b] > 0:
            v += hist[b] * np.log(max(gdens(lagmean[b], cc, gg), 1e-300))
    M = 0.0
    N = c.shape[0]
    for l in range(N):
        if c[l] == j_sel:
            for w in range(cn[l]):
                M += gcdf(cb[l, w], cc, gg) - gcdf(ca[l, w], cc, gg)
    return -(v - Tj * np.log(M))


# ----------------------------------------------------------------------------- E-step: levels
@njit(cache=False, parallel=True)
def level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p):
    """Forward-backward over the market-wide level path of every session (one chain per session,
    shared by all instruments). Transition per step: keep the level with prob 1 - p, otherwise
    draw afresh from the prior weights exp(lw); a fresh draw also starts every session. The
    emission of a step multiplies the contributions of the events of all instruments in it.
    Returns per event
      r[k]    = posterior probability that event k is a background event
      zeta[k] = E_post[ 1 / (L phi_k + e_k) ]  (parent responsibilities are A g(lag) zeta)
    and EL (posterior mean level per step), the expected number of switches, the expected sum
    of (log L)^2 over all fresh draws and their expected number, and the log-likelihood of the
    events given the excitation (compensator of the excitation excluded)."""
    N = c.shape[0]; Qn = Lq.shape[0]; S = nsteps // nst
    pri = np.exp(lw); logL = np.log(Lq)
    logem = np.zeros((nsteps, Qn))
    for n in range(N):
        ph = phi[c[n], binidx[n]]
        for q in range(Qn):
            logem[step[n], q] += np.log(Lq[q] * ph + e[n])
    phis = np.zeros(phi.shape[1])                # summed profile of all instruments per bin
    for i in range(phi.shape[0]):
        phis += phi[i]
    post = np.zeros((nsteps, Qn)); EL = np.zeros(nsteps)
    ch_jump = np.zeros(S); ch_ss2 = np.zeros(S); ch_ll = np.zeros(S)
    for ch in prange(S):
        o = ch * nst
        em = np.zeros((nst, Qn)); al = np.zeros((nst, Qn)); be = np.zeros((nst, Qn))
        ll = 0.0; jumps = 0.0; ss2 = 0.0
        for t in range(nst):
            Ph = phis[sbin[o + t]] * expo[o + t]
            mx = -1e300
            for q in range(Qn):
                v = logem[o + t, q] - Lq[q] * Ph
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
            for q in range(Qn):
                al[t, q] = ((1.0 - p) * al[t - 1, q] + p * pri[q]) * em[t, q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
            ll += np.log(tot)
        for q in range(Qn):
            be[nst - 1, q] = 1.0
        for t in range(nst - 2, -1, -1):
            W = 0.0; stay = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                W += pri[q] * w; stay += al[t, q] * w
            jmp = p * W; stay *= (1.0 - p)
            pj = jmp / (jmp + stay)
            jumps += pj
            tot = 0.0
            for q in range(Qn):
                w = em[t + 1, q] * be[t + 1, q]
                ss2 += pj * pri[q] * w / W * logL[q] ** 2
                be[t, q] = (1.0 - p) * w + p * W; tot += be[t, q]
            for q in range(Qn):
                be[t, q] /= tot
        for t in range(nst):
            tot = 0.0
            for q in range(Qn):
                post[o + t, q] = al[t, q] * be[t, q]; tot += post[o + t, q]
            v = 0.0
            for q in range(Qn):
                post[o + t, q] /= tot
                v += post[o + t, q] * Lq[q]
            EL[o + t] = v
        for q in range(Qn):
            ss2 += post[o, q] * logL[q] ** 2
        ch_jump[ch] = jumps; ch_ss2[ch] = ss2; ch_ll[ch] = ll
    zeta = np.zeros(N); r = np.zeros(N)
    for n in prange(N):
        ph = phi[c[n], binidx[n]]; s = step[n]
        z = 0.0; eta = 0.0
        for q in range(Qn):
            den = Lq[q] * ph + e[n]
            z += post[s, q] / den; eta += post[s, q] * Lq[q] / den
        zeta[n] = z; r[n] = eta * ph
    jumps = ch_jump.sum()
    return r, zeta, EL, jumps, ch_ss2.sum(), jumps + S, ch_ll.sum()


# ----------------------------------------------------------------------------- EM
def fit(P, iters=300, tol=0.05, sigma0=0.4, dwell0=600.0):
    t, c, binidx, step, expo, sbin, nst, nsteps = (P[k] for k in ("t", "c", "binidx", "step", "expo", "sbin", "nst", "nsteps"))
    ca, cb, cn, kptr, pl, lag, lagbin = (P[k] for k in ("ca", "cb", "cn", "kptr", "pl", "lag", "lagbin"))
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 3.0); gpar = np.full(D, 0.6)
    phi = np.repeat((0.5 * n / expo.sum())[:, None], K, 1)
    sigma = sigma0; p = 1.0 - np.exp(-DT / dwell0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    ntrans = (nst - 1) * (nsteps // nst)
    ll_prev = -np.inf
    for it in range(iters):
        e = excite(c, kptr, pl, lag, A, cpar, gpar)
        lw = -0.5 * (logL / sigma) ** 2; lw -= np.log(np.sum(np.exp(lw)))
        r, zeta, EL, jumps, ss2, ndraw, ll = level_posterior(c, binidx, step, e, phi, expo, sbin, nst, nsteps, Lq, lw, p)
        Mj = masses(c, ca, cb, cn, cpar, gpar)
        ll -= (A * Mj[None, :]).sum()
        T, hist, lagsum = pair_stats(c, kptr, pl, lag, lagbin, A, cpar, gpar, zeta)
        # M-step: level log-sd, switching probability per step, profile
        sigma = float(np.sqrt(ss2 / ndraw))
        p = min(max(jumps / ntrans, 1e-5), 0.5)
        num = np.zeros((D, K)); np.add.at(num, (c, binidx), r)
        den = np.zeros(K)
        np.add.at(den, sbin, EL * expo)          # exposure of the shared level, the same for every instrument
        phi = np.maximum(num / np.maximum(den[None, :], 1e-12), 1e-12)
        # M-step: kernel parameters per triggering type, then the branching matrix
        for j in range(D):
            Tj = T[:, j].sum()
            if Tj <= 1e-9:
                continue
            lagmean = np.where(hist[j] > 0, lagsum[j] / np.maximum(hist[j], 1e-300), 0.5 * (LAG_EDGES[:-1] + LAG_EDGES[1:]))
            res = minimize(kernel_obj, np.array([np.log(cpar[j]), np.log(gpar[j])]),
                           args=(hist[j], lagmean, Tj, j, c, ca, cb, cn), method="L-BFGS-B",
                           bounds=[(np.log(0.05), np.log(300.0)), (np.log(0.05), np.log(5.0))], options={"maxiter": 50})
            cpar[j], gpar[j] = np.exp(res.x)
        Mj = masses(c, ca, cb, cn, cpar, gpar)
        A = T / np.maximum(Mj[None, :], 1e-12)
        if it > 20 and abs(ll - ll_prev) < tol:
            break
        ll_prev = ll
    f = 1.0 - np.bincount(c, weights=r, minlength=D) / np.maximum(n, 1.0)
    return A, np.clip(f, 0.0, 1.0), dict(ll=ll, sigma=sigma, dwell=DT / p, c=cpar, gamma=gpar, iters=it + 1)


def empirical_rates(data_dir):
    """Recorded stops per second of recorded shift time (shifts minus logger outages), per station."""
    ev = pd.read_csv(f"{data_dir}/stops.csv")
    ses = pd.read_csv(f"{data_dir}/shifts.csv")
    out = pd.read_csv(f"{data_dir}/outages.csv")
    recorded = float((ses["end"] - ses["start"]).sum() - (out["end"] - out["start"]).sum())
    counts = np.bincount(ev["station"].to_numpy(np.int64), minlength=D).astype(float)
    return counts / recorded


def derived(A, lam):
    """The scored quantities from a branching matrix A and the mean stop rates lam (fresh plus
    caused): m = (I - A) lam are the mean fresh-stop rates;
      cascade_size[j]   = sum_i [(I - A)^-1]_ij - 1  (stops caused, all generations, by one fresh stop on j)
      load_reduction[j] = 1 - 1^T (I - A_(j))^-1 m / 1^T (I - A)^-1 m, A_(j) = A with column j set to 0
    (the fraction by which the total stop rate falls if stops on station j caused no stops)."""
    A = np.asarray(A, float)
    I = np.eye(D)
    M = np.linalg.inv(I - A)
    m = np.maximum((I - A) @ np.asarray(lam, float), 0.0)
    total = float(np.sum(M @ m))
    kappa = M.sum(axis=0) - 1.0
    red = np.zeros(D)
    for j in range(D):
        Aj = A.copy()
        Aj[:, j] = 0.0
        red[j] = 1.0 - float(np.sum(np.linalg.solve(I - Aj, m))) / total
    return kappa, red


def estimate_A(data_dir):
    """The fitted branching matrix and endogenous fractions (used by estimate())."""
    P = prep(data_dir)
    A, f, _ = fit(P)
    return np.where(A < 1e-4, 0.0, A), f


def estimate(data_dir):
    A, _ = estimate_A(data_dir)
    kappa, red = derived(A, empirical_rates(data_dir))
    return {"cascade_size": kappa.round(6).tolist(),
            "load_reduction": red.round(6).tolist()}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with open(args.output, "w") as fh:
        json.dump(estimate(args.data_dir), fh, indent=1)
