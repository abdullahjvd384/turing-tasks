"""Structurally independent comparator for the tolerance rationale (graded by the real verifier as the
control `independent`; see the README's Verification section).

Two parts differ from the reference (../estimate.py):
  * Activity level: a FINITE-STATE Markov-modulated Poisson process per species (12 free level values and a
    free 12 x 12 transition matrix per 60-s step, Baum-Welch with a weak Dirichlet prior on every row, the
    stated persistence bound imposed: probability of leaving a state within one step at most 60 / 1200); one
    level path drawn from its posterior in every sweep (from #393534's comparator).
  * Call salience: EXPLICIT data augmentation instead of the reference's collapsed sweep. Every call carries a
    sampled salience nu_l on an 81-point grid on [0, 12]; the label sweep uses A[i, j] nu_l g_j(lag) for a
    response of call l; after the sweep every nu_l is redrawn from its posterior given its number of
    responses; the salience law is the smoothed histogram of the drawn saliences (stochastic EM).
The label sweep (exogenous / co-evoked / response) and the kernel, response-matrix and cluster M-steps follow
the reference. It runs 600 sweeps (as the reference) and starts from a wide salience law on the stated support [0, 8].

usage: python mmpp_comparator.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as R              # noqa: E402  the reference: pairs, kernel density

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step (R.DT) of the stated correlation bound
GRID = np.linspace(0.0, 12.0, 81)
R_W, R_HB, R_NMAX, R_gdens = R.W, R.HB, R.NMAX, R.gdens


@njit(cache=False)
def baum_welch(cnt, expo, Lk, P, pi0, u):
    """One Baum-Welch pass for one species: counts cnt[t] ~ Poisson(L_state * expo[t]).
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


@njit(cache=False)
def gibbs_explicit(c, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
                   nch, u, pchild, nu):
    """One label sweep given explicit saliences nu (0 exogenous leader, 1 co-evoked follower, 2 response)."""
    N = c.shape[0]; hw = R_W / R_HB
    Rr = np.zeros(R_NMAX + 1)
    for n in range(R_NMAX):
        Rr[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[par[k]] -= 1
        elif lab[k] == 2:
            nch[par[k]] -= 1
        i = c[k]
        wbuf[0] = Lflat[Lidx[i, step[k]]] * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4094:
                break
            l = pl[pp]; j = c[l]
            v = A[i, j] * nu[l] * R_gdens(lag[pp], cpar[j], gpar[j])
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if lag[pp] <= R_W and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < R_NMAX:
                b = min(int(lag[pp] / hw), R_HB - 1)
                v = Rr[nfol[l]] * q[j, i] * h[b] / hw
                wbuf[m] = v; kind[m] = 1; who[m] = l; tot += v; m += 1
        pchild[k] = tch / tot
        x = u[k] * tot; acc = 0.0; s = m - 1
        for r in range(m):
            acc += wbuf[r]
            if x <= acc:
                s = r; break
        lab[k] = kind[s]; par[k] = who[s]
        if kind[s] == 1:
            nfol[who[s]] += 1
        elif kind[s] == 2:
            nch[who[s]] += 1


def draw_nu(rng, logpi, n, m):
    """One salience per call from its grid posterior (n responses, response mass m)."""
    lg = np.log(np.where(GRID > 0, GRID, 1.0))
    lw = logpi[None, :] + n[:, None] * lg[None, :] - GRID[None, :] * m[:, None]
    lw[:, 0] = np.where(n == 0, logpi[0], -np.inf)
    lw -= lw.max(1, keepdims=True)
    cw = np.cumsum(np.exp(lw), 1)
    u = rng.uniform(size=len(n)) * cw[:, -1]
    return GRID[np.minimum((cw < u[:, None]).sum(1), len(GRID) - 1)]


def fit(data_dir, sweeps=600, seed=1):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    D, DT, K, W, HB, NMAX = R.D, R.DT, R.K, R.W, R.HB, R.NMAX
    N = len(t); T = t1 - t0
    nsteps = int(T / DT)
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % R.DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    cidx = np.nonzero(cb < R.L_CUT)[0]
    kptr, pl, lag = R.make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 1.0)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n / T)[:, None], K, 1)
    Lk = [np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)]
    Pm = [np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)]
    pi0 = [np.full(KS, 1.0 / KS) for _ in range(D)]
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    nch = np.zeros(N, np.int64)
    pi = np.where(GRID <= 8.0, 1.0, 0.0); pi[0] = pi.sum(); pi /= pi.sum()
    nu = draw_nu(rng, np.log(np.maximum(pi, 1e-300)), np.zeros(N), np.zeros(N))
    Lflat = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)
    pchild = np.zeros(N)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accV = 0.0; nacc = 0
    hw = W / HB
    for sw in range(sweeps):
        bg = lab == 0
        for i in range(D):
            cnt = np.bincount(step[bg & (c == i)], minlength=nsteps).astype(float)
            expo = phi[i, sbin] * DT
            EL, Lk[i], Pm[i], pi0[i], _ = baum_welch(cnt, expo, Lk[i], Pm[i], pi0[i], rng.uniform(size=nsteps))
            Lflat[i * nsteps:(i + 1) * nsteps] = EL
        gibbs_explicit(c, step, binidx, kptr, pl, lag, Lflat, Lidx, phi, A, cpar, gpar, pcount, q, h, lab, par,
                       nfol, nch, rng.uniform(size=N), pchild, nu)
        Gfac = np.ones(N)
        Gfac[cidx] = [R.gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in cidx]
        nu = draw_nu(rng, np.log(np.maximum(pi, 1e-300)), nch.astype(float), A.sum(0)[c] * Gfac)
        hist = np.bincount(np.searchsorted(GRID, nu), minlength=len(GRID))[:len(GRID)].astype(float) + 0.5
        pi = hist / hist.sum()
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lflat[i * nsteps:(i + 1) * nsteps] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            cj = c == j
            res = minimize(R.kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[cj], nu[cj]),
                           method="L-BFGS-B", bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        Mw = np.bincount(c, weights=nu, minlength=D).astype(float)
        Gc = np.array([R.gcdf(cb[l], cpar[c[l]], gpar[c[l]]) for l in cidx])
        np.subtract.at(Mw, c[cidx], nu[cidx] * (1.0 - Gc))
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        A = cnt / np.maximum(Mw[None, :], 1e-12)
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            mu = float(nu.mean())
            accA += A * mu; accV += float(nu.var()) / mu ** 2
            accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    A = accA / nacc; f = np.clip(accF / nacc, 0.0, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return {"response_matrix": [[float(x) for x in row] for row in A.round(6)],
            "response_fraction": [float(x) for x in f.round(6)],
            "salience_variance": float(round(accV / nacc, 6))}


estimate = fit


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(fit(a.data_dir), fh, indent=1)
