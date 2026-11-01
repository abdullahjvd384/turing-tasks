"""Prototype reference for #404444: #393534's stochastic EM with LEVEL-MODULATED responses.

Intensity of species i:  L_i(t) * [ phi_i(hour) + sum_{calls k < t} A[i, c_k] g_{c_k}(t - t_k) ]  + co-evoked part.
Changes against #393534's estimate.py:
  * the level emission at each 60-s step uses every exogenous AND response call of species i, with exposure
    phi_i * DT + sum_j A[i, j] G_j[step] (G_j = kernel mass of all species-j calls falling in the step);
  * the Gibbs weight of a response is L_i(t_k) A[i, j] g_j(lag);
  * M-step A[i, j] = n_ij / sum_steps L_i[step] G_j[step]; the kernel shape uses the compensator with the level
    at the parent's step (approximation);
  * reported A[i, :] is scaled by the time average of the sampled level path (the level has average 1).
Modes (--level): ffbs (reference, latent Markov-jump level), plugin:<sd minutes> (level fixed to a Gaussian
smoother of the species' call counts over the daily profile), one (no level, L = 1).
usage: python ref.py --data-dir DIR --output FILE [--level MODE] [--sweeps N] [--seed S]
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.optimize import minimize

D = 3
L_CUT = 600.0
DAY = 86400.0
DT = 60.0
K = 24
Q = 41
LOG_RANGE = 3.0
W = 2.0
HB = 8
NMAX = 10
C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9


@njit(cache=False)
def make_pairs(t):
    N = t.shape[0]
    kptr = np.zeros(N + 1, np.int64); ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        kptr[k + 1] = kptr[k] + (k - ptr)
    pl = np.zeros(kptr[N], np.int64); lag = np.zeros(kptr[N])
    idx = 0; ptr = 0
    for k in range(N):
        while t[k] - t[ptr] > L_CUT:
            ptr += 1
        for l in range(ptr, k):
            pl[idx] = l; lag[idx] = t[k] - t[l]; idx += 1
    return kptr, pl, lag


@njit(cache=False)
def gdens(s, cc, gg):
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (gg / cc) * (1.0 + s / cc) ** (-(1.0 + gg)) / z


@njit(cache=False)
def gcdf(s, cc, gg):
    if s <= 0.0:
        return 0.0
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / cc) ** (-gg)
    return (1.0 - (1.0 + s / cc) ** (-gg)) / z


@njit(cache=False)
def step_mass(t, c, cpar, gpar, nsteps, T):
    """G[j, s] = kernel mass of all species-j calls inside step s (end of record respected)."""
    G = np.zeros((D, nsteps))
    for l in range(t.shape[0]):
        j = c[l]; s = int(t[l] / DT)
        prev = 0.0
        while s < nsteps:
            b = min((s + 1) * DT, T, t[l] + L_CUT) - t[l]
            cur = gcdf(b, cpar[j], gpar[j])
            G[j, s] += cur - prev
            prev = cur
            if (s + 1) * DT >= t[l] + L_CUT:
                break
            s += 1
    return G


@njit(cache=False)
def ffbs(c, step, lab, phi, sbin, nsteps, Lq, pri, p, u_jump, u_pick, Lidx, A, G):
    Qn = Lq.shape[0]
    logL = np.log(Lq)
    cnt = np.zeros((D, nsteps))
    for k in range(c.shape[0]):
        if lab[k] != 1:
            cnt[c[k], step[k]] += 1.0
    jumps = 0.0; ss2 = 0.0; ndraw = 0.0
    al = np.zeros((nsteps, Qn))
    for i in range(D):
        for t in range(nsteps):
            Ph = phi[i, sbin[t]] * DT
            for j in range(D):
                Ph += A[i, j] * G[j, t]
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, t] * logL[q] - Lq[q] * Ph
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pri[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, nsteps):
            tot = 0.0
            for q in range(Qn):
                al[t, q] *= (1.0 - p) * al[t - 1, q] + p * pri[q]; tot += al[t, q]
            for q in range(Qn):
                al[t, q] /= tot
        u = u_pick[i, nsteps - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[nsteps - 1, q]
            if u <= acc:
                cur = q; break
        Lidx[i, nsteps - 1] = cur
        for t in range(nsteps - 2, -1, -1):
            stay = (1.0 - p) * al[t, cur]
            jmp = p * pri[cur]
            if u_jump[i, t] < jmp / (jmp + stay):
                jumps += 1.0; ss2 += logL[cur] ** 2; ndraw += 1.0
                u = u_pick[i, t]; acc = 0.0; nq = Qn - 1
                for q in range(Qn):
                    acc += al[t, q]
                    if u <= acc:
                        nq = q; break
                cur = nq
            Lidx[i, t] = cur
        ss2 += logL[Lidx[i, 0]] ** 2; ndraw += 1.0
    return jumps, ss2, ndraw


@njit(cache=False)
def gibbs(c, step, binidx, kptr, pl, lag, Lpath, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol, u, pchild):
    N = c.shape[0]; hw = W / HB
    R = np.zeros(NMAX + 1)
    for n in range(NMAX):
        R[n] = (n + 1) * pcount[n + 1] / max(pcount[n], 1e-300)
    wbuf = np.zeros(4096); kind = np.zeros(4096, np.int64); who = np.zeros(4096, np.int64)
    for k in range(N):
        if lab[k] == 0 and nfol[k] > 0:
            pchild[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[par[k]] -= 1
        i = c[k]
        lv = Lpath[i, step[k]]
        wbuf[0] = lv * phi[i, binidx[k]] * pcount[0]; kind[0] = 0; who[0] = -1
        tot = wbuf[0]; tch = 0.0
        m = 1
        for pp in range(kptr[k], kptr[k + 1]):
            if m >= 4094:
                break
            l = pl[pp]; j = c[l]
            v = lv * A[i, j] * gdens(lag[pp], cpar[j], gpar[j])
            wbuf[m] = v; kind[m] = 2; who[m] = l; tot += v; tch += v; m += 1
            if lag[pp] <= W and lag[pp] > 0.0 and lab[l] == 0 and nfol[l] < NMAX:
                b = min(int(lag[pp] / hw), HB - 1)
                v = R[nfol[l]] * q[j, i] * h[b] / hw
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


@njit(cache=False)
def kernel_obj(x, lags_j, cb_j, wts_j, nij):
    """Profile negative log-likelihood of the kernel of evoking species j (A[:, j] profiled out); the
    compensator of receiver i uses the level at the parent's step (wts_j[i, l])."""
    cc = np.exp(x[0]); gg = np.exp(x[1])
    v = 0.0
    for s in lags_j:
        v += np.log(max(gdens(s, cc, gg), 1e-300))
    for i in range(D):
        if nij[i] <= 0:
            continue
        M = 0.0
        for l in range(cb_j.shape[0]):
            M += wts_j[i, l] * gcdf(cb_j[l], cc, gg)
        v -= nij[i] * np.log(M)
    return -v


@njit(cache=False)
def loo_mass(t, c, step, isexo, cpar, gpar, nsteps, T, Lpath, kern, expo):
    """M[i, j] = sum over species-j parents l of sum_s Lhat_i^{(-l)}[s] * mass_l(s): the level of the parent's own
    species is taken leave-one-out (the parent's own exogenous count removed from the smoother)."""
    M = np.zeros((D, D)); hk = kern.shape[0] // 2
    for l in range(t.shape[0]):
        j = c[l]; s = int(t[l] / DT); prev = 0.0
        while s < nsteps:
            b = min((s + 1) * DT, T, t[l] + L_CUT) - t[l]
            cur = gcdf(b, cpar[j], gpar[j]); ms = cur - prev; prev = cur
            for i in range(D):
                lv = Lpath[i, s]
                if i == j and isexo[l]:
                    o = s - step[l]
                    if -hk <= o <= hk:
                        lv -= kern[o + hk] / expo[i, s]
                        if lv < 0.0:
                            lv = 0.0
                M[i, j] += lv * ms
            if (s + 1) * DT >= t[l] + L_CUT:
                break
            s += 1
    return M


def exo_smoother(step, c, isexo, phi, sbin, nsteps, width_min):
    """Level from the smoothed exogenous counts over the smoothed expected exogenous counts (Gaussian sd
    width_min minutes); returns the path, the discrete kernel and the smoothed exposure."""
    hk = int(4 * width_min) + 1
    x = np.arange(-hk, hk + 1); kern = np.exp(-0.5 * (x / width_min) ** 2); kern /= kern.sum()
    L = np.ones((D, nsteps)); expo = np.ones((D, nsteps))
    for i in range(D):
        cnt = np.bincount(step[isexo & (c == i)], minlength=nsteps).astype(float)
        e = phi[i, sbin] * DT
        sc = np.convolve(cnt, kern, mode="same"); se = np.maximum(np.convolve(e, kern, mode="same"), 1e-12)
        L[i] = sc / se; expo[i] = se
    return L, kern, expo


def plugin_level(t, c, T, nsteps, sbin, width_min):
    """Level fixed to a Gaussian smoother (sd width_min minutes) of the species' call counts over the
    daily profile, normalised to time average 1."""
    L = np.ones((D, nsteps))
    st = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    for i in range(D):
        cnt = np.bincount(st[c == i], minlength=nsteps).astype(float)
        prof = np.bincount(sbin, weights=cnt, minlength=K) / np.bincount(sbin, minlength=K)
        sm = gaussian_filter1d(cnt, width_min, mode="nearest") / np.maximum(
            gaussian_filter1d(prof[sbin], width_min, mode="nearest"), 1e-9)
        L[i] = np.maximum(sm, 0.02) / np.maximum(sm, 0.02).mean()
    return L


def fit(data_dir, sweeps=400, seed=0, level="ffbs", nococ=False):
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(f"{data_dir}/calls.csv")
    rec = pd.read_csv(f"{data_dir}/record.csv")
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0; c = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, c = t[o], c[o]
    N = len(t)
    T = t1 - t0
    nsteps = int(np.ceil(T / DT))
    step = np.minimum((t / DT).astype(np.int64), nsteps - 1)
    binidx = (((t + t0) % DAY) / 3600.0).astype(np.int64) % K
    sbin = ((((np.arange(nsteps) + 0.5) * DT + t0) % DAY) / 3600.0).astype(np.int64) % K
    cb = T - t
    kptr, pl, lag = make_pairs(t)
    n = np.bincount(c, minlength=D).astype(float)
    A = np.full((D, D), 0.1); cpar = np.full(D, 6.0); gpar = np.full(D, 0.6)
    pcount = np.r_[0.8, np.full(NMAX, 0.2 / NMAX)]
    if nococ:                                   # control: no co-evoked term (every call exogenous or response)
        pcount = np.r_[1.0, np.zeros(NMAX)]
    q = np.full((D, D), 1.0 / D); h = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.6 * n / T)[:, None], K, 1)
    sigma = 0.5; p = 1.0 - np.exp(-DT / 1800.0)
    logL = np.linspace(-LOG_RANGE, LOG_RANGE, Q); Lq = np.exp(logL)
    lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64); nfol = np.zeros(N, np.int64)
    Lidx = np.full((D, nsteps), Q // 2, np.int64)
    exoloo = level.startswith("exoloo")
    if level == "ffbs":
        Lpath = Lq[Lidx]
    elif exoloo:
        Lpath = np.ones((D, nsteps)); wexo = float(level.split(":")[1])
    elif level == "one":
        Lpath = np.ones((D, nsteps))
    else:
        Lpath = plugin_level(t, c, T, nsteps, sbin, float(level.split(":")[1]))
    pchild = np.zeros(N)
    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); nacc = 0
    hw = W / HB
    G = step_mass(t, c, cpar, gpar, nsteps, T)
    for sw in range(sweeps):
        if level == "ffbs":
            pri = np.exp(-0.5 * (logL / sigma) ** 2); pri /= pri.sum()
            jumps, ss2, ndraw = ffbs(c, step, lab, phi, sbin, nsteps, Lq, pri, p,
                                     rng.uniform(size=(D, nsteps)), rng.uniform(size=(D, nsteps)), Lidx, A, G)
            Lpath = Lq[Lidx]
            sigma = float(np.sqrt(ss2 / ndraw)); p = min(max(jumps / ((nsteps - 1) * D), 1e-6), 0.5)
        if exoloo and sw > 0:
            Lpath, kern, expo = exo_smoother(step, c, lab == 0, phi, sbin, nsteps, wexo)
            Lpath = np.maximum(Lpath / Lpath.mean(1, keepdims=True), 0.01)
        gibbs(c, step, binidx, kptr, pl, lag, Lpath, phi, A, cpar, gpar, pcount, q, h, lab, par, nfol,
              rng.uniform(size=N), pchild)
        bg = lab == 0
        num = np.zeros((D, K)); np.add.at(num, (c[bg], binidx[bg]), 1.0)
        den = np.zeros((D, K))
        for i in range(D):
            np.add.at(den[i], sbin, Lpath[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ch = lab == 2
        pc = par[ch]; lagc = t[ch] - t[pc]
        cnt = np.zeros((D, D)); np.add.at(cnt, (c[ch], c[pc]), 1.0)
        for j in range(D):
            sel = c[pc] == j
            if sel.sum() < 5:
                continue
            cj = c == j
            wts = np.ascontiguousarray(Lpath[:, step[cj]])
            res = minimize(kernel_obj, np.log([cpar[j], gpar[j]]), args=(lagc[sel], cb[cj], wts, cnt[:, j]),
                           method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (np.log(G_LO), np.log(G_HI))],
                           options={"maxiter": 30})
            cpar[j], gpar[j] = np.exp(res.x)
        G = step_mass(t, c, cpar, gpar, nsteps, T)
        M = Lpath @ G.T                                    # M[i, j] = sum_s L_i[s] G_j[s]
        if exoloo and sw > 0:
            Lraw, kern, expo = exo_smoother(step, c, lab == 0, phi, sbin, nsteps, wexo)
            M = loo_mass(t, c, step, lab == 0, cpar, gpar, nsteps, T, Lraw, kern, expo)
            M = M / Lraw.mean(1)[:, None]                  # level normalised to average 1
        A = cnt / np.maximum(M, 1e-12)
        fo = lab == 1; pf = par[fo]
        hist = np.bincount(nfol[bg], minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pcount = hist / hist.sum()
        if nococ:
            pcount = np.r_[1.0, np.zeros(NMAX)]
        qc = np.zeros((D, D)); np.add.at(qc, (c[pf], c[fo]), 1.0); qc += 0.5
        q = qc / qc.sum(1, keepdims=True)
        hb = np.bincount(np.minimum(((t[fo] - t[pf]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        h = hb / hb.sum()
        if sw >= burn:
            accA += A * Lpath.mean(1)[:, None]; accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                c=cpar.round(2).tolist(), gamma=gpar.round(3).tolist(), pcount=pcount.round(3).tolist(),
                sigma=round(sigma, 3), dwell=round(DT / p, 1), fol_share=float((lab == 1).mean()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--level", default="ffbs")
    ap.add_argument("--sweeps", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--nococ", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    est = fit(a.data_dir, a.sweeps, a.seed, a.level, a.nococ)
    est["seconds"] = round(time.time() - t0, 1)
    est["level_mode"] = a.level + (" nococ" if a.nococ else "")
    with open(a.output, "w") as fh:
        json.dump(est, fh, indent=1)
