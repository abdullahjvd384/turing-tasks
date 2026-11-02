"""Kill-fast prototype estimator (#381775): stochastic EM for a 3-type Hawkes process (types 0, 1 alarms at true
times; type 2 interventions recorded at chart-save times), constant exogenous rates.

Modes:
  naive    interventions at their recorded (save) times
  iid      latent intervention time tau = r - D0, D0 iid with a free histogram law on [0, 300] s (no deferral)
  exact    the stated charting rule: save attempt at tau + D0; a busy terminal (alarm in the last 60 s) defers
           the save to the end of the busy stretch; D0 law free histogram
  oracle   interventions at their true times (information wall)

The latent times are moved by exact Gibbs on a grid given all other times (labels integrated out); parent labels are
then sampled for the M-step and the endogenous fractions.

usage: python sem.py DATA.npz MODE [SWEEPS] [SEED]  -> prints JSON {A, rho, frac, c, g}
"""
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np
from numba import njit
from scipy.optimize import minimize

D = 3
L_CUT = 600.0
Q = 60.0
DMAX = 300.0
EDGES = np.array([0, .25, .5, 1, 2, 4, 8, 15, 30, 45, 60, 90, 120, 150, 180, 210, 240, 270, 300.0])
NB = len(EDGES) - 1
OFFS = np.array([1e-3, 4e-3, .015, .04, .1, .2, .4, .7, 1.1, 1.7, 2.6, 4.0])


@njit(cache=True)
def kern(c, g, s):
    if s <= 0.0 or s > L_CUT:
        return 0.0
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return (g / c) * (1.0 + s / c) ** (-1.0 - g) / z


@njit(cache=True)
def kcdf(c, g, s):
    if s <= 0.0:
        return 0.0
    if s >= L_CUT:
        return 1.0
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return (1.0 - (1.0 + s / c) ** (-g)) / z


@njit(cache=True)
def dcdf(p, d):
    """CDF of the piecewise-uniform delay law at d."""
    if d <= 0.0:
        return 0.0
    if d >= EDGES[-1]:
        return 1.0
    acc = 0.0
    for b in range(NB):
        if d >= EDGES[b + 1]:
            acc += p[b]
        else:
            acc += p[b] * (d - EDGES[b]) / (EDGES[b + 1] - EDGES[b])
            break
    return acc


@njit(cache=True)
def dpdf(p, d):
    if d < 0.0 or d > EDGES[-1]:
        return 0.0
    for b in range(NB):
        if d <= EDGES[b + 1]:
            return p[b] / (EDGES[b + 1] - EDGES[b])
    return 0.0


@njit(cache=True)
def lam_at(u, excl, ta, ka, tau, r, wmax, dst, mu, A, c, g):
    """Intensity of type dst at time u from all events strictly before u (excluding intervention excl)."""
    v = mu[dst]
    lo = np.searchsorted(ta, u - L_CUT)
    for q in range(lo, len(ta)):
        if ta[q] >= u:
            break
        v += A[dst, ka[q]] * kern(c[ka[q]], g[ka[q]], u - ta[q])
    lo = np.searchsorted(r, u - L_CUT)
    hi = np.searchsorted(r, u + wmax)
    for q in range(lo, hi):
        if q == excl:
            continue
        if tau[q] < u and u - tau[q] <= L_CUT:
            v += A[dst, 2] * kern(c[2], g[2], u - tau[q])
    return v


@njit(cache=True)
def all_lams(ta, ka, tau, r, wmax, mu, A, c, g, lam_a, lam_i):
    for q in range(len(ta)):
        lam_a[q] = lam_at(ta[q], -1, ta, ka, tau, r, wmax, ka[q], mu, A, c, g)
    for q in range(len(r)):
        lam_i[q] = lam_at(tau[q], q, ta, ka, tau, r, wmax, 2, mu, A, c, g)


@njit(cache=True)
def move_taus(ta, ka, tau, r, wlo, whi, defer, sa, wmax, T, mu, A, c, g, p, lam_a, lam_i, mode, seed):
    np.random.seed(seed)
    n_i = len(r)
    for k in range(n_i):
        lo_w, hi_w = wlo[k], whi[k]
        # grid: coarse 2-s points plus dense log-spaced points on both sides of every event near the window
        ng = int((hi_w - lo_w) / 2.0) + 2
        a0 = np.searchsorted(ta, lo_w - L_CUT); a1 = np.searchsorted(ta, hi_w + L_CUT)
        i0 = np.searchsorted(r, lo_w - L_CUT); i1 = np.searchsorted(r, hi_w + L_CUT + wmax)
        cand = np.empty(ng + 24 * (a1 - a0 + i1 - i0) + 4 * len(EDGES) + 2)
        m = 0
        for e in range(len(EDGES)):
            for base in (r[k], sa[k]):
                if base == sa[k] and not defer[k]:
                    continue
                for eps in (-1e-4, 1e-4):
                    x = base - EDGES[e] + eps
                    if lo_w <= x <= hi_w:
                        cand[m] = x; m += 1
        for z in range(ng):
            x = lo_w + z * 2.0
            if x > hi_w:
                x = hi_w
            cand[m] = x; m += 1
        cand[m] = hi_w; m += 1
        for q in range(a0, a1 + i1 - i0):
            if q < a1:
                tq = ta[q]
            else:
                qq = i0 + q - a1
                if qq == k:
                    continue
                tq = tau[qq]
            for off in OFFS:
                for sgn in (-1.0, 1.0):
                    x = tq + sgn * off
                    if lo_w <= x <= hi_w:
                        cand[m] = x; m += 1
        cand = np.sort(cand[:m])
        logw = np.empty(m)
        told = tau[k]
        for z in range(m):
            u = cand[z]
            ll = np.log(lam_at(u, k, ta, ka, tau, r, wmax, 2, mu, A, c, g))
            # effect on later alarms
            lo_u = min(u, told); hi_u = max(u, told) + L_CUT
            q0 = np.searchsorted(ta, lo_u)
            for q in range(q0, len(ta)):
                if ta[q] > hi_u:
                    break
                base = lam_a[q] - A[ka[q], 2] * kern(c[2], g[2], ta[q] - told)
                ll += np.log(base + A[ka[q], 2] * kern(c[2], g[2], ta[q] - u)) - np.log(lam_a[q])
            q0 = np.searchsorted(r, lo_u)
            q1 = np.searchsorted(r, hi_u + wmax)
            for q in range(q0, q1):
                if q == k:
                    continue
                if tau[q] > lo_u and tau[q] <= hi_u:
                    base = lam_i[q] - A[2, 2] * kern(c[2], g[2], tau[q] - told)
                    ll += np.log(base + A[2, 2] * kern(c[2], g[2], tau[q] - u)) - np.log(lam_i[q])
            comp = 0.0
            for i in range(D):
                comp += A[i, 2]
            ll -= comp * kcdf(c[2], g[2], T - u)
            if mode == 1:
                ob = dpdf(p, r[k] - u)
            else:
                if defer[k]:
                    ob = dcdf(p, r[k] - u) - dcdf(p, sa[k] - u)
                else:
                    ob = dpdf(p, r[k] - u)
            ll += np.log(ob + 1e-300)
            logw[z] = ll
        # cell widths
        wt = np.empty(m)
        mx = logw.max()
        for z in range(m):
            left = cand[z] - cand[z - 1] if z > 0 else 0.125
            right = cand[z + 1] - cand[z] if z < m - 1 else 0.125
            wt[z] = np.exp(logw[z] - mx) * 0.5 * (left + right)
        s = wt.sum()
        x = np.random.uniform(0.0, s)
        acc = 0.0
        zsel = m - 1
        for z in range(m):
            acc += wt[z]
            if acc >= x:
                zsel = z
                break
        left = 0.5 * (cand[zsel] + cand[zsel - 1]) if zsel > 0 else max(cand[zsel] - 0.0625, lo_w)
        right = 0.5 * (cand[zsel] + cand[zsel + 1]) if zsel < m - 1 else min(cand[zsel] + 0.0625, hi_w)
        tnew = left + np.random.uniform(0.0, 1.0) * (right - left)
        # update intensities of later events
        q0 = np.searchsorted(ta, min(told, tnew))
        for q in range(q0, len(ta)):
            if ta[q] - min(told, tnew) > L_CUT + abs(told - tnew):
                break
            lam_a[q] += A[ka[q], 2] * (kern(c[2], g[2], ta[q] - tnew) - kern(c[2], g[2], ta[q] - told))
        q0 = np.searchsorted(r, min(told, tnew))
        q1 = np.searchsorted(r, max(told, tnew) + L_CUT + wmax)
        for q in range(q0, q1):
            if q == k:
                continue
            lam_i[q] += A[2, 2] * (kern(c[2], g[2], tau[q] - tnew) - kern(c[2], g[2], tau[q] - told))
        tau[k] = tnew
        lam_i[k] = lam_at(tnew, k, ta, ka, tau, r, wmax, 2, mu, A, c, g)


@njit(cache=True)
def sample_labels(ta, ka, tau, r, wmax, mu, A, c, g, seed, lab_a, lab_i, lag_out, lagtype, nlag):
    """Parent type (-1 background) for every event; returns child-lag lists for the kernel M-step."""
    np.random.seed(seed)
    nl = 0
    for side in range(2):
        n = len(ta) if side == 0 else len(r)
        for e in range(n):
            u = ta[e] if side == 0 else tau[e]
            dst = ka[e] if side == 0 else 2
            # candidates
            tot = mu[dst]
            lo = np.searchsorted(ta, u - L_CUT)
            for q in range(lo, len(ta)):
                if ta[q] >= u:
                    break
                tot += A[dst, ka[q]] * kern(c[ka[q]], g[ka[q]], u - ta[q])
            lo2 = np.searchsorted(r, u - L_CUT)
            hi2 = np.searchsorted(r, u + wmax)
            for q in range(lo2, hi2):
                if side == 1 and q == e:
                    continue
                if tau[q] < u and u - tau[q] <= L_CUT:
                    tot += A[dst, 2] * kern(c[2], g[2], u - tau[q])
            x = np.random.uniform(0.0, tot)
            acc = mu[dst]
            res = -1; lag = 0.0
            if acc < x:
                done = False
                for q in range(lo, len(ta)):
                    if ta[q] >= u:
                        break
                    acc += A[dst, ka[q]] * kern(c[ka[q]], g[ka[q]], u - ta[q])
                    if acc >= x:
                        res = ka[q]; lag = u - ta[q]; done = True
                        break
                if not done:
                    for q in range(lo2, hi2):
                        if side == 1 and q == e:
                            continue
                        if tau[q] < u and u - tau[q] <= L_CUT:
                            acc += A[dst, 2] * kern(c[2], g[2], u - tau[q])
                            if acc >= x:
                                res = 2; lag = u - tau[q]
                                break
            if side == 0:
                lab_a[e] = res
            else:
                lab_i[e] = res
            if res >= 0:
                lag_out[nl] = lag; lagtype[nl] = res * 3 + dst; nl += 1
    nlag[0] = nl


@njit(cache=True)
def sample_d0(tau, r, defer, sa, p, seed, out):
    np.random.seed(seed)
    for k in range(len(r)):
        if not defer[k]:
            out[k] = r[k] - tau[k]
            continue
        a = max(sa[k] - tau[k], 0.0); b = min(r[k] - tau[k], EDGES[-1])
        fa = dcdf(p, a); fb = dcdf(p, b)
        x = fa + np.random.uniform(0.0, 1.0) * (fb - fa)
        # invert the CDF
        acc = 0.0
        val = b
        for bb in range(NB):
            if acc + p[bb] >= x:
                val = EDGES[bb] + (x - acc) / max(p[bb], 1e-300) * (EDGES[bb + 1] - EDGES[bb])
                break
            acc += p[bb]
        out[k] = min(max(val, a), b)


def fit_kernel(lags, c0, g0):
    if len(lags) < 20:
        return c0, g0

    def nll(th):
        c, g = th
        z = 1.0 - (1.0 + L_CUT / c) ** (-g)
        return -np.sum(np.log(g / c) - (1 + g) * np.log1p(lags / c) - np.log(z))
    res = minimize(nll, [c0, g0], method="L-BFGS-B", bounds=[(1.0, 10.0), (0.4, 0.9)])
    return float(res.x[0]), float(res.x[1])


def stretches(ta):
    """Busy stretches [start, end) of the terminal: union of [a, a + Q) over alarms a."""
    st, en = [], []
    for a in ta:
        if st and a < en[-1]:
            en[-1] = a + Q
        else:
            st.append(a); en.append(a + Q)
    return np.asarray(st), np.asarray(en)


def run(path, mode, sweeps=150, seed=1, init="rec"):
    d = np.load(path)
    rec, typ = d["rec"], d["type"]
    T = float(d["T"]) if "T" in d else 30 * 86400.0
    ma = typ < 2
    ta = rec[ma].astype(float); ka = typ[ma].astype(np.int64)
    r = rec[~ma].astype(float)
    if mode == "oracle":
        tau = d["true"][~ma].astype(float)
    else:
        tau = r.copy()
    o = np.argsort(r, kind="stable"); r = r[o]; tau = tau[o]
    st, en = stretches(ta)
    defer = np.zeros(len(r), np.bool_); sa = np.zeros(len(r))
    if mode in ("exact", "audit"):
        j = np.searchsorted(en, r - 5e-4)
        ok = (j < len(en)) & (np.abs(en[np.minimum(j, len(en) - 1)] - r) < 5e-4)
        defer = ok
        sa = np.where(ok, st[np.minimum(j, len(en) - 1)], 0.0)
    wlo = np.where(defer, sa - DMAX, r - DMAX); whi = r.copy()
    if mode == "audit":
        aud = d["audit"][~ma][o]
        tt = d["true"][~ma].astype(float)[o]
        wlo = np.where(aud, tt, wlo); whi = np.where(aud, tt, whi)
    wmax = float(max((whi - wlo).max(), (r - tau).max())) + 1.0
    mu = np.array([np.mean(typ == i) * len(typ) / T * 0.5 for i in range(D)])
    A = np.full((D, D), 0.1); c = np.full(D, 4.0); g = np.full(D, 0.6)
    wid = np.diff(EDGES); p = wid / wid.sum()
    if mode in ("iid", "exact", "audit"):
        tau = np.clip(r - 1.0, wlo, whi)
        if init == "true":
            tau = d["true"][~ma].astype(float)[o]
    lam_a = np.zeros(len(ta)); lam_i = np.zeros(len(r))
    lab_a = np.zeros(len(ta), np.int64); lab_i = np.zeros(len(r), np.int64)
    nev = len(ta) + len(r)
    lag_out = np.zeros(nev); lagtype = np.zeros(nev, np.int64); nlag = np.zeros(1, np.int64)
    d0 = np.zeros(len(r))
    keepA, keepF = [], []
    trace = []
    for sw in range(sweeps):
        all_lams(ta, ka, tau, r, wmax, mu, A, c, g, lam_a, lam_i)
        if mode in ("iid", "exact", "audit"):
            move_taus(ta, ka, tau, r, wlo, whi, defer, sa, wmax, T, mu, A, c, g, p, lam_a, lam_i,
                      1 if mode == "iid" else 2, seed * 100000 + sw)
        sample_labels(ta, ka, tau, r, wmax, mu, A, c, g, seed * 100000 + sw + 50000, lab_a, lab_i, lag_out, lagtype,
                      nlag)
        nl = nlag[0]; lags = lag_out[:nl]; lt = lagtype[:nl]
        cnt = np.zeros((D, D))
        for j in range(D):
            for i in range(D):
                cnt[i, j] = np.sum(lt == j * 3 + i)
        alltyp = np.concatenate([ka, np.full(len(r), 2)])
        alltime = np.concatenate([ta, tau])
        expo = np.zeros(D)
        for j in range(D):
            tt = alltime[alltyp == j]
            z = 1.0 - (1.0 + L_CUT / c[j]) ** (-g[j])
            expo[j] = np.sum(np.where(T - tt >= L_CUT, 1.0, (1.0 - (1.0 + np.clip(T - tt, 0, L_CUT) / c[j]) ** (-g[j])) / z))
        A = cnt / expo[None, :]
        labs = np.concatenate([lab_a, lab_i])
        mu = np.array([np.sum((labs == -1) & (alltyp == i)) / T for i in range(D)])
        for j in range(D):
            lj = lags[(lt // 3) == j]
            c[j], g[j] = fit_kernel(lj, c[j], g[j])
        if mode in ("iid", "exact", "audit"):
            sample_d0(tau, r, defer, sa, p, seed * 100000 + sw + 70000, d0)
            h = np.histogram(np.clip(d0, 0, DMAX - 1e-9), bins=EDGES)[0]
            p = (h + 5.0 * wid / wid.sum()) / (h.sum() + 5.0)
        trace.append([sw, round(float(A[0, 2]), 4), round(float(A[2, 0]), 4), round(float(A[0, 0]), 4),
                      round(float(p[:3].sum()), 4)])
        if sw >= sweeps // 2:
            keepA.append(A.copy())
            keepF.append([np.mean(labs[alltyp == i] >= 0) for i in range(D)])
    Am = np.mean(keepA, axis=0)
    return dict(A=Am.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(Am)))),
                frac=np.mean(keepF, axis=0).round(4).tolist(), c=c.round(3).tolist(), g=g.round(3).tolist(),
                p=p.round(4).tolist(), trace=trace)


if __name__ == "__main__":
    path, mode = sys.argv[1], sys.argv[2]
    sweeps = int(sys.argv[3]) if len(sys.argv) > 3 else 150
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    init = sys.argv[5] if len(sys.argv) > 5 else "rec"
    import time
    t0 = time.time()
    res = run(path, mode, sweeps, seed, init)
    res["seconds"] = round(time.time() - t0, 1)
    out = sys.argv[6] if len(sys.argv) > 6 else None
    txt = json.dumps(res)
    if out:
        open(out, "w", encoding="utf-8").write(txt)
    print(txt[:400])
