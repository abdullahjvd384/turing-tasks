"""Structurally independent comparator for task #404488 (correct alternative; not shipped as the reference).

Same stated model as the reference, different construction in three parts:
  * salience pairs are SAMPLED per call each sweep (data augmentation, no collapsing): given its current numbers of
    conspecific and heterospecific responses and its exposure, call l draws (x_l, y_l) from its grid posterior, and
    the relabelling sweep uses A[i, j] g_j(lag) x_l (i = j) or y_l (i != j) directly;
  * the salience moments come from the factorial moments of the response counts later than 2.5 s of the calls with
    complete response windows (the reference: later than 2 s, every call weighted by its kernel mass in the record);
    the sampled pairs are recoloured linearly to those moments and the law is their histogram on a 25 x 25 grid of
    [0, 9.6]^2 (the reference: a 21 x 21 grid, EM step of the mixing law tilted in KL divergence to the moments);
  * the level is a 12-state Markov chain per species on 30-s steps with a FREE 12 x 12 transition matrix estimated
    from the sampled paths (the reference: 41-point grid, 60-s steps, stay / drift / redraw).
Shared with the reference: the stated model, the time-ordered relabelling scheme, the co-evoked cluster laws, and
the kernel helpers imported from estimate.py.
Shipped copy of dev/task-404488/alt/independent.py (only this import path differs): run live by the verifier as the
control `independent` (README, Verification).
usage: python3 independent.py --data-dir DIR --output FILE.json
"""
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import argparse
import json
import math
import sys
import time

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))   # the reference estimate.py one level up (solution/, or alt/ when staged)
from estimate import candidate_parents, kdens, kcdf, kernel_negll, DCON, DHET, WLO  # noqa: E402

NS = 3
LAG = 600.0
WIN = 2.0
FCUT = 2.5            # salience moments from responses later than FCUT s
DAY = 86400.0
STEP = 30.0
NBIN = 72              # daily profile bins (20 min)
K = 12
NH = 8
NFMAX = 10
CLO, CHI, GLO, GHI = 2.0, 8.0, 1.0, 1.5     # stated kernel class
SG = np.arange(25) * 0.4
SWEEPS = 360
TIME_BUDGET = 540.0


@njit(cache=False)
def mm_ffbs(cnt_i, ex_i, lv, P, p0, uu, path):
    """Forward filtering / backward sampling of one species' K-state chain; returns transition counts."""
    nst = cnt_i.shape[0]
    al = np.empty((nst, K))
    for t in range(nst):
        mx = -1e300
        for q in range(K):
            v = cnt_i[t] * math.log(lv[q]) - lv[q] * ex_i[t]
            al[t, q] = v
            if v > mx:
                mx = v
        for q in range(K):
            al[t, q] = math.exp(al[t, q] - mx)
        if t == 0:
            for q in range(K):
                al[0, q] *= p0[q]
        else:
            for q in range(K):
                s = 0.0
                for r in range(K):
                    s += al[t - 1, r] * P[r, q]
                al[t, q] *= s
        tot = 0.0
        for q in range(K):
            tot += al[t, q]
        for q in range(K):
            al[t, q] /= tot
    trans = np.zeros((K, K))
    u = uu[nst - 1]; acc = 0.0; cur = K - 1
    for q in range(K):
        acc += al[nst - 1, q]
        if u <= acc:
            cur = q; break
    path[nst - 1] = cur
    w = np.empty(K)
    for t in range(nst - 2, -1, -1):
        tot = 0.0
        for r in range(K):
            w[r] = al[t, r] * P[r, cur]; tot += w[r]
        x = uu[t] * tot; acc = 0.0; nq = K - 1
        for r in range(K):
            acc += w[r]
            if x <= acc:
                nq = r; break
        trans[nq, cur] += 1.0
        cur = nq
        path[t] = cur
    return trans


@njit(cache=False)
def sweep(sp, stp, hbin, start, par, gap, lvals, path, phi, A, kc, kg, pcl, qmix, hdel, lab, parent, nfol, ncon,
          nhet, uu, presp, xs, ys):
    n = sp.shape[0]
    hw = (WIN - WLO) / NH
    ratio = np.zeros(NFMAX + 1)
    for m in range(NFMAX):
        ratio[m] = (m + 1) * pcl[m + 1] / max(pcl[m], 1e-300)
    cap = 8192
    wt = np.empty(cap); kind = np.empty(cap, np.int64); src = np.empty(cap, np.int64)
    for k in range(n):
        if lab[k] == 0 and nfol[k] > 0:
            presp[k] = 0.0
            continue
        if lab[k] == 1:
            nfol[parent[k]] -= 1
        elif lab[k] == 2:
            l = parent[k]
            if sp[k] == sp[l]:
                ncon[l] -= 1
            else:
                nhet[l] -= 1
        i = sp[k]
        wt[0] = lvals[i, path[i, stp[k]]] * phi[i, hbin[k]] * pcl[0]; kind[0] = 0; src[0] = -1
        tot = wt[0]; tresp = 0.0; m = 1
        for pp in range(start[k], start[k + 1]):
            if m >= cap - 2:
                break
            l = par[pp]; j = sp[l]; s = gap[pp]
            sal = xs[l] if i == j else ys[l]
            d = DCON if i == j else DHET
            if sal > 0.0 and s >= d:
                v = A[i, j] * kdens(s, kc[j], kg[j], d) * sal
                wt[m] = v; kind[m] = 2; src[m] = l; tot += v; tresp += v; m += 1
            if s <= WIN + 0.0015 and s >= WLO - 0.0015 and lab[l] == 0 and nfol[l] < NFMAX:
                hbk = min(max(int((s - WLO) / hw), 0), NH - 1)
                v = ratio[nfol[l]] * qmix[j, i] * hdel[hbk] / hw
                wt[m] = v; kind[m] = 1; src[m] = l; tot += v; m += 1
        presp[k] = tresp / tot
        x = uu[k] * tot; acc = 0.0; pick = m - 1
        for r in range(m):
            acc += wt[r]
            if x <= acc:
                pick = r; break
        lab[k] = kind[pick]; parent[k] = src[pick]
        if kind[pick] == 1:
            nfol[src[pick]] += 1
        elif kind[pick] == 2:
            l = src[pick]
            if sp[l] == i:
                ncon[l] += 1
            else:
                nhet[l] += 1


@njit(cache=False)
def draw_pairs(lpi, gx, gy, a_arr, b_arr, mc_arr, mh_arr, uu, xs, ys, hist):
    """Draw each call's pair from its grid posterior pi(x, y) x^a e^(-x mc) y^b e^(-y mh) and accumulate the
    histogram of the draws. The grid is the product SG x SG (g = ix * S + iy), so the posterior weight factorises
    into pi(g) times a function of x and a function of y: per call only 2 S logarithms are evaluated. If the
    factorised weights underflow, the call falls back to the direct log-space evaluation (draw_pair_log)."""
    G = gx.shape[0]
    S = int(round(math.sqrt(G)))
    lmax = -1e300
    for g in range(G):
        if lpi[g] > lmax:
            lmax = lpi[g]
    pw = np.empty(G)
    for g in range(G):
        pw[g] = 0.0 if lpi[g] < -1e299 else math.exp(lpi[g] - lmax)
    sg = np.empty(S); lsg = np.empty(S)
    for k in range(S):
        sg[k] = gy[k]
        lsg[k] = math.log(sg[k]) if sg[k] > 0.0 else 0.0
    ux = np.empty(S); uy = np.empty(S); w = np.empty(G); lw = np.empty(G)
    for r in range(a_arr.shape[0]):
        a = a_arr[r]; b = b_arr[r]; mc = mc_arr[r]; mh = mh_arr[r]
        bx = -1e300; by = -1e300
        for k in range(S):
            if a > 0 and sg[k] <= 0.0:
                ux[k] = -1e300
            else:
                ux[k] = (a * lsg[k] if a > 0 else 0.0) - sg[k] * mc
            if b > 0 and sg[k] <= 0.0:
                uy[k] = -1e300
            else:
                uy[k] = (b * lsg[k] if b > 0 else 0.0) - sg[k] * mh
            if ux[k] > bx:
                bx = ux[k]
            if uy[k] > by:
                by = uy[k]
        for k in range(S):
            ux[k] = 0.0 if ux[k] < -1e299 else math.exp(ux[k] - bx)
            uy[k] = 0.0 if uy[k] < -1e299 else math.exp(uy[k] - by)
        tot = 0.0
        for ix in range(S):
            ex = ux[ix]; base = ix * S
            for iy in range(S):
                v = pw[base + iy] * ex * uy[iy]
                w[base + iy] = v
                tot += v
        if tot < 1e-250:
            pick = draw_pair_log(lpi, gx, gy, a, b, mc, mh, uu[r], lw)
        else:
            x = uu[r] * tot; acc = 0.0; pick = G - 1
            for g in range(G):
                acc += w[g]
                if x <= acc:
                    pick = g; break
        xs[r] = gx[pick]; ys[r] = gy[pick]; hist[pick] += 1.0


@njit(cache=False)
def draw_pair_log(lpi, gx, gy, a, b, mc, mh, u, lw):
    """One call's draw by direct log-space evaluation of the grid posterior (fallback of draw_pairs)."""
    G = gx.shape[0]
    if True:
        best = -1e300
        for g in range(G):
            v = lpi[g]
            if (a > 0 and gx[g] <= 0.0) or (b > 0 and gy[g] <= 0.0) or v < -1e299:
                lw[g] = -1e300; continue
            if a > 0:
                v += a * math.log(gx[g])
            if b > 0:
                v += b * math.log(gy[g])
            v -= gx[g] * mc + gy[g] * mh
            lw[g] = v
            if v > best:
                best = v
        tot = 0.0
        for g in range(G):
            lw[g] = 0.0 if lw[g] <= -1e299 else math.exp(lw[g] - best)
            tot += lw[g]
        x = u * tot; acc = 0.0; pick = G - 1
        for g in range(G):
            acc += lw[g]
            if x <= acc:
                pick = g; break
    return pick


def fit(data_dir, sweeps=SWEEPS, seed=1, time_budget=TIME_BUDGET):
    t_begin = time.time()
    rng = np.random.default_rng(seed)
    ev = pd.read_csv(os.path.join(data_dir, "calls.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = ev["time"].to_numpy(float) - t0
    sp = ev["species"].to_numpy(np.int64)
    o = np.argsort(t, kind="stable"); t, sp = t[o], sp[o]
    n = t.shape[0]; T = t1 - t0
    nst = int(math.ceil(T / STEP))
    stp = np.minimum((t / STEP).astype(np.int64), nst - 1)
    hbin = ((((t + t0) % DAY) / (DAY / NBIN)).astype(np.int64)) % NBIN
    hb_step = (((((np.arange(nst) + 0.5) * STEP + t0) % DAY) / (DAY / NBIN)).astype(np.int64)) % NBIN
    tail = T - t
    start, par, gap = candidate_parents(t)
    counts = np.bincount(sp, minlength=NS).astype(float)

    gx = np.repeat(SG, SG.size); gy = np.tile(SG, SG.size)
    ins = (gx <= 8.0) & (gy <= 8.0)
    pi = np.where(ins, 1.0, 0.0); pi /= pi.sum()          # uniform start on the stated support
    A = np.full((NS, NS), 0.1); kc = np.full(NS, 6.0); kg = np.full(NS, 1.0)
    pcl = np.r_[0.8, np.full(NFMAX, 0.2 / NFMAX)]
    qmix = np.full((NS, NS), 1.0 / NS); hdel = np.full(NH, 1.0 / NH)
    phi = np.repeat((0.6 * counts / T)[:, None], NBIN, 1)
    lvals = np.repeat(np.exp(np.linspace(-1.6, 1.6, K))[None, :], NS, 0)
    P = np.repeat((np.full((K, K), 0.002 / (K - 1)) + np.eye(K) * (0.998 - 0.002 / (K - 1)))[None], NS, 0)
    p0 = np.full(K, 1.0 / K)
    path = np.full((NS, nst), K // 2, np.int64)
    lab = np.zeros(n, np.int64); parent = np.full(n, -1, np.int64)
    nfol = np.zeros(n, np.int64); ncon = np.zeros(n, np.int64); nhet = np.zeros(n, np.int64)
    presp = np.zeros(n)
    xs = np.ones(n); ys = np.ones(n)
    hw = (WIN - WLO) / NH
    trace = []
    for it in range(sweeps):
        exo = lab == 0
        for i in range(NS):
            cnt_i = np.bincount(stp[exo & (sp == i)], minlength=nst).astype(float)
            ex_i = phi[i, hb_step] * STEP
            tr = mm_ffbs(cnt_i, ex_i, lvals[i], P[i], p0, rng.uniform(size=nst), path[i])
            tr += 0.1 / K
            P[i] = tr / tr.sum(1, keepdims=True)
        sweep(sp, stp, hbin, start, par, gap, lvals, path, phi, A, kc, kg, pcl, qmix, hdel, lab, parent, nfol,
              ncon, nhet, rng.uniform(size=n), presp, xs, ys)
        exo = lab == 0
        # level values (per species, state means given the path) and the daily profile
        for i in range(NS):
            ci = np.bincount(path[i][stp[exo & (sp == i)]], minlength=K).astype(float)
            ei = np.bincount(path[i], weights=phi[i, hb_step] * STEP, minlength=K)
            lvals[i] = np.where(ei > 0, (ci + 0.5) / np.maximum(ei, 1e-12), lvals[i])
            lvals[i] = np.sort(np.maximum(lvals[i], 1e-6))
        num = np.zeros((NS, NBIN)); np.add.at(num, (sp[exo], hbin[exo]), 1.0)
        den = np.zeros((NS, NBIN))
        for i in range(NS):
            np.add.at(den[i], hb_step, lvals[i][path[i]] * STEP)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        # kernel and response matrix given the sampled saliences
        rs = lab == 2
        pr = parent[rs]; lagr = t[rs] - t[pr]
        het = A.sum(0) - np.diag(A)
        for j in range(NS):
            sel = sp[pr] == j
            if sel.sum() < 5:
                continue
            cj = sp == j
            dg = np.where(sp[rs][sel] == j, DCON, DHET)
            res = minimize(kernel_negll, np.log([kc[j], kg[j]]),
                           args=(lagr[sel], dg, tail[cj], A[j, j] * xs[cj], het[j] * ys[cj]), method="L-BFGS-B",
                           bounds=[(math.log(CLO), math.log(CHI)), (math.log(GLO), math.log(GHI))],
                           options={"maxiter": 30})
            kc[j], kg[j] = np.exp(res.x)
        Fc = F_update(tail, sp, kc, kg, DCON); Fh = F_update(tail, sp, kc, kg, DHET)
        expo_c = np.bincount(sp, weights=xs * Fc, minlength=NS)
        expo_h = np.bincount(sp, weights=ys * Fh, minlength=NS)
        cnt = np.zeros((NS, NS)); np.add.at(cnt, (sp[rs], sp[pr]), 1.0)
        A = np.empty((NS, NS))
        for j in range(NS):
            for i in range(NS):
                A[i, j] = cnt[i, j] / max(expo_c[j] if i == j else expo_h[j], 1e-12)
        # salience draws and the law (histogram of the draws, rescaled to means 1 by moving A)
        het = A.sum(0) - np.diag(A)
        mc = np.diag(A)[sp] * Fc; mh = het[sp] * Fh
        hist = np.zeros(gx.size)
        draw_pairs(np.log(np.maximum(pi, 1e-300)) + np.where(pi > 0, 0.0, -1e300), gx, gy, ncon, nhet, mc, mh,
                   rng.uniform(size=n), xs, ys, hist)
        # moments of the late responses (> FCUT s, calls at least LAG s before the end): factorial moments
        vt, ct = far_moments(t, sp, lab, parent, tail)
        # recolour the sampled pairs linearly to those moments (means 1), then the law is their grid histogram
        S = np.cov(np.vstack([xs, ys]))
        St = np.array([[vt[0], ct * math.sqrt(vt[0] * vt[1])], [ct * math.sqrt(vt[0] * vt[1]), vt[1]]])
        try:
            M = np.linalg.cholesky(St) @ np.linalg.inv(np.linalg.cholesky(S))
            z = 1.0 + M @ (np.vstack([xs, ys]) - np.array([[xs.mean()], [ys.mean()]]))
            xs = np.clip(z[0], 0.0, 8.0); ys = np.clip(z[1], 0.0, 8.0)
        except np.linalg.LinAlgError:
            pass
        ix = np.clip(np.rint(xs / (SG[1] - SG[0])).astype(np.int64), 0, SG.size - 1)
        iy = np.clip(np.rint(ys / (SG[1] - SG[0])).astype(np.int64), 0, SG.size - 1)
        hist = np.bincount(ix * SG.size + iy, minlength=gx.size).astype(float)
        pi = (hist + 0.02 * ins) / (hist + 0.02 * ins).sum()
        # cluster laws
        fo = lab == 1; pf = parent[fo]
        hc = np.bincount(nfol[exo], minlength=NFMAX + 1)[:NFMAX + 1].astype(float) + 0.5
        pcl = hc / hc.sum()
        qc = np.zeros((NS, NS)); np.add.at(qc, (sp[pf], sp[fo]), 1.0); qc += 0.5
        qmix = qc / qc.sum(1, keepdims=True)
        hbn = np.bincount(np.clip(((t[fo] - t[pf] - WLO) / hw).astype(np.int64), 0, NH - 1), minlength=NH).astype(float) + 0.5
        hdel = hbn / hbn.sum()
        mx, my = pi @ gx, pi @ gy
        vx = pi @ gx ** 2 / mx ** 2 - 1.0; vy = pi @ gy ** 2 / my ** 2 - 1.0
        cr = (pi @ (gx * gy) / (mx * my) - 1.0) / math.sqrt(max(vx * vy, 1e-12))
        Arep = A * my; Arep[np.diag_indices(NS)] = np.diag(A) * mx
        trace.append((Arep, np.bincount(sp, weights=presp, minlength=NS) / counts, vt[0], vt[1], ct))
        if time.time() - t_begin > time_budget and it >= 99:
            break
    half = trace[len(trace) // 2:]
    return dict(A=sum(x[0] for x in half) / len(half), f=sum(x[1] for x in half) / len(half),
                V=[float(np.mean([x[2] for x in half])), float(np.mean([x[3] for x in half]))],
                corr=float(np.mean([x[4] for x in half])), sweeps_done=len(trace), c=kc.round(2).tolist(),
                gamma=kg.round(3).tolist(), seconds=round(time.time() - t_begin, 1))


def far_moments(t, sp, lab, parent, tail):
    """Var x, Var y, corr from the factorial moments of the response counts later than FCUT s; only calls at least
    LAG s before the end of the record (complete response windows), species-wise mean counts."""
    n = t.shape[0]
    rs = np.nonzero(lab == 2)[0]; pr = parent[rs]
    keep = (t[rs] - t[pr]) > FCUT
    same = sp[rs] == sp[pr]
    nc = np.bincount(pr[keep & same], minlength=n).astype(float)
    nh = np.bincount(pr[keep & ~same], minlength=n).astype(float)
    full = tail >= LAG
    mc = np.zeros(n); mh = np.zeros(n)
    for j in range(NS):
        cj = full & (sp == j)
        mc[cj] = nc[cj].mean(); mh[cj] = nh[cj].mean()
    nc, nh, mc, mh = nc[full], nh[full], mc[full], mh[full]
    vx = max(float(np.sum(nc * (nc - 1.0)) / np.sum(mc * mc)) - 1.0, 0.02)
    vy = max(float(np.sum(nh * (nh - 1.0)) / np.sum(mh * mh)) - 1.0, 0.02)
    cr = (float(np.sum(nc * nh) / np.sum(mc * mh)) - 1.0) / math.sqrt(vx * vy)
    return (min(vx, 6.0), min(vy, 6.0)), min(max(cr, -0.97), 0.97)


def F_update(tail, sp, kc, kg, d):
    F = np.ones(tail.shape[0])
    for l in np.nonzero(tail < LAG)[0]:
        F[l] = kcdf(tail[l], kc[sp[l]], kg[sp[l]], d)
    return F


def estimate(data_dir, **kw):
    r = fit(data_dir, **kw)
    A = np.where(r["A"] < 1e-4, 0.0, r["A"])
    f = np.clip(r["f"], 0.0, 1.0)
    return {"response_matrix": [[float(v) for v in row] for row in A.round(6)],
            "response_fraction": [float(v) for v in f.round(6)],
            "salience_variance": [float(round(max(v, 0.0), 6)) for v in r["V"]],
            "salience_correlation": float(round(min(max(r["corr"], -1.0), 1.0), 6))}, r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out, _ = estimate(a.data_dir)
    with open(a.output, "w") as fh:
        json.dump(out, fh)
