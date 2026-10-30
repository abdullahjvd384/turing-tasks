"""Second correct alternative (graded by the real verifier as the control `full_imputation`; see the
README's Controls table): the complete-data likelihood WITHOUT the reference's outage approximation.

The reference imputes the alarms suppressed by the re-annunciation lockouts but not the alarms that
occur during historian outages: it drops the outage intervals from every compensator, so the children
of outage alarms are read as background or credited to another parent. This variant treats the outage
alarms as latent events too. Every outage is cut into 30-s pieces and every piece carries one latent
window per type (its own anchor, never an event); each window's content is re-drawn by the same
independence Metropolis-Hastings move as a lockout window (Ogata-thinning proposal from the type's
conditional intensity given every other alarm, recorded or imputed). With the outages imputed, the
complete-data region is the whole of every shift, so the compensators and the level's exposure run
over the shifts, and the acceptance ratio's compensator term integrates over the shifts as well.
The level model, the kernel and profile M-steps and the lockout imputation are the reference's
(imported from ../estimate.py); the stochastic-EM run uses its own seed.

usage: python full_imputation_variant.py <dataset_dir> <out.json>
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as O              # noqa: E402  the reference

D, L_CUT, DT, CAP = O.D, O.L_CUT, O.DT, O.CAP
PIECE = 30.0                      # length of the latent outage windows (s)


def augment(dat):
    """Recorded alarms plus one pseudo-anchor per type and 30-s outage piece, sorted by time; `real`
    marks the recorded alarms. Window k is (ta[k], wb[k]) of type ca[k]."""
    t, c, wb, sess = dat["t"], dat["c"], dat["wb"], dat["sess"]
    pa, pb, pc = [], [], []
    for s, (a0, b0) in enumerate(zip(dat["opens"], dat["closes"])):
        cur = a0
        for a, b in dat["win"][dat["win_sess"] == s]:
            x = cur
            while x < a - 1e-9:                        # the gap (cur, a) is an outage
                y = min(x + PIECE, a)
                for i in range(D):
                    pa.append(x); pb.append(y); pc.append(i)
                x = y
            cur = b
        x = cur
        while x < b0 - 1e-9:
            y = min(x + PIECE, b0)
            for i in range(D):
                pa.append(x); pb.append(y); pc.append(i)
            x = y
    pa = np.asarray(pa, float); pb = np.asarray(pb, float); pc = np.asarray(pc, np.int64)
    ta = np.concatenate([t, pa]); ca = np.concatenate([c, pc]); wba = np.concatenate([wb, pb])
    real = np.concatenate([np.ones(len(t), np.int64), np.zeros(len(pa), np.int64)])
    order = np.lexsort((1 - real, ca, ta))
    ta, ca, wba, real = ta[order], ca[order], wba[order], real[order]
    sa = np.searchsorted(dat["opens"], ta, side="right") - 1
    return ta, ca, sa.astype(np.int64), wba, real


@njit(cache=False)
def _exc(x, i, kex, tr, cr, real, imp, nimp, A, cpar, gpar, wmax):
    """Excitation of type i at x from every alarm strictly before x (recorded or imputed), leaving out
    the imputed content of window kex; pseudo-anchors are not events."""
    lo = np.searchsorted(tr, x - L_CUT - wmax)
    hi = np.searchsorted(tr, x)
    v = 0.0
    for l in range(lo, hi):
        j = cr[l]
        if real[l] == 1:
            d = x - tr[l]
            if d > 0.0 and d <= L_CUT:
                v += A[i, j] * O.gdens(d, cpar[j], gpar[j])
        if l != kex:
            for m in range(nimp[l]):
                d = x - imp[l, m]
                if d > 0.0 and d <= L_CUT:
                    v += A[i, j] * O.gdens(d, cpar[j], gpar[j])
    return v


@njit(cache=False, parallel=True)
def gibbs_windows(tr, cr, sr, wb, real, imp, nimp, A, cpar, gpar, phi, Lpath, opens, nst, Lsh, wa, wz, wmax, seed):
    """The reference's window sweep (estimate.gibbs_windows) over lockout AND outage windows. Changes:
    pseudo-anchors are skipped as events, and the compensator term runs over the complete-data region
    (wa, wz) = the shifts."""
    N = tr.shape[0]
    colsum = np.zeros(D)
    for j in range(D):
        colsum[j] = A[:, j].sum()
    S = opens.shape[0]
    kb = np.searchsorted(sr, np.arange(S + 1))
    accs = np.zeros(S); trys = np.zeros(S)
    e_rec = np.zeros(N); e_imp = np.zeros((N, CAP))
    for sh in prange(S):
        np.random.seed(seed + 7919 * sh)
        newp = np.zeros(CAP); oth = np.zeros(1024)
        nacc = 0; ntry = 0
        for l in range(kb[sh], kb[sh + 1]):
            if real[l] == 1:
                e_rec[l] = _exc(tr[l], cr[l], -1, tr, cr, real, imp, nimp, A, cpar, gpar, wmax)
            for m in range(nimp[l]):
                e_imp[l, m] = _exc(imp[l, m], cr[l], -1, tr, cr, real, imp, nimp, A, cpar, gpar, wmax)
        for k in range(kb[sh], kb[sh + 1]):
            a = tr[k]; b = wb[k]
            if b - a <= 1e-9:
                continue
            j = cr[k]; s = sr[k]; o = opens[s]
            cc = cpar[j]; gg = gpar[j]
            no = 0
            l0 = np.searchsorted(tr, a, side="right"); l1 = np.searchsorted(tr, b)
            for l in range(l0, l1):
                if real[l] == 1 and no < 1024:
                    oth[no] = tr[l]; no += 1
            w0 = np.searchsorted(tr, a - wmax); w1 = np.searchsorted(tr, b)
            for k2 in range(w0, w1):
                if k2 == k:
                    continue
                for m in range(nimp[k2]):
                    x = imp[k2, m]
                    if x > a and x < b and no < 1024:
                        oth[no] = x; no += 1
            oth[:no] = np.sort(oth[:no])
            bgmax = 0.0
            x = a
            while x < b:
                bgmax = max(bgmax, O._bgv(x + 1e-7, j, s, opens, Lpath, phi, nst, Lsh))
                x = o + (np.floor((x - o) / DT) + 1.0) * DT
            nn = 0; x = a; io = 0; ok = True; steps = 0
            while True:
                xe = x + 1e-9
                B = bgmax + _exc(xe, j, k, tr, cr, real, imp, nimp, A, cpar, gpar, wmax) + O._contrib(xe, j, j, newp, nn, A, cpar, gpar)
                steps += 1
                if not (B > 0.0 and B < 1e12) or steps > 20000:
                    ok = False
                    break
                xp = x + np.random.exponential(1.0 / B)
                while io < no and oth[io] <= x:
                    io += 1
                if io < no and oth[io] < xp and oth[io] < b:
                    x = oth[io]
                    continue
                if xp >= b:
                    break
                lam = (O._bgv(xp, j, s, opens, Lpath, phi, nst, Lsh) + _exc(xp, j, k, tr, cr, real, imp, nimp, A, cpar, gpar, wmax)
                       + O._contrib(xp, j, j, newp, nn, A, cpar, gpar))
                if np.random.random() * B < lam:
                    if nn >= CAP:
                        ok = False
                        break
                    newp[nn] = xp; nn += 1
                x = xp
            u = np.random.random()
            if not ok:
                continue
            no_ = nimp[k]
            if nn == 0 and no_ == 0:
                continue
            old = imp[k]
            ntry += 1
            dl = 0.0
            h1 = np.searchsorted(tr, b + L_CUT, side="right")
            for l in range(l0, h1):
                if real[l] == 0:
                    continue
                i = cr[l]; xt = tr[l]
                co = O._contrib(xt, i, j, old, no_, A, cpar, gpar); cn = O._contrib(xt, i, j, newp, nn, A, cpar, gpar)
                if co == 0.0 and cn == 0.0:
                    continue
                base = O._bgv(xt, i, sr[l], opens, Lpath, phi, nst, Lsh) + e_rec[l] - co
                dl += np.log(max(base + cn, 1e-300)) - np.log(max(base + co, 1e-300))
            for k2 in range(w0, h1):
                if k2 == k:
                    continue
                i = cr[k2]
                for m in range(nimp[k2]):
                    xt = imp[k2, m]
                    if xt <= a:
                        continue
                    co = O._contrib(xt, i, j, old, no_, A, cpar, gpar); cn = O._contrib(xt, i, j, newp, nn, A, cpar, gpar)
                    if co == 0.0 and cn == 0.0:
                        continue
                    base = O._bgv(xt, i, sr[k2], opens, Lpath, phi, nst, Lsh) + e_imp[k2, m] - co
                    dl += np.log(max(base + cn, 1e-300)) - np.log(max(base + co, 1e-300))
            for m in range(nn):
                p = newp[m]
                dl -= colsum[j] * O._mass_after(p, wa, wz, cc, gg) - A[j, j] * O.gcdf(b - p, cc, gg)
            for m in range(no_):
                p = old[m]
                dl += colsum[j] * O._mass_after(p, wa, wz, cc, gg) - A[j, j] * O.gcdf(b - p, cc, gg)
            if np.log(max(u, 1e-300)) < dl:
                nacc += 1
                for l in range(l0, h1):
                    if real[l] == 1:
                        i = cr[l]; xt = tr[l]
                        e_rec[l] += O._contrib(xt, i, j, newp, nn, A, cpar, gpar) - O._contrib(xt, i, j, old, no_, A, cpar, gpar)
                for k2 in range(w0, h1):
                    if k2 == k:
                        continue
                    i = cr[k2]
                    for m in range(nimp[k2]):
                        xt = imp[k2, m]
                        if xt > a:
                            e_imp[k2, m] += (O._contrib(xt, i, j, newp, nn, A, cpar, gpar)
                                             - O._contrib(xt, i, j, old, no_, A, cpar, gpar))
                for m in range(nn):
                    imp[k, m] = newp[m]
                nimp[k] = nn
                for m in range(nn):
                    e_imp[k, m] = (_exc(newp[m], j, k, tr, cr, real, imp, nimp, A, cpar, gpar, wmax)
                                   + O._contrib(newp[m], j, j, newp, nn, A, cpar, gpar))
        accs[sh] = nacc; trys[sh] = ntry
    return accs.sum() / max(trys.sum(), 1.0)


def complete_data(ta, ca, real, imp, nimp):
    """Recorded alarms plus every imputed alarm (lockout and outage windows), sorted, with a recorded flag."""
    mask = np.arange(imp.shape[1])[None, :] < nimp[:, None]
    ti = imp[mask]; ci = np.repeat(ca, nimp)
    rec = real == 1
    t = np.concatenate([ta[rec], ti]); c = np.concatenate([ca[rec], ci]).astype(np.int64)
    isrec = np.concatenate([np.ones(int(rec.sum()), bool), np.zeros(len(ti), bool)])
    order = np.lexsort((c, t))
    return t[order], c[order], isrec[order]


def estimate(data_dir, seed=20261030, warm=O.WARM, burn=O.BURN, avg=O.AVG, inner=O.INNER, verbose=False):
    dat = O.load(data_dir)
    st_mask = O.Static(dat, mask_lockouts=True)          # warm-up: the reference's masked likelihood
    full = dict(dat)                                      # complete-data region: the whole of every shift
    full["win"] = np.stack([dat["opens"], dat["closes"]], axis=1)
    full["win_sess"] = np.arange(len(dat["opens"]), dtype=np.int64)
    st_full = O.Static(full, mask_lockouts=False)
    ta, ca, sa, wba, real = augment(dat)
    wmax = float(np.max(wba - ta))
    level = O.LevelHMM()
    rng = np.random.default_rng(seed)
    imp = np.zeros((len(ta), CAP)); nimp = np.zeros(len(ta), np.int64)
    n_rec = np.bincount(dat["c"], minlength=D).astype(float)
    A = np.full((D, D), 0.05); cpar = np.full(D, 8.0); gpar = np.full(D, 0.6)
    st = st_mask
    phi = np.repeat((0.5 * n_rec / st.expo.sum(axis=1))[:, None], O.KB, 1)
    accA = np.zeros((D, D)); accR = np.zeros(D); nacc = 0
    total = warm + burn + avg
    t0 = time.time()
    for it in range(total):
        if it == warm:
            st = st_full
        t, c, isrec = complete_data(ta, ca, real, imp, nimp)
        for _ in range(inner if it < warm + burn else 1):
            A, cpar, gpar, phi, r, path, ll = O.em_update(t, c, st, A, cpar, gpar, phi, level, rng)
        if it >= warm + burn:
            accA += A; accR += np.bincount(c[isrec], weights=r[isrec], minlength=D); nacc += 1
        if warm - 1 <= it < total - 1:
            ar = gibbs_windows(ta, ca, sa, wba, real, imp, nimp, A, cpar, gpar, phi, path, st.opens, st.nst, st.L,
                               st_full.win[:, 0].copy(), st_full.win[:, 1].copy(), wmax, int(rng.integers(1, 2**31 - 1)))
            if verbose:
                n_out = int(nimp[real == 0].sum()); n_lock = int(nimp[real == 1].sum())
                print(it, round(ll, 2), np.round(A, 3).tolist(), np.round(cpar[0], 2), np.round(gpar[0], 2),
                      level.describe(), round(ar, 3), "lockout", n_lock, "outage", n_out, round(time.time() - t0), flush=True)
    A = accA / nacc
    f = 1.0 - accR / nacc / np.maximum(n_rec, 1.0)
    A = np.where(A < 1e-4, 0.0, A)
    return {"branching_matrix": A.round(6).tolist(), "endogenous_fraction": np.clip(f, 0, 1).round(6).tolist()}


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(estimate(sys.argv[1], verbose="-v" in sys.argv)))
