"""Structurally independent correct comparator for hawk-alarm-silence (written separately from solution/estimate.py).

Same stated model, different inference:
  * the cause of a contact call or response is never sampled: the responses are handled by deterministic EM
    responsibilities on the marginal intensity lambda_k = Phi(t_k) (M(t_k) a_i(t_k) + sum_l A[i, j_l] g_j(t_k - t_l));
  * the flock level enters through its forward-backward posterior MEAN on a 41-point log grid (300-s steps, a
    sticky-jump HMM whose jump probability is capped by the stated correlation bound), not a sampled path;
  * the relays are a marginal self-excitation of the seet process (intensity M h(t) + sum over earlier seet calls of
    mu * r(lag), r a histogram on [0.2, 3] s), with no parent links;
  * only the seet label of each call in the shared band [6.8, 9.0] kHz is sampled, one call at a time, from its
    conditional given all other labels and the current parameters: the log-odds carry the two mark densities, the
    two intensities at t_k, the change of the silence for every later contact call and response up to the next seet
    call (sum of log psi changes minus the change of the integrated marginal intensity), and the change of the seet
    intensity of the later seet calls within 3 s;
  * psi is a non-decreasing step function on 20 bins of 45 s (closed-form rate ratio, then pool-adjacent-violators);
  * outer loop of 120 rounds (labels, then EM updates); the last 60 rounds are averaged; the shares are the averaged
    responsibilities and label probabilities. Start: every call at or above 8.5 kHz is a seet call. Seed 7.

usage: python3 independent.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

NS = 3
LATENCY, WIDTH = 0.3, 480.0
SPAN = 900.0
DAY = 86400.0
STEP = 300.0
TAU_MIN = 1200.0
CELL = 2.0
NBIN = 96
GRID = np.exp(np.linspace(-2.5, 2.5, 41))
PSI_BINS = np.linspace(0.0, 900.0, 21)
MARK_LO, MARK_W, MARK_N = 1.5, 0.1, 77
BAND_LO, REG_HI = 6.8, 9.0
RELAY_LO, RELAY_HI, RELAY_N = 0.2, 3.0, 7
ROUNDS, KEEP = 120, 60
START = 8.5


@njit(cache=False)
def g_pdf(d, c, g):
    x = d - LATENCY
    if x < 0.0 or x > WIDTH:
        return 0.0
    return (g / c) * (1.0 + x / c) ** (-(1.0 + g)) / (1.0 - (1.0 + WIDTH / c) ** (-g))


@njit(cache=False)
def g_cdf(d, c, g):
    x = d - LATENCY
    if x <= 0.0:
        return 0.0
    if x >= WIDTH:
        return 1.0
    return (1.0 - (1.0 + x / c) ** (-g)) / (1.0 - (1.0 + WIDTH / c) ** (-g))


@njit(cache=False)
def psi_of(u, logpsi):
    if u <= 0.0 or u >= SPAN:
        return 1.0
    b = int(u / (SPAN / logpsi.shape[0]))
    return np.exp(logpsi[min(b, logpsi.shape[0] - 1)])


@njit(cache=False)
def phi_calls(t, seet, logpsi):
    n = t.shape[0]
    out = np.ones(n)
    last = -1e18
    for k in range(n):
        out[k] = psi_of(t[k] - last, logpsi)
        if seet[k]:
            last = t[k]
    return out


@njit(cache=False)
def phi_cells(t, seet, logpsi, ncell):
    out = np.ones(ncell)
    last = -1e18
    k = 0
    n = t.shape[0]
    for c in range(ncell):
        x = (c + 0.5) * CELL
        while k < n and t[k] < x:
            if seet[k]:
                last = t[k]
            k += 1
        out[c] = psi_of(x - last, logpsi)
    return out


@njit(cache=False)
def excitation(t, sp, A, cs, gs):
    """Sum over earlier calls of A[i, j_l] g_j(t_k - t_l) for the responding species i = sp[k] (unsilenced)."""
    n = t.shape[0]
    out = np.zeros(n)
    p = 0
    for k in range(n):
        while t[k] - t[p] > LATENCY + WIDTH:
            p += 1
        s = 0.0
        for l in range(p, k):
            s += A[sp[k], sp[l]] * g_pdf(t[k] - t[l], cs[sp[l]], gs[sp[l]])
        out[k] = s
    return out


@njit(cache=False)
def resp_stats(t, sp, base, phi, A, cs, gs, seet, counts, lagw, lagv, nlag):
    """E-step for the contact calls and responses: responsibilities of every (earlier call, call) pair."""
    n = t.shape[0]
    p = 0
    resp = np.zeros(n)
    q = 0
    for k in range(n):
        while t[k] - t[p] > LATENCY + WIDTH:
            p += 1
        if seet[k]:
            continue
        i = sp[k]
        tot = base[k]
        for l in range(p, k):
            tot += A[i, sp[l]] * g_pdf(t[k] - t[l], cs[sp[l]], gs[sp[l]])
        for l in range(p, k):
            v = A[i, sp[l]] * g_pdf(t[k] - t[l], cs[sp[l]], gs[sp[l]]) / tot
            if v > 1e-6 and q < nlag:
                counts[i, sp[l]] += v
                lagw[q] = v
                lagv[q] = t[k] - t[l]
                lagv[nlag + q] = sp[l]
                q += 1
            resp[k] += v
    return resp, q


@njit(cache=False)
def cell_intensity(t, sp, A, cs, gs, ncell):
    width = int((LATENCY + WIDTH) / CELL) + 2
    tab = np.zeros((NS, width))
    for j in range(NS):
        tot = A[0, j] + A[1, j] + A[2, j]
        prev = 0.0
        for q in range(width):
            cur = g_cdf(min((q + 0.5) * CELL, LATENCY + WIDTH), cs[j], gs[j])
            tab[j, q] = tot * (cur - prev) / CELL
            prev = cur
    out = np.zeros(ncell)
    for l in range(t.shape[0]):
        c0 = int(t[l] / CELL)
        for q in range(width):
            if c0 + q >= ncell:
                break
            out[c0 + q] += tab[sp[l], q]
    return out


@njit(cache=False)
def label_sweep(t, sp, fbin, band, seet, logpsi, phi_c, phi_g, lam_c, lam_g, enc_k, mu, relay, Freg, Gs, wl, u, prob,
                ncell):
    """One pass over the band calls: sample each seet label from its conditional; phi_c / phi_g updated in place."""
    n = t.shape[0]
    rw = (RELAY_HI - RELAY_LO) / RELAY_N
    for k in range(n):
        if not band[k]:
            continue
        seet[k] = False
        last = -1e18
        m = k - 1
        while m >= 0 and t[k] - t[m] < SPAN:
            if seet[m]:
                last = t[m]
                break
            m -= 1
        nxt = t[k] + SPAN
        m = k + 1
        while m < n and t[m] - t[k] < SPAN:
            if seet[m] and t[m] > t[k]:
                nxt = t[m]
                break
            m += 1
        # silence on (t_k, nxt) under "k regular" (origin last) and "k seet" (origin t_k)
        dl = 0.0
        m = k + 1
        while m < n and t[m] < nxt:
            if not seet[m] and t[m] > t[k]:
                dl += np.log(psi_of(t[m] - t[k], logpsi)) - np.log(psi_of(t[m] - last, logpsi))
            m += 1
        c = int(t[k] / CELL)
        di = 0.0
        while c < ncell:
            x = (c + 0.5) * CELL
            if x >= nxt:
                break
            if x > t[k]:
                di += lam_g[c] * (psi_of(x - t[k], logpsi) - psi_of(x - last, logpsi))
            c += 1
        dl -= di * CELL
        # seet intensity at t_k (encounter + relays of earlier seet calls) and the relay terms k adds after it
        sint = enc_k[k]
        m = k - 1
        while m >= 0 and t[k] - t[m] <= RELAY_HI:
            d = t[k] - t[m]
            if seet[m] and d >= RELAY_LO:
                sint += mu * relay[min(int((d - RELAY_LO) / rw), RELAY_N - 1)] / rw
            m -= 1
        add = -mu
        m = k + 1
        while m < n and t[m] - t[k] <= RELAY_HI:
            d = t[m] - t[k]
            if seet[m] and d >= RELAY_LO:
                own = enc_k[m]
                mm = m - 1
                while mm >= 0 and t[m] - t[mm] <= RELAY_HI:
                    dd = t[m] - t[mm]
                    if seet[mm] and dd >= RELAY_LO and mm != k:
                        own += mu * relay[min(int((dd - RELAY_LO) / rw), RELAY_N - 1)] / rw
                    mm -= 1
                add += np.log((own + mu * relay[min(int((d - RELAY_LO) / rw), RELAY_N - 1)] / rw) / max(own, 1e-300))
            m += 1
        reg = lam_c[k] * psi_of(t[k] - last, logpsi) * (Freg[sp[k], fbin[k]] if t[k] >= 0.0 else 0.0)
        if reg <= 0.0:
            lo = 50.0
        else:
            lo = np.log(max(sint * wl[sp[k]] * Gs[fbin[k]], 1e-300)) - np.log(reg) + dl + add
        lo = min(max(lo, -50.0), 50.0)
        pk = 1.0 / (1.0 + np.exp(-lo))
        prob[k] = pk
        if u[k] < pk:
            seet[k] = True


@njit(cache=False)
def forward_backward(counts, expected, grid, stay, sd):
    """Posterior mean of the level per step (sticky jump HMM with redraws from the grid's log-normal prior)."""
    ns, nq = counts.shape[0], grid.shape[0]
    lg = np.log(grid)
    prior = np.exp(-0.5 * (lg / sd) ** 2)
    prior /= prior.sum()
    fw = np.zeros((ns, nq))
    em = np.zeros((ns, nq))
    for s in range(ns):
        top = -1e300
        for q in range(nq):
            em[s, q] = counts[s] * lg[q] - grid[q] * expected[s]
            top = max(top, em[s, q])
        for q in range(nq):
            em[s, q] = np.exp(em[s, q] - top)
    z = 0.0
    for q in range(nq):
        fw[0, q] = prior[q] * em[0, q]
        z += fw[0, q]
    for q in range(nq):
        fw[0, q] /= z
    for s in range(1, ns):
        z = 0.0
        for q in range(nq):
            fw[s, q] = (stay * fw[s - 1, q] + (1.0 - stay) * prior[q]) * em[s, q]
            z += fw[s, q]
        for q in range(nq):
            fw[s, q] /= z
    bw = np.ones(nq)
    mean = np.zeros(ns)
    m2 = 0.0
    nused = 0.0
    for s in range(ns - 1, -1, -1):
        z = 0.0
        acc = 0.0
        acc2 = 0.0
        for q in range(nq):
            w = fw[s, q] * bw[q]
            z += w
            acc += w * grid[q]
            acc2 += w * lg[q] * lg[q]
        mean[s] = acc / z
        if expected[s] > 0.0:
            m2 += acc2 / z
            nused += 1.0
        if s > 0:
            nb = np.zeros(nq)
            tot = 0.0
            for q in range(nq):
                tot += (1.0 - stay) * prior[q] * em[s, q] * bw[q]
            for q in range(nq):
                nb[q] = stay * em[s, q] * bw[q] + tot
            m = nb.max()
            for q in range(nq):
                bw[q] = nb[q] / m
    return mean, np.sqrt(m2 / max(nused, 1.0))


def pava(y, w):
    out = []
    for v, a in zip(y, w):
        out.append([v, a, 1])
        while len(out) > 1 and out[-2][0] > out[-1][0]:
            v2, a2, n2 = out.pop()
            v1, a1, n1 = out.pop()
            out.append([(v1 * a1 + v2 * a2) / max(a1 + a2, 1e-300), a1 + a2, n1 + n2])
    return np.concatenate([[v] * c for v, _, c in out])


def run(data_dir):
    rng = np.random.default_rng(7)
    ev = pd.read_csv(os.path.join(data_dir, "calls.csv")); rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0 = float(rec.start.iloc[0]); T = float(rec.end.iloc[0]) - t0
    t = ev.time.to_numpy(float) - t0; sp = ev.species.to_numpy(np.int64); x = ev.peak_khz.to_numpy(float)
    o = np.lexsort((sp, t)); t, sp, x = t[o], sp[o], x[o]
    n = len(t)
    nst = int(np.ceil(T / STEP)); per = int(round(STEP / CELL)); ncell = nst * per
    stp = np.minimum((t / STEP).astype(np.int64), nst - 1)
    tod = (((t + t0) % DAY) / DAY * NBIN).astype(np.int64) % NBIN
    stod = ((((np.arange(nst) + 0.5) * STEP + t0) % DAY) / DAY * NBIN).astype(np.int64) % NBIN
    cst = np.arange(ncell) // per
    fbin = np.clip(np.ceil((x - MARK_LO) / MARK_W - 1e-6).astype(np.int64) - 1, 0, MARK_N - 1)
    band = (x >= BAND_LO - 0.005) & (x <= REG_HI + 0.005)
    seet = (x > REG_HI + 0.005) | (band & (x >= START))
    lo_edges = MARK_LO + np.arange(MARK_N) * MARK_W
    reg_sup = lo_edges < REG_HI - 1e-9
    seet_sup = lo_edges + MARK_W > BAND_LO - 1e-9
    A = np.full((NS, NS), 0.1); cs = np.full(NS, 5.0); gs = np.full(NS, 0.75)
    nlab = np.bincount(sp, minlength=NS).astype(float)
    prof = np.repeat((1.5 * nlab / T)[:, None], NBIN, 1)
    hprof = np.full(NBIN, 1.0 / 3600.0)
    level = np.ones(nst)
    logpsi = np.full(len(PSI_BINS) - 1, np.log(0.2))
    mu, relay = 0.5, np.full(RELAY_N, 1.0 / RELAY_N)
    stay = np.exp(-STEP / 3000.0)
    lsd = 0.7
    nlag = 60 * n
    sumA = np.zeros((NS, NS)); sumF = np.zeros(NS); sumS = 0.0; kept = 0
    slot = np.bincount(stod, minlength=NBIN) * STEP
    rw = (RELAY_HI - RELAY_LO) / RELAY_N
    for rnd in range(ROUNDS):
        # mark laws, label probabilities and relay law from the current labels
        Freg = np.zeros((NS, MARK_N))
        for i in range(NS):
            h = (np.bincount(fbin[(sp == i) & ~seet], minlength=MARK_N) + 0.3) * reg_sup
            Freg[i] = h / h.sum() / MARK_W
        h = (np.bincount(fbin[seet], minlength=MARK_N) + 0.3) * seet_sup
        Gs = h / h.sum() / MARK_W
        wl = (np.bincount(sp[seet], minlength=NS) + 0.5) / (seet.sum() + 1.5)
        st = t[seet]
        # relays (marginal): expected relay share of each seet call -> mu, delay histogram
        dl = np.zeros(RELAY_N); tot_rel = 0.0
        enc_k = level[stp] * hprof[tod]
        sidx = np.nonzero(seet)[0]
        own_enc = enc_k[sidx]
        relay_resp = np.zeros(len(sidx))
        for a, k in enumerate(sidx):
            lo = np.searchsorted(st, t[k] - RELAY_HI, side="left")
            prev = np.arange(lo, a)
            d = t[k] - st[prev]
            ok = d >= RELAY_LO
            if ok.any():
                v = mu * relay[np.minimum(((d[ok] - RELAY_LO) / rw).astype(int), RELAY_N - 1)] / rw
                tot = own_enc[a] + v.sum()
                relay_resp[a] = v.sum() / tot
                np.add.at(dl, np.minimum(((d[ok] - RELAY_LO) / rw).astype(int), RELAY_N - 1), v / tot)
        mu = (relay_resp.sum() + 1.0) / (len(sidx) + 2.0)
        relay = (dl + 0.5) / (dl.sum() + 0.5 * RELAY_N)
        # silence factors and the EM step for responses / profiles / level
        phi_c = phi_calls(t, seet, logpsi)
        phi_g = phi_cells(t, seet, logpsi, ncell)
        base = level[stp] * prof[sp, tod]
        counts = np.zeros((NS, NS)); lagw = np.zeros(nlag); lagv = np.zeros(2 * nlag)
        resp, q = resp_stats(t, sp, base, phi_c, A, cs, gs, seet, counts, lagw, lagv, nlag)
        spont_w = np.where(seet, 0.0, 1.0 - resp)
        expo_step = phi_g.reshape(nst, per).sum(1) * CELL
        num = np.zeros((NS, NBIN)); np.add.at(num, (sp, tod), spont_w)
        den = np.bincount(stod, weights=level * expo_step, minlength=NBIN)
        prof = np.maximum(num / np.maximum(den, 1e-12)[None, :], 1e-12)
        enc_w = seet.astype(float)
        enc_w[sidx] = 1.0 - relay_resp
        hprof = (np.bincount(tod, weights=enc_w, minlength=NBIN) + 0.01) / np.maximum(
            np.bincount(stod, weights=level * STEP, minlength=NBIN), 1e-9)
        cnt = np.bincount(stp, weights=spont_w + enc_w, minlength=nst)
        exp_step = prof[:, stod].sum(0) * expo_step + hprof[stod] * STEP
        level, lsd = forward_backward(cnt, exp_step, GRID, stay, lsd)
        # EM update of the prior log-sd, capped at sqrt(ln 2): SD at most the mean (stated bound, log-normal case)
        lsd = min(max(lsd, 0.2), np.sqrt(np.log(2.0)))
        # stickiness from the level path's autocorrelation, capped by the stated bound
        lv = np.log(level); lv -= lv.mean()
        a1 = float(np.sum(lv[1:] * lv[:-1]) / max(np.sum(lv * lv), 1e-12))
        stay = min(max(a1, np.exp(-STEP / TAU_MIN)), 0.9995)
        # kernel and A with the silenced exposure (Phi at lag-bin midpoints)
        edges = np.r_[0.0, np.geomspace(0.25, WIDTH, 30)]
        mids = LATENCY + 0.5 * (edges[1:] + edges[:-1])
        W = np.zeros((NS, len(mids)))
        for b, md in enumerate(mids):
            xx = t + md
            kk = np.searchsorted(st, xx, side="left") - 1
            since = np.where(kk >= 0, xx - st[np.maximum(kk, 0)], SPAN)
            idx = np.clip((since / (SPAN / len(logpsi))).astype(int), 0, len(logpsi) - 1)
            ph = np.where(since < SPAN, np.exp(logpsi[idx]), 1.0)
            ok = xx < T
            W[:, b] = np.bincount(sp[ok], weights=ph[ok], minlength=NS)
        lw, ll, lj = lagw[:q], lagv[:q], lagv[nlag:nlag + q].astype(int)
        for j in range(NS):
            m = lj == j
            if m.sum() < 5:
                continue

            def nll(z, ww=lw[m], dd=ll[m] - LATENCY, Wj=W[j]):
                c, g = np.exp(z)
                norm = 1.0 - (1.0 + WIDTH / c) ** (-g)
                lp = np.sum(ww * np.log(np.maximum((g / c) * (1.0 + dd / c) ** (-(1.0 + g)) / norm, 1e-300)))
                cdf = (1.0 - (1.0 + edges / c) ** (-g)) / norm
                return -(lp - ww.sum() * np.log(max(float(np.sum(Wj * np.diff(cdf))), 1e-300)))
            r = minimize(nll, np.log([cs[j], gs[j]]), method="L-BFGS-B",
                         bounds=[(np.log(2.0), np.log(15.0)), (np.log(0.5), np.log(1.0))], options={"maxiter": 30})
            cs[j], gs[j] = np.exp(r.x)
        mass = np.array([np.sum(W[j] * np.diff((1.0 - (1.0 + edges / cs[j]) ** (-gs[j])) /
                                               (1.0 - (1.0 + WIDTH / cs[j]) ** (-gs[j])))) for j in range(NS)])
        A = counts / np.maximum(mass[None, :], 1e-12)
        # psi: rate ratio per bin given the unsilenced marginal intensity
        lam_g = cell_intensity(t, sp, A, cs, gs, ncell) + level[cst] * prof[:, stod[cst]].sum(0)
        xc = (np.arange(ncell) + 0.5) * CELL
        kk = np.searchsorted(st, xc, side="left") - 1
        since = np.where(kk >= 0, xc - st[np.maximum(kk, 0)], SPAN)
        inside = since < SPAN
        bins = np.clip((since[inside] / (SPAN / len(logpsi))).astype(int), 0, len(logpsi) - 1)
        expv = np.bincount(bins, weights=lam_g[inside], minlength=len(logpsi)) * CELL
        kc = np.searchsorted(st, t, side="left") - 1
        sc = np.where(kc >= 0, t - st[np.maximum(kc, 0)], SPAN)
        hit = (sc > 0) & (sc < SPAN) & ~seet
        obs = np.bincount(np.clip((sc[hit] / (SPAN / len(logpsi))).astype(int), 0, len(logpsi) - 1),
                          minlength=len(logpsi)).astype(float)
        psi = np.minimum(pava(np.minimum((obs + 0.5) / (expv + 0.5), 1.0), expv + 1e-9), 1.0)
        logpsi = np.log(np.maximum(psi, 1e-3))
        # labels
        lam_c = level[stp] * prof[sp, tod] + excitation(t, sp, A, cs, gs)
        enc_k = level[stp] * hprof[tod]
        prob = seet.astype(float).copy()
        label_sweep(t, sp, fbin, band, seet, logpsi, phi_c, phi_g, lam_c, lam_g, enc_k, mu, relay, Freg, Gs, wl,
                    rng.random(n), prob, ncell)
        if rnd >= ROUNDS - KEEP:
            sumA += A
            sumF += np.bincount(sp, weights=np.where(seet, 0.0, resp), minlength=NS) / nlab
            sumS += float(prob.mean())
            kept += 1
    A = sumA / kept
    A = np.where(A < 1e-4, 0.0, A)
    return {"response_matrix": A.round(6).tolist(), "response_fraction": np.clip(sumF / kept, 0, 1).round(6).tolist(),
            "alarm_share": round(float(np.clip(sumS / kept, 0, 1)), 6)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(run(a.data_dir), fh, indent=1)
