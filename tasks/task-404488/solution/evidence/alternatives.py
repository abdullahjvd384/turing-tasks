"""Two correct alternatives to the reference (run LIVE in the verifier, never replayed).

Both use the reference's exact role conditional (ref_core.py, a byte-identical copy of solution/estimate.py: the
three roles, decision-level liveness, the survival / compensator / evoked-rate changes of a role move, the Janossy
burst factors) and differ from it in everything else:

Both keep the stated structures (level L_i = C D_i, a common factor times a pair factor; recognition flags with
eps and delta fitted from the flag counts) and change how each piece is modelled or estimated:

  alt_a  level: each factor a free 8-state Markov-modulated rate (state values and an 8 x 8 transition matrix with a
         persistence pseudo-count, from the counts of the sampled path, the probability of leaving a state capped
         at the stated correlation bound, 60/1200 per 60-s step; one law for the three pair factors);
         daily profile on 24 hourly bins; leg delays on 16 bins; eps, delta as posterior means under Beta(1, 1);
         M-step for B and the kernels from ONE SAMPLED PARENT per evoked primary (not responsibilities);
         fractions COUNTED from the sampled roles; 360 sweeps, seed 11.
  alt_b  level: each factor a pure change-point (Markov-jump) path on a 61-point log grid, with no drift: at each
         60-s step it keeps its value or, with a learned probability capped at the stated correlation bound
         (60/1200 per step), jumps to a fresh value drawn from a learned NONPARAMETRIC law on the grid (the
         occupancy histogram of the sampled paths, not a log-normal); eps, delta as posterior modes under
         Beta(2, 6) / Beta(1.5, 12) priors; daily profile on 48 half-hour bins,
         circularly smoothed; burst sizes capped at the stated 12 further trades; kernel M-step restarted from a
         4 x 4 (c, gamma) grid every 40 sweeps; 420 sweeps, seed 23.

usage: python alternatives.py a|b --data-dir DIR --output FILE; in the verifier (run_controls.py) the estimator
directory holds estimate.py (a wrapper calling alternatives.main("a" | "b")), alternatives.py and ref_core.py.
"""
import argparse
import json
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_core as R  # noqa: E402

D = R.D
QB = 61                       # alt_b: points of the log-level grid (log level in [-3, 3])
SETTINGS = {"a": dict(HB=16, NMAX=15, sweeps=360, seed=11), "b": dict(HB=8, NMAX=12, sweeps=420, seed=23)}


def configure(which):
    """Must run before the first call of any compiled kernel (numba freezes module globals at compilation)."""
    s = SETTINGS[which]
    R.HB = s["HB"]; R.NMAX = s["NMAX"]


@njit(cache=False)
def ffbs_states(cnt, expo, vals, K, pi0, u, idx, trans):
    """FFBS for a finite-state level with transition matrix K (one instrument). Adds sampled transition counts."""
    nst = cnt.shape[0]
    S = vals.size
    lv = np.log(vals)
    al = np.empty((nst, S))
    for s in range(nst):
        mx = -1e300
        for g in range(S):
            v = cnt[s] * lv[g] - vals[g] * expo[s]
            al[s, g] = v
            if v > mx:
                mx = v
        for g in range(S):
            al[s, g] = np.exp(al[s, g] - mx)
    tot = 0.0
    for g in range(S):
        al[0, g] *= pi0[g]; tot += al[0, g]
    for g in range(S):
        al[0, g] /= tot
    tmp = np.zeros(S)
    for s in range(1, nst):
        for h in range(S):
            v = 0.0
            for g in range(S):
                v += al[s - 1, g] * K[g, h]
            tmp[h] = v
        tot = 0.0
        for h in range(S):
            al[s, h] *= tmp[h]; tot += al[s, h]
        for h in range(S):
            al[s, h] /= tot
    x = u[nst - 1]; acc = 0.0; cur = S - 1
    for g in range(S):
        acc += al[nst - 1, g]
        if x <= acc:
            cur = g; break
    idx[nst - 1] = cur
    w = np.zeros(S)
    for s in range(nst - 2, -1, -1):
        tot = 0.0
        for g in range(S):
            w[g] = al[s, g] * K[g, cur]; tot += w[g]
        x = u[s] * tot; acc = 0.0; nxt = S - 1
        for g in range(S):
            acc += w[g]
            if x <= acc:
                nxt = g; break
        trans[nxt, cur] += 1.0
        cur = nxt
        idx[s] = cur


@njit(cache=False)
def sample_parents(t, c, ptr, src, S, role, B, cpar, gpar, u, Ncnt, lags, pj):
    """One sampled parent per evoked primary (live trades, weights B g). Returns the number of (lag, j) pairs."""
    m2 = 0
    for k in range(t.shape[0]):
        if role[k] != 1:
            continue
        i = c[k]
        tot = 0.0
        for m in range(ptr[k], ptr[k + 1]):
            y = src[m]
            if S[y] >= t[k]:
                tot += B[i, c[y]] * R.kdens(t[k] - t[y], cpar[c[y]], gpar[c[y]])
        if tot <= 0.0:
            continue
        x = u[k] * tot; acc = 0.0
        for m in range(ptr[k], ptr[k + 1]):
            y = src[m]
            if S[y] >= t[k]:
                acc += B[i, c[y]] * R.kdens(t[k] - t[y], cpar[c[y]], gpar[c[y]])
                if x <= acc:
                    Ncnt[i, c[y]] += 1.0
                    lags[m2] = t[k] - t[y]; pj[m2] = c[y]; m2 += 1
                    break
    return m2


def fit(data_dir, which):
    st = SETTINGS[which]
    rng = np.random.default_rng(st["seed"])
    HB, NMAX = R.HB, R.NMAX
    tr = pd.read_csv(os.path.join(data_dir, "trades.csv"))
    rec = pd.read_csv(os.path.join(data_dir, "record.csv"))
    t0, t1 = float(rec["start"].iloc[0]), float(rec["end"].iloc[0])
    t = tr["time"].to_numpy(float) - t0
    c = tr["instrument"].to_numpy(np.int64)
    o = np.lexsort((c, t)); t, c = t[o], c[o]
    N = t.size; T = t1 - t0
    ptr, src = R.build_pairs(t)
    prv, nxt = R.same_inst_links(c)
    DT = R.DT
    nst = int(np.ceil(T / DT))
    step = np.minimum((t / DT).astype(np.int64), nst - 1)
    NHB = 24 if which == "a" else 48
    hb_of = lambda x: ((((x + t0) % R.DAY) / (R.DAY / NHB)).astype(np.int64)) % NHB
    hour = hb_of(t)
    shour = hb_of((np.arange(nst) + 0.5) * DT)
    slen = np.minimum(DT, T - np.arange(nst) * DT)
    n_i = np.bincount(c, minlength=D).astype(float)
    role = np.zeros(N, np.int64); lead = np.full(N, -1, np.int64); nleg = np.zeros(N, np.int64)
    dec = np.arange(N, dtype=np.int64)
    S = np.zeros(N); lam = np.zeros(N); pendo = np.zeros(N)
    B = np.full((D, D), 0.1); cpar = np.full(D, 8.0); gpar = np.full(D, 0.65)
    pn = np.r_[0.75, np.full(NMAX, 0.25 / NMAX)]
    mix = np.full((D, D), 1.0 / D); hb = np.full(HB, 1.0 / HB)
    phi = np.repeat((0.5 * n_i / T)[:, None], NHB, 1)
    hw = 2.0 / HB
    Rf = np.ones(N, np.int64)
    eps, delta = 0.15, 0.05
    if which == "a":
        S8 = 8
        comp = {}
        for key, npath in (("C", 1), ("D", D)):
            K = np.full((S8, S8), 0.02 / (S8 - 1)); np.fill_diagonal(K, 0.98)
            comp[key] = dict(vals=np.exp(np.linspace(-1.5, 1.5, S8) * (0.7 if key == "C" else 0.5)), K=K,
                             pi0=np.full(S8, 1.0 / S8), idx=np.zeros((npath, nst), np.int64))
        level = lambda i: comp["C"]["vals"][comp["C"]["idx"][0]] * comp["D"]["vals"][comp["D"]["idx"][i]]
    else:
        Lqb = np.exp(np.linspace(-3.0, 3.0, QB))
        comp = {}
        for key, npath in (("C", 1), ("D", D)):
            pr = np.exp(-0.5 * (np.log(Lqb) / 0.5) ** 2)
            comp[key] = dict(pri=pr / pr.sum(), pj=DT / 2400.0, path=np.full((npath, nst), QB // 2, np.int64))
        level = lambda i: Lqb[comp["C"]["path"][0]] * Lqb[comp["D"]["path"][i]]
    R.recompute_S(t, Rf, nxt, R.MODE_FULL, S)
    sweeps = st["sweeps"]; burn = sweeps // 2
    acc = dict(A=np.zeros((D, D)), f=np.zeros(D), q=np.zeros(D), n=0)
    maxp = ptr[-1]
    lags = np.zeros(maxp); wts = np.zeros(maxp); pjj = np.zeros(maxp, np.int64)
    for sw in range(sweeps):
        exo = role == 0
        cnt = np.vstack([np.bincount(step[exo & (c == i)], minlength=nst).astype(float) for i in range(D)])
        base = np.vstack([phi[i, shour] * slen for i in range(D)])
        for key in ("D", "C"):                        # pair factors given the common one, then the common factor
            cm = comp[key]
            if which == "a":
                other = (comp["C"]["vals"][comp["C"]["idx"][0]][None, :] if key == "D"
                         else comp["D"]["vals"][comp["D"]["idx"]])
            else:
                other = Lqb[comp["C"]["path"][0]][None, :] if key == "D" else Lqb[comp["D"]["path"]]
            if key == "D":
                cs, es = cnt, base * other
            else:
                cs, es = cnt.sum(0, keepdims=True), (base * other).sum(0, keepdims=True)
            if which == "a":
                trans = np.zeros((S8, S8)); num = np.zeros(S8); den = np.zeros(S8)
                for r in range(cs.shape[0]):
                    ffbs_states(cs[r], es[r], cm["vals"], cm["K"], cm["pi0"], rng.uniform(size=nst), cm["idx"][r],
                                trans)
                    np.add.at(num, cm["idx"][r], cs[r]); np.add.at(den, cm["idx"][r], es[r])
                vals = (num + 0.5) / (den + 0.5)
                occ = np.bincount(cm["idx"].ravel(), minlength=S8).astype(float)
                vals = vals / max(np.sum(vals * occ) / occ.sum(), 1e-12)
                K = trans + np.diag(np.full(S8, 20.0)) + 0.05
                K = K / K.sum(1, keepdims=True)
                off = 1.0 - np.diag(K)                # stated correlation bound: leave a state w.p. <= 60/1200 per step
                sc = np.where(off > DT / 1200.0, (DT / 1200.0) / np.maximum(off, 1e-12), 1.0)
                K = K * sc[:, None]
                np.fill_diagonal(K, 0.0); K[np.diag_indices(S8)] = 1.0 - K.sum(1)
                o_ = np.argsort(vals)
                remap = np.empty(S8, np.int64); remap[o_] = np.arange(S8)
                cm["vals"] = vals[o_]; cm["K"] = K[np.ix_(o_, o_)]; cm["idx"] = remap[cm["idx"]]
                pi0 = np.maximum(occ[o_], 0.5); cm["pi0"] = pi0 / pi0.sum()
            else:
                jumps = 0.0
                for r in range(cs.shape[0]):
                    jumps += R.ffbs_level(cs[r], es[r], Lqb, cm["pri"], cm["pj"], 0.0, rng.uniform(size=(nst, 2)),
                                          cm["path"][r])[0]
                cm["pj"] = float(np.clip(jumps / (cs.shape[0] * (nst - 1)), 1e-6, DT / 1200.0))
                occ = np.bincount(cm["path"].ravel(), minlength=QB).astype(float) + 0.5
                occ = 0.25 * np.r_[occ[0], occ[:-1]] + 0.5 * occ + 0.25 * np.r_[occ[1:], occ[-1]]
                cm["pri"] = occ / occ.sum()
        mu = np.empty(N)
        for i in range(D):
            sel = c == i
            mu[sel] = level(i)[step[sel]] * phi[i, hour[sel]]
        R.recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam)
        le = np.array([np.log(eps), np.log1p(-eps), np.log1p(-delta), np.log(delta)])
        R.gibbs_sweep(t, c, T, ptr, src, prv, nxt, R.MODE_FULL, role, lead, nleg, dec, Rf, S, lam,
                      mu, B, cpar, gpar, pn, mix, hb, le, rng.uniform(size=N), pendo, -1, np.zeros((256, 5)))
        R.recompute_S(t, Rf, nxt, R.MODE_FULL, S)
        R.recompute_lam(t, c, ptr, src, S, B, cpar, gpar, lam)
        hasp = prv >= 0
        same = hasp & (dec == dec[np.maximum(prv, 0)]); diff = hasp & ~same
        ns1, nd0 = Rf[same].sum(), (1 - Rf[diff]).sum()
        if which == "a":
            eps = (ns1 + 1.0) / (same.sum() + 2.0); delta = (nd0 + 1.0) / (diff.sum() + 2.0)
        else:
            eps = (ns1 + 1.0) / (same.sum() + 6.0); delta = (nd0 + 0.5) / (diff.sum() + 11.5)
        eps = float(np.clip(eps, 1e-4, R.EPS_MAX)); delta = float(np.clip(delta, 1e-4, R.DELTA_MAX))
        exo = role == 0
        num = np.zeros((D, NHB)); np.add.at(num, (c[exo], hour[exo]), 1.0)
        den = np.zeros((D, NHB))
        for i in range(D):
            np.add.at(den[i], shour, level(i) * slen)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        if which == "b":
            phi = 0.25 * np.roll(phi, 1, 1) + 0.5 * phi + 0.25 * np.roll(phi, -1, 1)
        Ncnt = np.zeros((D, D))
        if which == "a":
            m2 = sample_parents(t, c, ptr, src, S, role, B, cpar, gpar, rng.uniform(size=N), Ncnt, lags, pjj)
            wts[:m2] = 1.0
        else:
            m2 = R.responsibilities(t, c, ptr, src, S, role, lam, B, cpar, gpar, Ncnt, lags, wts, pjj)
        Sc = np.minimum(S, T)
        for j in range(D):
            sel = pjj[:m2] == j
            if wts[:m2][sel].sum() < 5:
                continue
            sj = c == j
            args = (lags[:m2][sel], wts[:m2][sel], t[sj], Sc[sj])
            starts = [np.log([cpar[j], gpar[j]])]
            if which == "b" and sw % 40 == 0:
                starts += [np.log([cc, gg]) for cc in (3.0, 6.0, 11.0, 17.0) for gg in (0.45, 0.6, 0.75, 0.85)]
            best = None
            for x0 in starts:
                res = minimize(R.kernel_negll, x0, args=args, method="L-BFGS-B",
                               bounds=[(np.log(R.C_LO), np.log(R.C_HI)), (np.log(R.G_LO), np.log(R.G_HI))],
                               options={"maxiter": 20})
                if best is None or res.fun < best.fun:
                    best = res
            cpar[j], gpar[j] = np.exp(best.x)
        expo = np.array([R.sum_cdf(t[c == j], Sc[c == j], cpar[j], gpar[j]) for j in range(D)])
        B = Ncnt / np.maximum(expo[None, :], 1e-12)
        prim = role != 2
        legs = np.flatnonzero(role == 2); ld = lead[legs]
        h = np.bincount(np.minimum(nleg[prim], NMAX), minlength=NMAX + 1)[:NMAX + 1].astype(float) + 0.5
        pn = h / h.sum()
        mc = np.zeros((D, D)); np.add.at(mc, (c[ld], c[legs]), 1.0); mc += 0.5
        mix = mc / mc.sum(1, keepdims=True)
        hh = np.bincount(np.minimum(((t[legs] - t[ld]) / hw).astype(int), HB - 1), minlength=HB).astype(float) + 0.5
        hb = hh / hh.sum()
        if sw >= burn:
            M = (len(legs) / max(prim.sum(), 1)) * mix.T
            acc["A"] += (np.eye(D) + M) @ B
            if which == "a":
                endo = np.where(role == 2, role[np.maximum(lead, 0)] == 1, role == 1)
                acc["f"] += np.bincount(c, weights=endo.astype(float), minlength=D) / n_i
            else:
                acc["f"] += np.bincount(c, weights=pendo, minlength=D) / n_i
            acc["q"] += np.array([1.0 - R.sum_cdf(t[c == j], S[c == j], cpar[j], gpar[j]) / (c == j).sum()
                                  for j in range(D)])
            acc["n"] += 1
    n = acc["n"]
    return dict(A=(acc["A"] / n).tolist(), f=(acc["f"] / n).tolist(), q=(acc["q"] / n).tolist())


def estimate(data_dir, which):
    w = which[-1] if which.startswith("alt_") else which
    configure(w)
    return R.answer(fit(data_dir, w))


def main(which):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = estimate(a.data_dir, which)
    with open(a.output, "w") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    w = sys.argv.pop(1)
    main(w)
