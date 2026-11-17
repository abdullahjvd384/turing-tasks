"""Diagnosis of the reference's one-signed bias at the class-edge corner (L2 review of 2026-11-17, threshold
rationale FAIL: rho and the anticipatory share missed on edge_1 / edge_3). Dev only, never uploaded.

usage: python diag_bias.py SPEC K MODE SWEEPS SEED OUT_STEM
  SPEC  edge/edge_3 (any key of generate_data.SPECS after edge_specs is imported), K the seed offset
  MODE  default (the reference's own start: every trade exogenous) | truth (start at the true roles and parents)
Writes OUT_STEM.json (answer + signed errors) and OUT_STEM.trace.txt (role counts every 10 sweeps).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
TASK = ROOT / "tasks" / "task-392762"
sys.path.insert(0, str(TASK / "tests")); sys.path.insert(0, str(TASK / "solution"))
sys.path.insert(0, str(TASK / "solution" / "evidence"))
import generate_data as G  # noqa: E402
import edge_specs  # noqa: E402,F401  (registers the edge specifications)
import estimate as ref  # noqa: E402

from estimate import D, DT, DAY, NLEG, NANT, HL, HA, LEG_A, LEG_B, LEAD_A, LQ, C_LO, C_HI, G_LO, G_HI  # noqa: E402


def simulate_parents(spec, rng):
    """generate_data.simulate with the parent of every trade recorded (same random draws in the same order)."""
    B = np.asarray(spec["B"], float)
    bl, al = spec["burst"], spec["antic"]
    tt, ii, rr, pp = [], [], [], []

    def legs(t0, i, role, prim):
        if rng.uniform() >= bl["p"]:
            return 0
        n = G.n_legs(rng, bl)
        ins = rng.choice(D, n, p=bl["mix"][i])
        for k, dl in zip(ins, G.leg_delays(rng, bl, n)):
            if t0 + dl < G.T_END:
                tt.append(t0 + dl); ii.append(int(k)); rr.append(role); pp.append(prim)
        return n

    horizon = G.T_END + G.LEAD_HI
    cts, clv = G.level(rng, spec["level"]["common"], horizon)
    for i in range(D):
        ts, lv = G.level(rng, spec["level"]["idio"], horizon)
        top = clv.max() * lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, horizon, rng.poisson(top * horizon)))
        lam = (clv[np.searchsorted(cts, x, side="right") - 1] * lv[np.searchsorted(ts, x, side="right") - 1]
               * spec["m"][i] * G.day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            me = -2                                   # a primary after the end: not recorded
            if t0 < G.T_END:
                tt.append(t0); ii.append(i); rr.append(0); pp.append(-1); me = len(tt) - 1
            nl = legs(t0, i, 1, me)
            if nl > 0:
                na = G.n_antic(rng, al)
                if na:
                    ins = rng.choice(D, na, p=al["mix"][i])
                    for k, ld in zip(ins, G.leads(rng, al, na)):
                        ta = t0 - ld
                        if 0.0 <= ta < G.T_END:
                            tt.append(ta); ii.append(int(k)); rr.append(4); pp.append(me)
    gen = list(range(len(tt)))
    while gen:
        nxt = []
        for k in gen:
            j, tk = ii[k], tt[k]
            for i in range(D):
                nc = rng.poisson(B[i, j])
                if nc == 0:
                    continue
                for dl in G.lomax(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + dl >= G.T_END:
                        continue
                    tt.append(tk + dl); ii.append(i); rr.append(2); pp.append(k); nxt.append(len(tt) - 1)
                    k0 = len(tt)
                    legs(tk + dl, i, 3, len(tt) - 1)
                    nxt.extend(range(k0, len(tt)))
        gen = nxt
    t = np.round(np.asarray(tt), 3); ins = np.asarray(ii, np.int64); role = np.asarray(rr, np.int64)
    par = np.asarray(pp, np.int64)
    o = np.lexsort((ins, t))
    pos = np.empty(len(o), np.int64); pos[o] = np.arange(len(o))
    par_s = np.where(par[o] >= 0, pos[np.maximum(par[o], 0)], par[o])
    return t[o], ins[o], role[o], par_s


def truth_state(t, role, par):
    """The reference's roles (0 exo primary, 1 leg, 2 evoked primary, 3 anticipatory) from the generator's."""
    N = len(t)
    lab = np.zeros(N, np.int64); pr = np.full(N, -1, np.int64)
    m = {0: 0, 1: 1, 2: 2, 3: 1, 4: 3}
    for k in range(N):
        lab[k] = m[int(role[k])]; pr[k] = par[k] if lab[k] else -1
        if role[k] == 4 and par[k] < 0:              # anticipator of a block after the end: no option in the model
            lab[k] = 0; pr[k] = -1
    nleg = np.bincount(pr[lab == 1], minlength=N).astype(np.int64)
    nant = np.bincount(pr[lab == 3], minlength=N).astype(np.int64)
    over = np.flatnonzero(nant > NANT)
    for z in over:                                    # more anticipators than the model's cap: keep NANT
        ks = np.flatnonzero((lab == 3) & (pr == z))[NANT:]
        lab[ks] = 0; pr[ks] = -1; nant[z] = NANT
    return lab, pr, nleg, nant


def fit_diag(t, c, t0, t1, sweeps, seed, init, trace):
    """estimate.fit (FactorLevel, mode 1) with an optional initial state; logs role counts every 10 sweeps."""
    rng = np.random.default_rng(seed)
    N = t.shape[0]; T = t1 - t0
    nst = int(np.ceil(T / DT))
    step = np.minimum((t // DT).astype(np.int64), nst - 1)
    hb = (((t + t0) % DAY) // 3600.0).astype(np.int64) % 24
    sbin = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) // 3600.0).astype(np.int64) % 24
    expo = T - t
    bp, bi, bl, fp, fi, fl = ref.neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)
    hw = (LEG_B - LEG_A) / HL
    B = np.full((D, D), 0.08); kc = np.full(D, 6.0); kg = np.full(D, 0.6)
    p = np.r_[0.7, np.full(NLEG, 0.3 / NLEG)]
    q = np.full((D, D), 1.0 / D); h = np.full(HL, 1.0 / HL)
    r = np.r_[0.5, np.full(NANT, 0.5 / NANT)]
    aq = np.full((D, D), 1.0 / D); ah = np.full(HA, 1.0 / HA)
    phi = np.repeat((0.35 * nby / T)[:, None], 24, 1)
    level = ref.FactorLevel(nst)
    lev = level.path()
    if init is None:
        lab = np.zeros(N, np.int64); par = np.full(N, -1, np.int64)
        nleg = np.zeros(N, np.int64); nant = np.zeros(N, np.int64)
        skip_first = False
    else:
        lab, par, nleg, nant = (a.copy() for a in init)
        skip_first = True                             # M-step first, so the parameters start at the truth roles
    pend = np.zeros(N); pant = np.zeros(N)
    burn = sweeps // 2
    acc = {k: 0.0 for k in ("A", "f", "a")}
    nacc = 0
    for sw in range(sweeps):
        if not (skip_first and sw == 0):
            ref.sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, 1, True,
                      lab, par, nleg, nant, rng.uniform(size=N), pend, pant)
            ref.pair_pass(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, 1, True,
                          lab, par, nleg, nant, rng.uniform(size=4 * N))
        ex = lab == 0
        cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
        lev = level.update(cnt, phi, sbin, rng)
        num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
        den = np.zeros((D, 24))
        for i in range(D):
            np.add.at(den[i], sbin, lev[i] * DT)
        phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(lab == 2); pa = par[ev]; lg = t[ev] - t[pa]
        for j in range(D):
            sel = c[pa] == j
            if sel.sum() < 5:
                continue
            res = ref.minimize(ref.kernel_negll, np.array([np.log(kc[j]), kg[j]]), args=(lg[sel], expo[c == j]),
                               jac=True, method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (G_LO, G_HI)],
                               options={"maxiter": 40})
            kc[j], kg[j] = float(np.exp(res.x[0])), float(res.x[1])
        mass = np.array([ref.kernel_mass(expo[c == j], kc[j], kg[j]) for j in range(D)])
        nev = np.zeros((D, D)); np.add.at(nev, (c[ev], c[pa]), 1.0)
        B = (nev + 0.5 / D) / np.maximum(mass[None, :], 1e-9)
        prim = (lab == 0) | (lab == 2)
        hp = np.bincount(np.minimum(nleg[prim], NLEG), minlength=NLEG + 1).astype(float) + 0.5
        p = hp / hp.sum()
        lgs = np.flatnonzero(lab == 1); lpr = par[lgs]
        qq = np.zeros((D, D)); np.add.at(qq, (c[lpr], c[lgs]), 1.0); qq += 0.5
        q = qq / qq.sum(1, keepdims=True)
        h = ref.histo(t[lgs] - t[lpr], LEG_A, hw, HL)
        el = (lab == 0) & (nleg > 0)
        hr = np.bincount(np.minimum(nant[el], NANT), minlength=NANT + 1).astype(float) + 0.5
        r = hr / hr.sum()
        an = np.flatnonzero(lab == 3); za = par[an]
        aa = np.zeros((D, D)); np.add.at(aa, (c[za], c[an]), 1.0); aa += 0.5
        aq = aa / aa.sum(1, keepdims=True)
        lb = np.clip((np.log((t[za] - t[an]) / LEAD_A) / LQ).astype(np.int64), 0, HA - 1)
        ah = np.bincount(lb, minlength=HA).astype(float) + 0.5; ah = ah / ah.sum()
        if sw % 10 == 0 or sw == sweeps - 1:
            rmean = float((np.arange(NANT + 1) * r).sum())
            trace.write(f"sweep {sw:4d} roles {np.bincount(lab, minlength=4).tolist()} blocks {int(el.sum())} "
                        f"r_mean {rmean:.3f} c {np.round(kc, 2).tolist()} g {np.round(kg, 3).tolist()} "
                        f"Bdiag {np.round(np.diag(B), 4).tolist()}\n")
            trace.flush()
        if sw >= burn:
            Ainh = nev.copy()
            evl = lgs[lab[lpr] == 2]
            np.add.at(Ainh, (c[evl], c[par[par[evl]]]), 1.0)
            acc["A"] = acc["A"] + Ainh / mass[None, :]
            acc["f"] = acc["f"] + np.bincount(c, weights=pend, minlength=D) / nby
            acc["a"] = acc["a"] + np.bincount(c, weights=pant, minlength=D) / nby
            nacc += 1
    return {k: v / nacc for k, v in acc.items()}


def main(spec_name, k, mode, sweeps, seed, stem):
    spec = G.SPECS[spec_name]
    t, ins, role, par = simulate_parents(spec, np.random.default_rng(spec["seed"] + 1000 * k))
    truth = G.truth_record(spec, t, ins, role)
    init = truth_state(t, role, par) if mode == "truth" else None
    t0 = time.time()
    with open(stem + ".trace.txt", "w") as tr:
        tr.write(f"{spec_name} k={k} mode={mode} sweeps={sweeps} seed={seed} N={len(t)} "
                 f"true roles {np.bincount(truth_state(t, role, par)[0], minlength=4).tolist()}\n")
        est = fit_diag(np.ascontiguousarray(t.astype(float)), ins, 0.0, G.T_END, sweeps, seed, init, tr)
    A = np.asarray(truth["branching_matrix"]); Ah = est["A"]
    rho = lambda X: float(np.max(np.abs(np.linalg.eigvals(X))))  # noqa: E731
    out = dict(spec=spec_name, k=k, mode=mode, sweeps=sweeps, seed=seed, seconds=round(time.time() - t0, 1),
               dA_max=float(np.abs(Ah - A).max()), drho=rho(Ah) - rho(A),
               df=(est["f"] - np.asarray(truth["endogenous_fraction"])).round(4).tolist(),
               da=(est["a"] - np.asarray(truth["anticipatory_fraction"])).round(4).tolist())
    Path(stem + ".json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out))


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), a[2], int(a[3]), int(a[4]), a[5])
