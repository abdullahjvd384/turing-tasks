"""Where does the reference's error at the class-edge corner come from? (anticipated-block-reflexivity, #392762)

At edge_1 / edge_3 (every c_j = 2 s, the heaviest anticipation count the mean bound allows, leads piled at the 2-s
floor) the reference reads the spectral radius high and the anticipatory share low on every fit (edge_stress.txt).
This script runs the reference's own Gibbs kernel (estimate.sweep and estimate.pair_pass, unchanged) on an edge
realisation, STARTED AT THE TRUE ROLES AND PARENTS (the generator re-run with the parent of every trade recorded:
same random draws in the same order, so the trades are those of the edge file), for 100 sweeps of stochastic EM in
which the parameter groups named in FREEZE stay at their generating values and the others are re-estimated every
sweep exactly as estimate.fit does:
  rate    the exact exogenous rate at every trade (instead of the level x hourly profile)
  kernel  B, c_j, gamma_j
  burst   p, q, h
  antic   r, aq, ah
FREEZE = all four is the reference's sampler at the true parameters: the true roles are then an exact posterior draw,
so the role counts must stay near the truth if the conditionals are right.
Output: role counts every 10 sweeps and the Rao-Blackwellised anticipatory share minus the realised share (mean over
the second half), per instrument.

usage: python edge_bias.py SPEC K SWEEPS FREEZE      e.g. edge_bias.py edge/edge_3 0 100 rate,kernel,burst,antic
       (FREEZE a comma list of the groups above, or none; SPEC a key registered by edge_specs.py)
"""
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_d, poisson

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
sys.path.insert(0, str(TASK / "tests")); sys.path.insert(0, str(TASK / "solution")); sys.path.insert(0, str(HERE))
import generate_data as G  # noqa: E402
import edge_specs  # noqa: E402,F401  (registers the class-edge specifications)
import estimate as ref  # noqa: E402
from estimate import D, DT, DAY, NLEG, NANT, HL, HA, LEG_A, LEG_B, LEAD_A, LQ, C_LO, C_HI, G_LO, G_HI  # noqa: E402


def simulate_parents(spec, seed):
    """generate_data.simulate with the parent of every trade and the exact exogenous rates recorded."""
    rng = np.random.default_rng(seed)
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
    rates = []
    for i in range(D):
        ts, lv = G.level(rng, spec["level"]["idio"], horizon)

        def rate(x, ts=ts, lv=lv, i=i):
            return (clv[np.searchsorted(cts, x, side="right") - 1] * lv[np.searchsorted(ts, x, side="right") - 1]
                    * spec["m"][i] * G.day_shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        rates.append(rate)
        top = clv.max() * lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        x = np.sort(rng.uniform(0.0, horizon, rng.poisson(top * horizon)))
        lam = rate(x)
        for t0 in x[rng.uniform(0.0, 1.0, len(x)) < lam / top]:
            me = -2                                   # a primary after the end: not recorded
            if t0 < G.T_END:
                tt.append(t0); ii.append(i); rr.append(0); pp.append(-1); me = len(tt) - 1
            if legs(t0, i, 1, me) > 0:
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
    return t[o], ins[o], role[o], par_s, rates


def truth_state(role, par):
    """The reference's roles (0 exogenous primary, 1 leg, 2 evoked primary, 3 anticipatory) from the generator's;
    anticipatory trades of a block after the end or beyond the reference's cap of NANT per block become exogenous."""
    N = len(role)
    lab = np.array([{0: 0, 1: 1, 2: 2, 3: 1, 4: 3}[int(x)] for x in role], np.int64)
    pr = np.where(lab > 0, par, -1)
    bad = (lab == 3) & (pr < 0)
    lab[bad] = 0; pr[bad] = -1
    nant = np.bincount(pr[lab == 3], minlength=N).astype(np.int64)
    for z in np.flatnonzero(nant > NANT):
        ks = np.flatnonzero((lab == 3) & (pr == z))[NANT:]
        lab[ks] = 0; pr[ks] = -1; nant[z] = NANT
    nleg = np.bincount(pr[lab == 1], minlength=N).astype(np.int64)
    return lab, pr, nleg, nant


def true_params(spec):
    bl, al = spec["burst"], spec["antic"]
    n = np.arange(NLEG + 1); p = np.zeros(NLEG + 1)
    if bl["law"] == "poisson":
        p[1:] = bl["p"] * poisson.pmf(n[1:] - 1, bl["nu"])
    else:
        pr = 1.0 / bl["nmean"]; p[1:] = bl["p"] * pr * (1 - pr) ** (n[1:] - 1)
    p[0] = 1.0 - bl["p"]; p /= p.sum()
    span = (LEG_B - LEG_A) / HL
    e = np.clip(LEG_A + span * np.arange(HL + 1) - G.LEG_LO, 0, G.LEG_HI - G.LEG_LO) / (G.LEG_HI - G.LEG_LO)
    h = np.diff(beta_d.cdf(e, bl["a"], bl["b"]) if bl["delay"] == "beta" else e)
    h = np.maximum(h, 1e-12); h /= h.sum()
    m = np.arange(NANT + 1)
    r = ((1 / (1 + al["mu"])) * (al["mu"] / (1 + al["mu"])) ** m if al["law"] == "geom" else poisson.pmf(m, al["mu"]))
    r /= r.sum()
    x = np.clip((LEAD_A * np.exp(np.arange(HA + 1) * LQ) - G.LEAD_LO) / (G.LEAD_HI - G.LEAD_LO), 0, 1)
    ah = np.diff(beta_d.cdf(x, al["a"], al["b"]) if al["lead"] == "beta" else x)
    ah = np.maximum(ah, 1e-12); ah /= ah.sum()
    return dict(B=np.asarray(spec["B"], float), kc=np.asarray(spec["c"], float), kg=np.asarray(spec["g"], float),
                p=p, q=np.asarray(bl["mix"], float), h=h, r=r, aq=np.asarray(al["mix"], float), ah=ah)


def main(spec_name, k, sweeps, freeze):
    fz = set() if freeze == "none" else set(freeze.split(","))
    assert fz <= {"rate", "kernel", "burst", "antic"}, fz
    spec = G.SPECS[spec_name]
    t, c, role, par, rates = simulate_parents(spec, spec["seed"] + 1000 * k)
    t = np.ascontiguousarray(t.astype(float))
    P = true_params(spec)
    N = len(t); T = G.T_END
    nst = int(np.ceil(T / DT))
    expo = T - t
    bp, bi, bl, fp, fi, fl = ref.neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)
    hw = (LEG_B - LEG_A) / HL
    if "rate" in fz:                                 # exact rate at every trade: one 'step' and 'hour' per trade
        step = np.arange(N, dtype=np.int64); hb = np.arange(N, dtype=np.int64)
        lev = np.ones((D, N)); phi = np.vstack([rates[i](t) for i in range(D)])
    else:
        step = np.minimum((t // DT).astype(np.int64), nst - 1)
        hb = ((t % DAY) // 3600.0).astype(np.int64) % 24
        sbin = ((((np.arange(nst) + 0.5) * DT) % DAY) // 3600.0).astype(np.int64) % 24
        level = ref.FactorLevel(nst); lev = level.path()
        phi = np.repeat((0.35 * nby / T)[:, None], 24, 1)
    B, kc, kg = P["B"].copy(), P["kc"].copy(), P["kg"].copy()
    p, q, h, r, aq, ah = (P[x].copy() for x in ("p", "q", "h", "r", "aq", "ah"))
    lab, pr, nleg, nant = truth_state(role, par)
    true_ant = np.bincount(c[lab == 3], minlength=D)
    rng = np.random.default_rng(1)
    pend = np.zeros(N); pant = np.zeros(N); rb = []
    print(f"{spec_name} k={k} N={N} FREEZE={','.join(sorted(fz)) or 'none'}; true roles "
          f"{np.bincount(lab, minlength=4).tolist()} (exogenous primary, leg, evoked primary, anticipatory)", flush=True)
    for sw in range(sweeps):
        if "rate" not in fz:                          # M-step from the current roles, as in estimate.fit
            ex = lab == 0
            cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
            for _ in range(3 if sw == 0 else 1):
                lev = level.update(cnt, phi, sbin, rng)
                num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
                den = np.zeros((D, 24))
                for i in range(D):
                    np.add.at(den[i], sbin, lev[i] * DT)
                phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        if "kernel" not in fz:
            ev = np.flatnonzero(lab == 2); pa = pr[ev]; lg = t[ev] - t[pa]
            for j in range(D):
                sel = c[pa] == j
                res = ref.minimize(ref.kernel_negll, np.array([np.log(kc[j]), kg[j]]), args=(lg[sel], expo[c == j]),
                                   jac=True, method="L-BFGS-B", bounds=[(np.log(C_LO), np.log(C_HI)), (G_LO, G_HI)],
                                   options={"maxiter": 40})
                kc[j], kg[j] = float(np.exp(res.x[0])), float(res.x[1])
            mass = np.array([ref.kernel_mass(expo[c == j], kc[j], kg[j]) for j in range(D)])
            nev = np.zeros((D, D)); np.add.at(nev, (c[ev], c[pa]), 1.0)
            B = (nev + 0.5 / D) / np.maximum(mass[None, :], 1e-9)
        if "burst" not in fz:
            prim = (lab == 0) | (lab == 2)
            hp = np.bincount(np.minimum(nleg[prim], NLEG), minlength=NLEG + 1).astype(float) + 0.5
            p = hp / hp.sum()
            lgs = np.flatnonzero(lab == 1); lpr = pr[lgs]
            qq = np.zeros((D, D)); np.add.at(qq, (c[lpr], c[lgs]), 1.0); qq += 0.5
            q = qq / qq.sum(1, keepdims=True)
            h = ref.histo(t[lgs] - t[lpr], LEG_A, hw, HL)
        if "antic" not in fz:
            el = (lab == 0) & (nleg > 0)
            hr = np.bincount(np.minimum(nant[el], NANT), minlength=NANT + 1).astype(float) + 0.5
            r = hr / hr.sum()
            an = np.flatnonzero(lab == 3); za = pr[an]
            aa = np.zeros((D, D)); np.add.at(aa, (c[za], c[an]), 1.0); aa += 0.5
            aq = aa / aa.sum(1, keepdims=True)
            lb = np.clip((np.log((t[za] - t[an]) / LEAD_A) / LQ).astype(np.int64), 0, HA - 1)
            ah = np.bincount(lb, minlength=HA).astype(float) + 0.5; ah = ah / ah.sum()
        ref.sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, 1, True,
                  lab, pr, nleg, nant, rng.uniform(size=N), pend, pant)
        ref.pair_pass(t, c, step, hb, bp, bi, bl, fp, fi, fl, lev, phi, B, kc, kg, p, q, h, r, aq, ah, 1, True,
                      lab, pr, nleg, nant, rng.uniform(size=4 * N))
        rb.append(np.bincount(c, weights=pant, minlength=D))
        if sw % 10 == 0 or sw == sweeps - 1:
            print(f"  sweep {sw:3d} roles {np.bincount(lab, minlength=4).tolist()} c {np.round(kc, 2).tolist()} "
                  f"gamma {np.round(kg, 2).tolist()} B diagonal {np.round(np.diag(B), 3).tolist()}", flush=True)
    err = (np.mean(rb[len(rb) // 2:], axis=0) - true_ant) / nby
    print(f"RESULT {spec_name} k={k} FREEZE={','.join(sorted(fz)) or 'none'}: anticipatory share minus truth "
          f"(Rao-Blackwellised, second half) {np.round(err, 4).tolist()}", flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]), a[3])
