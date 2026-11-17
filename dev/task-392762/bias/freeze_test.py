"""Which M-step drives the reference away from the true roles at the class-edge corner?

Stochastic EM of the reference started at the true roles; the parameter groups named in FREEZE stay at their true
values (rate: the exact exogenous rate at every trade instead of level x hourly profile; kernel: B, c, gamma;
burst: p, q, h; antic: r, aq, ah). The others are re-estimated every sweep as in estimate.fit.

usage: python freeze_test.py SPEC K SWEEPS FREEZE(comma list or none) [variant module]
"""
import importlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_bias as d  # noqa: E402
import fixed_truth as ft  # noqa: E402

G = d.G
from estimate import D, DT, DAY, NLEG, NANT, HL, HA, LEG_A, LEG_B, LEAD_A, LQ, C_LO, C_HI, G_LO, G_HI  # noqa


def main(spec_name, k, sweeps, freeze, variant="estimate"):
    ref = importlib.import_module(variant)
    fz = set() if freeze == "none" else set(freeze.split(","))
    spec = G.SPECS[spec_name]
    t, ins, role, par, rates = ft.simulate_with_rates(spec, spec["seed"] + 1000 * k)
    t = np.ascontiguousarray(t.astype(float)); c = ins
    P = ft.true_params(spec, t, ins, rates)
    N = len(t); T = G.T_END; t0 = 0.0
    nst = int(np.ceil(T / DT))
    expo = T - t
    bp, bi, bl, fp, fi, fl = ref.neighbours(t)
    nby = np.bincount(c, minlength=D).astype(float)
    hw = (LEG_B - LEG_A) / HL
    if "rate" in fz:
        step = np.arange(N, dtype=np.int64); hb = np.arange(N, dtype=np.int64)
        lev, phi = P["lev"], P["phi"]
    else:
        step = np.minimum((t // DT).astype(np.int64), nst - 1)
        hb = (((t + t0) % DAY) // 3600.0).astype(np.int64) % 24
        sbin = ((((np.arange(nst) + 0.5) * DT + t0) % DAY) // 3600.0).astype(np.int64) % 24
        level = ref.FactorLevel(nst); lev = level.path()
        phi = np.repeat((0.35 * nby / T)[:, None], 24, 1)
    B, kc, kg = P["B"].copy(), P["kc"].copy(), P["kg"].copy()
    p, q, h = P["p"].copy(), P["q"].copy(), P["h"].copy()
    r, aq, ah = P["r"].copy(), P["aq"].copy(), P["ah"].copy()
    lab, pr, nleg, nant = d.truth_state(t, role, par)
    true_ant = np.bincount(c[lab == 3], minlength=D)
    rng = np.random.default_rng(1)
    pend = np.zeros(N); pant = np.zeros(N)
    print(f"{spec_name} k={k} freeze={sorted(fz)} variant={variant} true roles {np.bincount(lab, minlength=4).tolist()}",
          flush=True)
    rb = []
    for sw in range(sweeps):
        # M-step first (from the current roles), then the sweep, so sweep 0 already uses re-estimated values
        if "rate" not in fz:
            ex = lab == 0
            cnt = np.zeros((D, nst)); np.add.at(cnt, (c[ex], step[ex]), 1.0)
            for _ in range(3 if sw == 0 else 1):
                lev = level.update(cnt, phi, sbin, rng)
                num = np.zeros((D, 24)); np.add.at(num, (c[ex], hb[ex]), 1.0)
                den = np.zeros((D, 24))
                for i in range(D):
                    np.add.at(den[i], sbin, lev[i] * DT)
                phi = np.maximum(num / np.maximum(den, 1e-12), 1e-12)
        ev = np.flatnonzero(lab == 2); pa = pr[ev]; lg = t[ev] - t[pa]
        if "kernel" not in fz:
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
            rm = float((np.arange(NANT + 1) * r).sum())
            print(f"sweep {sw:3d} roles {np.bincount(lab, minlength=4).tolist()} r_mean {rm:.2f} "
                  f"c {np.round(kc, 2).tolist()} g {np.round(kg, 2).tolist()}", flush=True)
    h2 = np.mean(rb[len(rb) // 2:], axis=0)
    print(f"RESULT freeze={sorted(fz)} RB antic share minus truth (2nd half):",
          np.round((h2 - true_ant) / nby, 4).tolist(), flush=True)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]), a[3], *(a[4:5]))
