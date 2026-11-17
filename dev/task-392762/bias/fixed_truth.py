"""Stationarity test of the reference's Gibbs kernel (sweep + pair_pass) at the TRUE parameters.

With every parameter at its generating value (exogenous rate exact at every trade, B, kernels, burst / anticipation
laws), the true roles are an exact draw from the posterior, so the kernel started there must not drift: the role
counts must fluctuate around their true values. A drift proves the conditionals differ from the generator's model.

usage: python fixed_truth.py SPEC K SWEEPS START [variant]
  START truth | default ; variant: module name exposing sweep / pair_pass (default: the reference, estimate)
"""
import importlib
import sys
from pathlib import Path

import numpy as np
from scipy.stats import beta as beta_d, poisson

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import diag_bias as d  # noqa: E402

G = d.G
from estimate import D, NLEG, NANT, HL, HA, LEAD_A, LQ  # noqa: E402


def true_params(spec, t, ins, rates):
    p = np.zeros(NLEG + 1); bl = spec["burst"]
    n = np.arange(NLEG + 1)
    if bl["law"] == "poisson":
        p[1:] = bl["p"] * poisson.pmf(n[1:] - 1, bl["nu"])
    elif bl["law"] == "geom":
        pr = 1.0 / bl["nmean"]; p[1:] = bl["p"] * pr * (1 - pr) ** (n[1:] - 1)
    p[0] = 1.0 - bl["p"]; p /= p.sum()
    q = np.asarray(bl["mix"], float)
    h = np.full(HL, 1.0 / HL)                         # uniform delays (edge_1 / edge_3)
    al = spec["antic"]; m = np.arange(NANT + 1)
    if al["law"] == "geom":
        r = (1 / (1 + al["mu"])) * (al["mu"] / (1 + al["mu"])) ** m
    else:
        r = poisson.pmf(m, al["mu"])
    r /= r.sum()
    aq = np.asarray(al["mix"], float)
    edges = LEAD_A * np.exp(np.arange(HA + 1) * LQ)
    x = np.clip((edges - 2.0) / 58.0, 0, 1)
    cdf = beta_d.cdf(x, al["a"], al["b"]) if al["lead"] == "beta" else x
    ah = np.diff(cdf); ah = np.maximum(ah, 1e-12); ah /= ah.sum()
    B = np.asarray(spec["B"], float); kc = np.asarray(spec["c"], float); kg = np.asarray(spec["g"], float)
    N = len(t)
    lev = np.ones((D, N)); phi = np.empty((D, N))
    for i in range(D):
        phi[i] = rates[i](t)
    return dict(B=B, kc=kc, kg=kg, p=p, q=q, h=h, r=r, aq=aq, ah=ah, lev=lev, phi=phi)


def simulate_with_rates(spec, seed):
    """simulate_parents plus the exact exogenous rate functions of the realisation."""
    rng = np.random.default_rng(seed)
    saved = {}
    orig = G.level

    def spy(rng_, lev, horizon):
        out = orig(rng_, lev, horizon); saved.setdefault("paths", []).append(out); return out

    G.level = spy
    try:
        t, ins, role, par = d.simulate_parents(spec, rng)
    finally:
        G.level = orig
    (cts, clv), *idio = saved["paths"]
    rates = []
    for i in range(D):
        ts, lv = idio[i]

        def f(x, ts=ts, lv=lv, i=i):
            return (clv[np.searchsorted(cts, x, side="right") - 1] * lv[np.searchsorted(ts, x, side="right") - 1]
                    * spec["m"][i] * G.day_shape((x % G.DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        rates.append(f)
    return t, ins, role, par, rates


def main(spec_name, k, sweeps, start, variant="estimate"):
    mod = importlib.import_module(variant)
    spec = G.SPECS[spec_name]
    t, ins, role, par, rates = simulate_with_rates(spec, spec["seed"] + 1000 * k)
    t = np.ascontiguousarray(t.astype(float)); c = ins
    P = true_params(spec, t, ins, rates)
    N = len(t)
    step = np.arange(N, dtype=np.int64); hb = np.arange(N, dtype=np.int64)
    bp, bi, bl, fp, fi, fl = mod.neighbours(t)
    lab0, par0, nleg0, nant0 = d.truth_state(t, role, par)
    if start == "truth":
        lab, pr, nleg, nant = lab0.copy(), par0.copy(), nleg0.copy(), nant0.copy()
    else:
        lab = np.zeros(N, np.int64); pr = np.full(N, -1, np.int64)
        nleg = np.zeros(N, np.int64); nant = np.zeros(N, np.int64)
    rng = np.random.default_rng(1)
    pend = np.zeros(N); pant = np.zeros(N)
    true_ant = np.bincount(c[lab0 == 3], minlength=D)
    print(f"{spec_name} k={k} start={start} variant={variant} true roles {np.bincount(lab0, minlength=4).tolist()} "
          f"true antic/instr {true_ant.tolist()}", flush=True)
    rb = []
    for sw in range(sweeps):
        mod.sweep(t, c, step, hb, bp, bi, bl, fp, fi, fl, P["lev"], P["phi"], P["B"], P["kc"], P["kg"], P["p"],
                  P["q"], P["h"], P["r"], P["aq"], P["ah"], 1, True, lab, pr, nleg, nant, rng.uniform(size=N),
                  pend, pant)
        mod.pair_pass(t, c, step, hb, bp, bi, bl, fp, fi, fl, P["lev"], P["phi"], P["B"], P["kc"], P["kg"],
                      P["p"], P["q"], P["h"], P["r"], P["aq"], P["ah"], 1, True, lab, pr, nleg, nant,
                      rng.uniform(size=4 * N))
        rb.append(np.bincount(c, weights=pant, minlength=D))
        if sw % 5 == 0 or sw == sweeps - 1:
            print(f"sweep {sw:3d} roles {np.bincount(lab, minlength=4).tolist()} "
                  f"RB antic/instr {np.round(rb[-1]).astype(int).tolist()}", flush=True)
    h2 = np.mean(rb[len(rb) // 2:], axis=0)
    nby = np.bincount(c, minlength=D)
    print("RB anticipatory share minus truth (second half):", np.round((h2 - true_ant) / nby, 4).tolist())


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], int(a[1]), int(a[2]), a[3], *(a[4:5]))
