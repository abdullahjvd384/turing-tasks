"""Stationarity of the v3 reference's Gibbs kernel at the TRUE parameters, started at the TRUE roles and flags (dev).

If the stated likelihood matches the generator, the true configuration is an exact posterior draw and the chain must
not drift. usage: python stationarity.py DATA_NAME SWEEPS   (DATA_NAME a bench folder under data/, made by bench.py)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "tasks/task-404488/tests")); sys.path.insert(0, str(ROOT / "tasks/task-404488/solution"))
sys.path.insert(0, str(HERE))
import generate_data as G  # noqa: E402
import estimate as E  # noqa: E402
import bench  # noqa: E402,F401


def main(name, sweeps):
    truth = json.loads((HERE / "data" / name / "truth.json").read_text())
    spec = None
    for key, sp in G.SHIP.items():
        if sp["seed"] == truth["seed"]:
            spec = bench.v3(sp, truth["recognition"]["eps"], truth["recognition"]["delta"])
    k = truth["seed_offset"]
    paths = []
    orig = G.level_path

    def spy(rng, lev, t_end):
        out = orig(rng, lev, t_end); paths.append(out); return out
    G.level_path = spy
    sim = G.simulate(spec, np.random.default_rng(spec["seed"] + 1000 * k))
    G.level_path = orig
    (cbr, cv), *dp = paths
    tr = np.round(sim["t"], 3)
    o = np.lexsort((sim["inst"], tr))
    t = tr[o]; c = sim["inst"][o]
    pos = np.empty(len(o), np.int64); pos[o] = np.arange(len(o))
    N = t.size; T = spec["days"] * G.DAY
    dec_raw = sim["dec"][o]; leg = sim["leg"][o]; kind = sim["kind"][o]
    prim_of = {}
    for x in range(N):
        if not leg[x]:
            prim_of[dec_raw[x]] = x
    role = np.where(leg, 2, np.where(kind == G.EVO, 1, 0)).astype(np.int64)
    dec = np.array([prim_of[d] for d in dec_raw], np.int64)
    lead = np.where(role == 2, dec, -1).astype(np.int64)
    nleg = np.bincount(lead[role == 2], minlength=N).astype(np.int64)
    R = sim["rekey"][o].astype(np.int64)
    # true parameters in the reference's parameterisation
    B = np.asarray(spec["B"], float); cp = np.asarray(spec["c"], float); gp = np.asarray(spec["g"], float)
    bl = spec["burst"]
    pn = np.zeros(E.NMAX + 1); pn[0] = 1 - bl["p"]; pn[1:G.NLEG_MAX + 1] = bl["p"] * G.legs_pmf(bl)
    mix = np.asarray(bl["mix"], float)
    edges = np.linspace(0, 2.0, E.HB + 1)
    sh = bl["delay"]; w = G.LEG_HI - G.LEG_LO
    x = np.clip(edges - G.LEG_LO, 0, w)
    if sh["shape"] == "exp":
        cdf = (1 - np.exp(-x / sh["scale"])) / (1 - np.exp(-w / sh["scale"]))
    elif sh["shape"] == "unif":
        cdf = x / w
    else:
        from scipy.stats import beta
        cdf = beta.cdf(x / w, sh["a"], sh["b"])
    hb = np.maximum(np.diff(cdf), 1e-12); hb /= hb.sum()
    tt = sim["t"][o]
    mu = np.empty(N)
    for i in range(D):
        sel = c == i
        br, v = dp[i]
        xx = tt[sel]
        mu[sel] = (cv[np.searchsorted(cbr, xx, side="right") - 1] * v[np.searchsorted(br, xx, side="right") - 1]
                   * spec["m"][i] * G.day_shape((xx % G.DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
    eps, delta = spec["recog"]["eps"], spec["recog"]["delta"]
    le = np.array([np.log(eps), np.log1p(-eps), np.log1p(-delta), np.log(delta)])
    ptr, src = E.build_pairs(t); prv, nxt = E.same_inst_links(c)
    S = np.zeros(N); lam = np.zeros(N)
    E.recompute_S(t, R, nxt, E.MODE_FULL, S)
    E.recompute_lam(t, c, ptr, src, S, B, cp, gp, lam)
    bad = np.flatnonzero((role == 1) & (lam <= 0))
    print(f"{name}: N {N}; true config: evoked primaries without a live parent in the model: {bad.size}")
    rng = np.random.default_rng(3)
    pendo = np.zeros(N)

    def stats():
        hasp = prv >= 0
        same = hasp & (dec == dec[np.maximum(prv, 0)])
        q = [1 - E.sum_cdf(t[c == j], S[c == j], cp[j], gp[j]) / (c == j).sum() for j in range(D)]
        return (f"legs {np.mean(role == 2):.4f} evo {np.mean(role == 1):.4f} R1|same {R[same].mean():.4f} "
                f"R0|diff {(1 - R[hasp & ~same]).mean():.4f} q {np.round(q, 4).tolist()}")
    print("truth   ", stats(), "truth q", np.round(truth["abandoned_share"], 4).tolist())
    for sw in range(sweeps):
        E.recompute_lam(t, c, ptr, src, S, B, cp, gp, lam)
        E.gibbs_sweep(t, c, T, ptr, src, prv, nxt, E.MODE_FULL, role, lead, nleg, dec, R, S, lam, mu, B, cp, gp,
                      pn, mix, hb, le, rng.uniform(size=N), pendo, -1, np.zeros((256, 5)))
        E.recompute_S(t, R, nxt, E.MODE_FULL, S)
        if sw % 5 == 4:
            print(f"sweep {sw + 1:3d}", stats(), flush=True)


D = 3
if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))


def truth_init(name):
    """The true state of a bench file in the reference's sorted order (roles, leads, decisions, flags, B, kernel)."""
    truth = json.loads((HERE / "data" / name / "truth.json").read_text())
    spec = [bench.v3(sp, truth["recognition"]["eps"], truth["recognition"]["delta"]) for sp in G.SHIP.values()
            if sp["seed"] == truth["seed"]][0]
    sim = G.simulate(spec, np.random.default_rng(spec["seed"] + 1000 * truth["seed_offset"]))
    tr = np.round(sim["t"], 3)
    o = np.lexsort((sim["inst"], tr))
    N = tr.size
    dec_raw = sim["dec"][o]; leg = sim["leg"][o]; kind = sim["kind"][o]
    prim_of = {dec_raw[x]: x for x in range(N) if not leg[x]}
    role = np.where(leg, 2, np.where(kind == G.EVO, 1, 0)).astype(np.int64)
    dec = np.array([prim_of[d] for d in dec_raw], np.int64)
    lead = np.where(role == 2, dec, -1).astype(np.int64)
    return dict(role=role, lead=lead, dec=dec, R=sim["rekey"][o].astype(np.int64), B=spec["B"], c=spec["c"],
                g=spec["g"])
