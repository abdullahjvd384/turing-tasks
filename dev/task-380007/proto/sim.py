"""Kill-fast prototype simulator for #380007 (cause-dependent reflexivity).

Three instruments, 30 days continuous. Exogenous decisions: Cox process L_i(t) m_i s_i(hour), L_i = C D_i (common
factor times instrument factor, Markov jump, log-normal). Every decision may be a burst (shared law), legs inherit
the decision's cause. A trade evokes Poisson(B_z[i][j]) decisions with the truncated Lomax delay of its instrument,
where z = 0 if the trade belongs to an exogenous decision and z = 1 if it belongs to an evoked decision.
Truth: A_z = (I + M) B_z, rho(A_1), realised endogenous fraction.
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
T_END = 30 * 86400.0
CUT = 600.0


def lomax(rng, c, g, n):
    z = 1.0 - (1.0 + CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(size=n) * z) ** (-1.0 / g) - 1.0)


def jump_level(rng, sd, tau):
    ts = [-3 * 3600.0]
    while ts[-1] < T_END:
        ts.append(ts[-1] + rng.exponential(tau))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(size=len(ts)) - 0.5 * sd * sd)
    k = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[k:].copy(), lv[k:]
    ts[0] = 0.0
    return ts, lv


def at(ts, lv, x):
    return lv[np.searchsorted(ts, x, side="right") - 1]


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    B = [np.asarray(spec["B0"]), spec["kappa"] * np.asarray(spec["B0"])]
    bl = spec["burst"]
    T, I, Z = [], [], []          # time, instrument, cause (0 exo, 1 endo)
    LEG = []                      # 1 if leg

    def legs(t0, i, z):
        if rng.uniform() < bl["p"]:
            n = int(rng.geometric(1.0 / bl["nmean"])) if bl["law"] == "geom" else 1 + int(rng.poisson(bl["nu"]))
            ins = rng.choice(D, n, p=bl["mix"][i])
            dl = 0.01 + rng.uniform(0, 1.99, n) if bl["delay"] == "unif" else 0.01 + 1.99 * rng.beta(2, 3, n)
            for r, d in zip(ins, dl):
                if t0 + d < T_END:
                    T.append(t0 + d); I.append(int(r)); Z.append(z); LEG.append(1)

    cts, clv = jump_level(rng, spec["sdC"], spec["tauC"])
    for i in range(D):
        ts, lv = jump_level(rng, spec["sdD"], spec["tauD"])
        grid = np.unique(np.r_[cts, ts])
        lmax = (clv.max() * lv.max()) * spec["m"][i] * (1 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lmax * T_END)
        x = np.sort(rng.uniform(0, T_END, n))
        lam = at(cts, clv, x) * at(ts, lv, x) * spec["m"][i] * (1 + spec["amp"][i] * np.cos(2 * np.pi * ((x % 86400) / 3600 - spec["peak"][i]) / 24))
        for t0 in x[rng.uniform(size=n) < lam / lmax]:
            T.append(t0); I.append(i); Z.append(0); LEG.append(0)
            legs(t0, i, 0)
    front = list(range(len(T)))
    while front:
        nxt = []
        for k in front:
            j, tk, z = I[k], T[k], Z[k]
            for i in range(D):
                nc = rng.poisson(B[z][i, j])
                for d in lomax(rng, spec["c"][j], spec["g"][j], nc):
                    if tk + d < T_END:
                        T.append(tk + d); I.append(i); Z.append(1); LEG.append(0); nxt.append(len(T) - 1)
                        n0 = len(T)
                        legs(tk + d, i, 1)
                        nxt.extend(range(n0, len(T)))
        front = nxt
    T = np.round(np.asarray(T), 3); I = np.asarray(I); Z = np.asarray(Z)
    o = np.lexsort((I, T))
    return T[o], I[o], Z[o]


def truth(spec, I, Z):
    bl = spec["burst"]
    En = bl["nmean"] if bl["law"] == "geom" else 1 + bl["nu"]
    M = bl["p"] * En * np.asarray(bl["mix"]).T
    A0 = (np.eye(D) + M) @ np.asarray(spec["B0"])
    A1 = spec["kappa"] * A0
    return dict(kappa=spec["kappa"], A0=A0.round(4).tolist(), A1=A1.round(4).tolist(),
                rho1=float(max(abs(np.linalg.eigvals(A1)))), rho0=float(max(abs(np.linalg.eigvals(A0)))),
                f=[float((Z[I == i] == 1).mean()) for i in range(D)], n=int(len(I)))


def mix(d):
    o = (1 - d) / 2
    return [[d, o, o], [o, d, o], [o, o, d]]


SPECS = {
    "p1": dict(B0=[[.30, .08, .04], [.06, .26, .05], [.04, .08, .28]],
               kappa=.35,
               c=[4, 8, 5], g=[.5, .7, .6], m=[.0016, .0015, .0016], amp=[.6, .4, .7], peak=[15, 16, 14],
               sdC=.45, tauC=2400, sdD=.4, tauD=1800,
               burst=dict(p=.25, law="geom", nmean=3.0, mix=mix(.75), delay="unif")),
    "p2": dict(B0=[[.24, .10, .00], [.10, .30, .06], [.06, .00, .22]],
               kappa=.25,
               c=[3, 6, 12], g=[.45, .6, .8], m=[.0015, .0016, .0016], amp=[.5, .7, .4], peak=[16, 15, 17],
               sdC=.5, tauC=3000, sdD=.45, tauD=2400,
               burst=dict(p=.30, law="poisson", nu=1.5, mix=mix(.8), delay="beta")),
}

if __name__ == "__main__":
    name, seed, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
    out.mkdir(parents=True, exist_ok=True)
    T, I, Z = simulate(SPECS[name], seed)
    with open(out / "trades.csv", "w", newline="\n") as fh:
        fh.write("time,instrument\n")
        for t, i in zip(T, I):
            fh.write(f"{t:.3f},{i}\n")
    with open(out / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{T_END:.3f}\n")
    tr = truth(SPECS[name], I, Z)
    (out / "truth.json").write_text(json.dumps(tr, indent=1))
    print(name, tr)
