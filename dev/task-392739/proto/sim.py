"""Prototype simulator: #393534's call model + post-alarm silence.

A disturbance is an exogenous call whose stimulus evokes >= 1 co-evoked calls. For 0 < u <= 600 s after a
disturbance's exogenous call, the intensity of every NON-co-evoked call (exogenous calls and responses, all
species) is multiplied by psi(u) (non-decreasing, psi(u) = 1 for u >= 600); several disturbances multiply.
Co-evoked calls are not silenced. Generation in two passes: exogenous calls + clusters in time order
(thinning by the current silence factor), then the response branching with thinning by the silence factor.

usage: python sim.py NAME OUTDIR [seed_offset]
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
T_END = 30 * DAY
L_CUT = 600.0
U_SIL = 600.0
W_CM = 2.0
CM_MIN = 0.01
BURN = 3 * 3600.0


def _mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


SPECS = {
    "p1": dict(seed=901, A=[[.35, .05, .10], [.10, .30, .00], [.05, .15, .25]], c=[3, 6, 4], g=[.5, .7, .6],
               m=[.0021, .0020, .0022], amp=[.7, .5, .8], peak=[15, 14, 16],
               level=dict(form="jump", sd=.6, tau=2700),
               cm=dict(p=.25, law="poisson", nu=1.5, mix=_mix(.75), delay="exp", scale=.5),
               sil=dict(form="exp", psi0=.15, kappa=120.0)),
    "p2": dict(seed=902, A=[[.55, .05, .00], [.05, .45, .05], [.00, .05, .50]], c=[2.5, 5, 12], g=[.42, .6, .85],
               m=[.0014, .0015, .0014], amp=[.4, .6, .5], peak=[17, 16, 15],
               level=dict(form="logou", sd=.65, tau=3000),
               cm=dict(p=.25, law="geom", nmean=2.5, mix=_mix(.8), delay="unif"),
               sil=dict(form="ramp", psi0=.25, d1=90.0, d2=300.0)),
    "p3": dict(seed=903, A=[[.30, .15, .00], [.20, .35, .00], [.00, .00, .00]], c=[4, 3, 8], g=[.55, .45, .7],
               m=[.0020, .0018, .0032], amp=[.9, .8, .6], peak=[14, 15, 13],
               level=dict(form="semimarkov", sd=.6, tau=1600),
               cm=dict(p=.30, law="fixed", nmax=3, mix=_mix(.6), delay="beta", a=3.0, b=2.0),
               sil=dict(form="logistic", psi0=.1, mid=150.0, width=40.0)),
}


def psi(u, sil):
    """Silence factor at u seconds after a disturbance (vectorised); 1 outside (0, U_SIL]."""
    u = np.asarray(u, float)
    p0 = sil["psi0"]
    if sil["form"] == "exp":
        k = sil["kappa"]
        r = (np.exp(-u / k) - np.exp(-U_SIL / k)) / (1.0 - np.exp(-U_SIL / k))
    elif sil["form"] == "ramp":
        r = np.clip((sil["d2"] - u) / (sil["d2"] - sil["d1"]), 0.0, 1.0)
    else:
        z = lambda x: 1.0 / (1.0 + np.exp((x - sil["mid"]) / sil["width"]))
        r = (z(u) - z(U_SIL)) / (z(0.0) - z(U_SIL))
    v = 1.0 - (1.0 - p0) * np.clip(r, 0.0, 1.0)
    return np.where((u > 0) & (u < U_SIL), v, 1.0)


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev):
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + BURN) / dt)
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(BURN / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def cm_count(rng, cm):
    if cm["law"] == "poisson":
        return 1 + int(rng.poisson(cm["nu"]))
    if cm["law"] == "geom":
        return int(rng.geometric(1.0 / cm["nmean"]))
    return int(rng.integers(1, cm["nmax"] + 1))


def cm_delays(rng, cm, n):
    if cm["delay"] == "exp":
        s = cm["scale"]; span = W_CM - CM_MIN
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-span / s)))
    elif cm["delay"] == "unif":
        x = rng.uniform(0.0, W_CM - CM_MIN, n)
    else:
        x = (W_CM - CM_MIN) * rng.beta(cm["a"], cm["b"], n)
    return CM_MIN + x


def silence_at(t, dist, sil):
    """Product of psi over disturbances strictly before t within U_SIL (dist sorted array)."""
    lo = np.searchsorted(dist, t - U_SIL, side="left")
    hi = np.searchsorted(dist, t, side="left")
    if hi <= lo:
        return 1.0
    return float(np.prod(psi(t - dist[lo:hi], sil)))


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm, sil = spec["cm"], spec["sil"]
    # candidate exogenous calls of every species, with their acceptance probability before silence
    cand_t, cand_i, cand_a = [], [], []
    for i in range(D):
        ts, lv = level_path(rng, spec["level"])
        lam_max = lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        lam = lv[reg] * spec["m"][i] * shape((x % DAY) / 3600.0, spec["amp"][i], spec["peak"][i])
        cand_t.append(x); cand_i.append(np.full(n, i)); cand_a.append(lam / lam_max)
    ct = np.concatenate(cand_t); ci = np.concatenate(cand_i); ca = np.concatenate(cand_a)
    o = np.argsort(ct, kind="stable"); ct, ci, ca = ct[o], ci[o], ca[o]
    uu = rng.uniform(0.0, 1.0, len(ct))
    times, species, cause = [], [], []          # cause: 0 exogenous, 1 co-evoked, 2 response
    dist = []                                   # disturbance times (exogenous calls with >= 1 co-evoked call)
    dstart = 0
    for t0, i, a, u in zip(ct, ci, ca, uu):
        if u >= a:
            continue
        while dstart < len(dist) and t0 - dist[dstart] >= U_SIL:
            dstart += 1
        fac = 1.0
        if dstart < len(dist):
            fac = float(np.prod(psi(t0 - np.asarray(dist[dstart:]), sil)))
        if u >= a * fac:
            continue
        times.append(t0); species.append(int(i)); cause.append(0)
        if rng.uniform() < cm["p"]:
            nf = cm_count(rng, cm)
            regs = rng.choice(D, nf, p=cm["mix"][i])
            for r, dl in zip(regs, cm_delays(rng, cm, nf)):
                if t0 + dl < T_END:
                    times.append(t0 + dl); species.append(int(r)); cause.append(1)
            dist.append(t0)
    dist = np.asarray(dist)
    frontier = list(range(len(times)))
    while frontier:
        nxt = []
        for k in frontier:
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    dls = lomax_delays(rng, spec["c"][j], spec["g"][j], nc)
                    acc = rng.uniform(0.0, 1.0, nc)
                    for dl, ua in zip(dls, acc):
                        tc = tk + dl
                        if tc < T_END and ua < silence_at(tc, dist, sil):
                            times.append(tc); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order], dist


def truth_record(spec, times, species, cause, dist):
    A = np.asarray(spec["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[species == i] == 2).mean()) for i in range(D)],
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(),
        "n_disturbances": int(len(dist)), "silence": spec["sil"],
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "coevoked": spec["cm"],
    }


def write_dataset(folder, times, species):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        for t, r in zip(times, species):
            fh.write(f"{t:.3f},{r}\n")


if __name__ == "__main__":
    name, out = sys.argv[1], Path(sys.argv[2])
    off = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    spec = SPECS[name]
    t, s, c, dist = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * off))
    write_dataset(out, t, s)
    rec = truth_record(spec, t, s, c, dist)
    (out / "truth.json").write_text(json.dumps(rec, indent=1))
    print(name, rec["n_calls"], rec["n_by_species"], "dist", rec["n_disturbances"],
          "rho %.3f" % rec["spectral_radius"], "f", np.round(rec["response_fraction"], 3),
          "co", np.round(rec["coevoked_share"], 3))
