"""Synthetic winter-flock call records with hawk ("seet") alarm calls that silence the flock.

Generative model, per dataset: one autonomous recorder in a winter woodland, three flocking passerine species
s = 0, 1, 2, a continuous record of N_DAYS days, times in seconds from 00:00 (local mean solar time) of day 1.

  1. Hawk alarm calls. Encounters with an aerial predator form an inhomogeneous Poisson process of rate
     r_alarm * day_alarm(hour) (per s), independent of everything else. Each encounter yields one high, thin
     alarm call by species s with probability w_alarm[s]; its peak frequency is drawn from one law G (the same
     for every species, support [ALARM_LO, ALARM_HI] kHz).
  2. Flock silence. After an alarm call at t_a the flock calls less: every non-alarm intensity at time t is
     multiplied by Phi(t) = psi(t - t_last), t_last the latest alarm call before t (Phi = 1 if t - t_last >=
     SPAN or there is none). psi is non-decreasing on (0, SPAN) with psi(0+) = psi0.
  3. Spontaneous calls of species i: intensity m_i * L_i(t) * prof_i(hour) * Phi(t); L_i a hidden mean-1
     activity level (jump / logou / semimarkov), independent between species and of the alarms.
  4. Responses (contact-call answering): every non-alarm call of species j at t_l adds
     Phi(t) * A[i, j] * g_j(t - t_l) to species i, g_j LAT s of latency plus a truncated power law on [0, KW] s. Alarm calls
     neither answer nor are answered. Simulated as Poisson(A[i, j]) candidates per call, each kept with
     probability Phi(candidate time).
  5. Peak frequency of a non-alarm call of species i: drawn from F_i (a mixture of truncated normals on
     [REG_LO, REG_HI] kHz), independent of its time and cause. Recorded to 0.01 kHz.

Truth: A, rho(A) (rounded to 12 decimals), realised response and alarm fractions per species.
"""
import json
import sys
from pathlib import Path

import numpy as np

S = 3
N_DAYS = 24
DAY = 86400.0
T_END = N_DAYS * DAY
KW = 60.0
LAT = 0.3
SPAN = 480.0
REG_LO, REG_HI = 1.5, 8.6
ALARM_LO, ALARM_HI = 6.8, 9.2
WARM = 4 * 3600.0


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


def daylight(h, sr, ss, w=0.6):
    return _sig((h - sr) / w) * _sig((ss - h) / w)


def call_profile(h, p):
    """Daily calling shape (peak about 1): night floor + daylight x (1 + morning and afternoon bumps)."""
    d = daylight(h, p["sr"], p["ss"])
    bump = 1.0 + p["am"] * np.exp(-0.5 * ((h - p["sr"] - 1.0) / 0.9) ** 2) \
        + p["ae"] * np.exp(-0.5 * ((h - p["ss"] + 1.2) / 0.9) ** 2)
    return 0.004 + d * bump


def alarm_profile(h, p):
    return 0.002 + daylight(h, p["sr"], p["ss"])


def psi(u, sil):
    u = np.asarray(u, float)
    if sil["form"] == "exp":
        k = sil["k"]
        r = (np.exp(-u / k) - np.exp(-SPAN / k)) / (1.0 - np.exp(-SPAN / k))
    elif sil["form"] == "ramp":
        r = np.clip((sil["d2"] - u) / (sil["d2"] - sil["d1"]), 0.0, 1.0)
    else:
        z = lambda x: 1.0 / (1.0 + np.exp((x - sil["mid"]) / sil["wid"]))
        r = (z(u) - z(SPAN)) / (z(0.0) - z(SPAN))
    v = 1.0 - (1.0 - sil["psi0"]) * np.clip(r, 0.0, 1.0)
    return np.where((u > 0.0) & (u < SPAN), v, 1.0)


def phi_at(t, alarms, sil):
    """Silence factor at times t given sorted alarm times (latest alarm strictly before t)."""
    t = np.asarray(t, float)
    k = np.searchsorted(alarms, t, side="left") - 1
    u = np.where(k >= 0, t - alarms[np.maximum(k, 0)], np.inf)
    return np.where(k >= 0, psi(np.where(np.isfinite(u), u, SPAN + 1.0), sil), 1.0)


def lomax(rng, c, g, n):
    """Answer delays: latency LAT plus a truncated Lomax draw on [0, KW] (inverse CDF)."""
    z = 1.0 - (1.0 + KW / c) ** (-g)
    return LAT + c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def level(rng, lev):
    """Piecewise-constant mean-1 level on [0, T_END): (breakpoints, values)."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int((T_END + WARM) / dt)
        a = np.exp(-dt / tau)
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        skip = int(WARM / dt)
        return np.arange(n - skip) * dt, np.exp(x[skip:] - 0.5 * sd * sd)
    ts = [-WARM]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def trunc_normal(rng, mu, sd, lo, hi, n):
    out = np.empty(0)
    while len(out) < n:
        x = rng.normal(mu, sd, 2 * (n - len(out)) + 8)
        out = np.r_[out, x[(x >= lo) & (x <= hi)]]
    return out[:n]


def marks_mixture(rng, comps, lo, hi, n):
    w = np.array([c[0] for c in comps], float)
    k = rng.choice(len(comps), n, p=w / w.sum())
    out = np.empty(n)
    for j, (_, mu, sd) in enumerate(comps):
        sel = k == j
        out[sel] = trunc_normal(rng, mu, sd, lo, hi, int(sel.sum()))
    return out


def thinned_poisson(rng, rate_fn, rmax):
    n = rng.poisson(rmax * T_END)
    x = np.sort(rng.uniform(0.0, T_END, n))
    keep = rng.uniform(0.0, rmax, n) < rate_fn(x)
    return x[keep]


def simulate(sp, rng):
    A = np.asarray(sp["A"], float)
    sil, pr = sp["sil"], sp["day"]
    al = sp["alarm"]
    # 1. alarms
    ra = al["rate_h"] / 3600.0
    at = thinned_poisson(rng, lambda x: ra * alarm_profile((x % DAY) / 3600.0, pr), ra * 1.002)
    a_sp = rng.choice(S, len(at), p=np.asarray(al["w"]) / np.sum(al["w"]))
    a_mk = trunc_normal(rng, al["mu"], al["sd"], ALARM_LO, ALARM_HI, len(at))
    # 3. spontaneous calls
    times, spec, cause = [at], [a_sp], [np.full(len(at), 1)]          # cause 0 spont, 1 alarm, 2 response
    for i in range(S):
        ts, lv = level(rng, sp["level"])
        pi = dict(pr, am=sp["am"][i], ae=sp["ae"][i])
        hgrid = np.linspace(0, 24, 4801)
        rmax = sp["m"][i] * lv.max() * call_profile(hgrid, pi).max() * 1.01

        def rate(x, ts=ts, lv=lv, pi=pi, i=i):
            return sp["m"][i] * lv[np.searchsorted(ts, x, side="right") - 1] * call_profile((x % DAY) / 3600.0, pi)

        x = thinned_poisson(rng, rate, rmax)
        x = x[rng.uniform(0.0, 1.0, len(x)) < phi_at(x, at, sil)]
        times.append(x); spec.append(np.full(len(x), i)); cause.append(np.zeros(len(x), int))
    # 4. responses, generation by generation
    gt = np.concatenate(times[1:]); gs = np.concatenate(spec[1:])
    while len(gt):
        nt, ns = [], []
        for j in range(S):
            par = gt[gs == j]
            for i in range(S):
                nc = rng.poisson(A[i, j], len(par))
                tot = int(nc.sum())
                if not tot:
                    continue
                tc = np.repeat(par, nc) + lomax(rng, sp["c"][j], sp["g"][j], tot)
                tc = tc[tc < T_END]
                tc = tc[rng.uniform(0.0, 1.0, len(tc)) < phi_at(tc, at, sil)]
                nt.append(tc); ns.append(np.full(len(tc), i))
        gt = np.concatenate(nt) if nt else np.empty(0)
        gs = np.concatenate(ns) if ns else np.empty(0, int)
        times.append(gt); spec.append(gs); cause.append(np.full(len(gt), 2))
    t = np.concatenate(times); s = np.concatenate(spec).astype(int); cz = np.concatenate(cause).astype(int)
    # 5. peak frequencies
    mk = np.empty(len(t))
    isal = cz == 1
    mk[isal] = np.concatenate([a_mk])
    for i in range(S):
        sel = (~isal) & (s == i)
        mk[sel] = marks_mixture(rng, sp["reg"][i], REG_LO, REG_HI, int(sel.sum()))
    t = np.round(t, 3); mk = np.round(mk, 2)
    o = np.lexsort((s, t))
    return t[o], s[o], mk[o], cz[o]


def truth(sp, t, s, mk, cz):
    A = np.asarray(sp["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "response_fraction": [float((cz[s == i] == 2).mean()) for i in range(S)],
        "alarm_fraction": [float((cz[s == i] == 1).mean()) for i in range(S)],
        "n_calls": int(len(t)), "n_by_species": np.bincount(s, minlength=S).tolist(),
        "n_alarms": int((cz == 1).sum()), "seed": sp["seed"],
    }


def write(folder, t, s, mk):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / "record.csv", "w", newline="\n") as fh:
        fh.write(f"start,end\n0.000,{T_END:.3f}\n")
    with open(folder / "calls.csv", "w", newline="\n") as fh:
        fh.write("time,species,peak_khz\n")
        for a, b, c in zip(t, s, mk):
            fh.write(f"{a:.3f},{b},{c:.2f}\n")


if __name__ == "__main__":
    from specs import SPECS
    name, out, off = sys.argv[1], sys.argv[2], int(sys.argv[3])
    sp = SPECS[name]
    t, s, mk, cz = simulate(sp, np.random.default_rng(sp["seed"] + 1000 * off))
    write(out, t, s, mk)
    rec = truth(sp, t, s, mk, cz)
    np.save(Path(out) / "cause.npy", cz)
    with open(Path(out) / "truth.json", "w") as fh:
        json.dump(rec, fh, indent=1)
    print(name, off, rec["n_calls"], rec["n_by_species"], rec["n_alarms"], np.round(rec["response_fraction"], 3),
          np.round(rec["alarm_fraction"], 3), round(rec["spectral_radius"], 3))
