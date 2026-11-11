"""Synthetic winter call records for hawk-alarm-silence (development and hidden datasets, with ground truth).

Story. One autonomous recorder in a mixed wood (deciduous trees with some conifers) at 51 N, 24 consecutive days
from 10 December; times are seconds from 00:00 local mean solar time of 10 December, recorded to the millisecond.
A resident mixed-species winter flock of three tit-like species forages through the wood. A detector logs every
call with a species label and its peak frequency in kHz (two decimals).

Model.
  * Daylight. Sunrise, sunset and civil twilight (sun 6 degrees below the horizon) are computed for each date at
    51 N (NOAA approximation): sunrise 07:52-08:03, sunset 15:54-16:04 over the record. Nothing is recorded
    between the end of civil dusk and the start of civil dawn (the flock roosts).
  * Flock level. M(t), the flock's presence near the recorder, mean 1, shared by the three
    species, exogenous (independent of every call), one of three forms with log-sd sd and time scale tau:
      jump        a fresh log-normal value at the points of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau) on a 10-s grid
      semimarkov  gamma(shape 3) regimes of mean length tau, a fresh log-normal value per regime
    started stationary four hours before the record.
  * Hawk-alarm events (raptor sightings, many of them false alarms). Poisson with rate r * M(t) * day(t) per second (day(t) the daylight window below, zero in
    the dark): an event is recorded only while the flock is near. Each event starts with one high, thin
    "seet" alarm call; every seet call is relayed by Poisson(mu) further seet calls at delays drawn from a law on
    [0.2, 3] s (a scaled beta), each relay again relayed (branching). Seet calls converge between species, so the
    detector's species label of a seet call is drawn from probabilities w, independently of its caller (also drawn
    from w); the
    peak frequency of every seet call follows one flat-topped law per dataset (uniform on [mean - 1.0, mean + 0.8]
    kHz blurred by a normal of sd 0.15 kHz, on [6.8, 9.2] kHz), the same form as the high contact calls.
  * Silence (freezing). Every non-seet intensity at time t is multiplied by Phi(t) = psi(t - t_a), t_a the latest
    seet call before t (Phi = 1 if there is none within SPAN = 900 s). psi(u) = 1 - (1 - psi0) * r(u), r from 1 at
    u = 0 to 0 at u = SPAN: truncated exponential (scale k), ramp (full depth to d1, linear to d2) or logistic
    (midpoint mid, width wid). The same curve after every seet call. Seet calls are not silenced.
  * Spontaneous contact calls of species i: m_i * M(t) * shape_i(t) * Phi(t); shape_i is zero outside civil
    twilight and inside it the daylight window (logistic edges of width 0.35 h centred at sunrise and sunset)
    times a morning peak about 1 h after sunrise and a smaller afternoon peak about 1.2 h before sunset.
  * Responses (contagious calling: hearing a call raises calling for minutes). Every recorded call of species j at
    t_l (a seet call by the species of its latent caller) evokes Poisson(A[i][j]) candidate responses of species i at
    t_l + 0.3 s + D, D from the truncated Lomax density proportional to (1 + D / c_j)^-(1 + g_j) on [0, 480] s; a
    candidate at time t is kept with probability Phi(t) * 1[t inside civil twilight]. Answers are answered in turn.
    Seet calls never answer; answers to a seet call fall in the freeze it starts.
  * Peak frequency of a non-seet call of species i: drawn from F_i, a mixture of a truncated normal (low calls)
    and a flat-topped high-call component (uniform on [a, b] blurred by a normal of sd 0.15 kHz), on [1.5, 9.0] kHz,
    independent of its time and cause.

Ground truth per dataset: A (generating) and its spectral radius (12 decimals), the realised share of answers
among each label's recorded calls, the realised share of seet calls among all recorded calls, and the silence
deficit integral_0^SPAN (1 - psi(u)) du in seconds (fine-grid trapezoid). Nothing is fitted. All randomness comes
from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
  python generate_data.py <out_dir> --only NAME --seed-offset K [--cause]     (validation realisations)
"""
import json
import sys
from pathlib import Path

import numpy as np

S = 3
N_DAYS = 24
FIRST_DOY = 344
LAT_DEG = 51.0
DAY = 86400.0
T_END = N_DAYS * DAY
LATENCY = 0.3
KW = 480.0
SPAN = 900.0
REG = (1.5, 9.0)
SEET = (6.8, 9.2)
RELAY = (0.2, 3.0)
WARM = 4 * 3600.0
EDGE = 0.35
BLUR = 0.15

# regular-call peak frequency: ((weight, mean, sd) low normal, (weight, a, b) flat high component)
M_A = ((0.86, 3.4, 0.6), (0.14, 6.9, 8.7))
M_B = ((0.78, 4.6, 0.7), (0.22, 7.0, 8.8))
M_C = ((0.72, 5.6, 0.6), (0.28, 6.9, 8.9))
M_D = ((0.88, 3.0, 0.5), (0.12, 7.1, 8.7))
M_E = ((0.74, 5.0, 0.8), (0.26, 7.0, 8.6))
M_F = ((0.66, 6.0, 0.5), (0.34, 6.9, 8.9))

SPECS = {
    "dev/dataset_1": dict(seed=711, A=((.45, .10, .00), (.10, .40, .05), (.00, .12, .45)), c=(12.8, 14.0, 10.8), g=(0.55, 0.52, 0.60), m=(.0062, .0060, .0064), am=(1.0, .8, 1.2), ae=(.5, .4, .6),
                          level=dict(form="jump", sd=.80, tau=6500), marks=(M_A, M_B, M_C),
                          alarm=dict(r=3.0, mu=0.6, rb=(2.0, 3.0), w=(.25, .30, .45), mean=8.0),
                          sil=dict(form="exp", psi0=.08, k=400.0)),
    "dev/dataset_2": dict(seed=712, A=((.50, .05, .05), (.05, .45, .10), (.10, .05, .45)), c=(13.2, 11.6, 15.0), g=(0.50, 0.60, 0.55), m=(.0060, .0062, .0058), am=(.8, 1.0, .7), ae=(.6, .5, .4),
                          level=dict(form="logou", sd=.78, tau=8000), marks=(M_C, M_D, M_B),
                          alarm=dict(r=3.0, mu=0.65, rb=(1.5, 2.5), w=(.4, .2, .4), mean=7.9),
                          sil=dict(form="ramp", psi0=.12, d1=170.0, d2=470.0)),
    "dev/dataset_3": dict(seed=713, A=((.45, .10, .00), (.05, .40, .05), (.15, .10, .50)), c=(14.4, 10.0, 12.4), g=(0.52, 0.58, 0.50), m=(.0064, .0066, .0062), am=(1.2, 1.2, .9), ae=(.4, .4, .5),
                          level=dict(form="semimarkov", sd=.80, tau=6500), marks=(M_B, M_F, M_A),
                          alarm=dict(r=3.5, mu=0.7, rb=(2.5, 2.5), w=(.3, .4, .3), mean=8.1),
                          sil=dict(form="logistic", psi0=.06, mid=270.0, wid=55.0)),
    "hidden/dataset_1": dict(seed=7101, A=((.50, .05, .10), (.05, .45, .05), (.10, .05, .45)), c=(12.0, 14.0, 10.4), g=(0.55, 0.50, 0.60), m=(.0062, .0060, .0064), am=(1.1, .7, 1.0), ae=(.5, .5, .4),
                             level=dict(form="jump", sd=.80, tau=6000), marks=(M_D, M_C, M_E),
                             alarm=dict(r=3.0, mu=0.6, rb=(2.0, 2.0), w=(.35, .35, .3), mean=8.0),
                             sil=dict(form="exp", psi0=.10, k=420.0)),
    "hidden/dataset_2": dict(seed=7102, A=((.45, .05, .00), (.05, .40, .05), (.00, .05, .45)), c=(14.0, 12.8, 15.0), g=(0.50, 0.58, 0.55), m=(.0063, .0066, .0060), am=(.7, .9, .8), ae=(.4, .6, .5),
                             level=dict(form="logou", sd=.80, tau=7200), marks=(M_E, M_A, M_F),
                             alarm=dict(r=2.8, mu=0.65, rb=(1.5, 3.0), w=(.3, .2, .5), mean=8.1),
                             sil=dict(form="ramp", psi0=.15, d1=180.0, d2=450.0)),
    "hidden/dataset_3": dict(seed=7103, A=((.45, .10, .00), (.10, .50, .05), (.00, .10, .40)), c=(13.6, 11.2, 12.0), g=(0.52, 0.50, 0.62), m=(.0064, .0060, .0080), am=(1.3, 1.0, .8), ae=(.5, .3, .6),
                             level=dict(form="semimarkov", sd=.78, tau=6000), marks=(M_F, M_B, M_D),
                             alarm=dict(r=3.5, mu=0.75, rb=(3.0, 2.0), w=(.4, .3, .3), mean=7.9),
                             sil=dict(form="logistic", psi0=.05, mid=290.0, wid=60.0)),
    "hidden/dataset_4": dict(seed=7104, A=((.40, .05, .10), (.05, .45, .00), (.10, .00, .50)), c=(10.4, 14.4, 12.8), g=(0.60, 0.52, 0.50), m=(.0066, .0064, .0062), am=(1.0, 1.0, 1.0), ae=(.5, .5, .5),
                             level=dict(form="jump", sd=.78, tau=8000), marks=(M_C, M_E, M_A),
                             alarm=dict(r=3.5, mu=0.7, rb=(2.0, 2.5), w=(.5, .2, .3), mean=7.8),
                             sil=dict(form="ramp", psi0=.05, d1=150.0, d2=430.0)),
    "hidden/dataset_5": dict(seed=7105, A=((.45, .10, .00), (.10, .40, .10), (.00, .10, .45)), c=(15.0, 9.6, 13.2), g=(0.50, 0.62, 0.54), m=(.0062, .0062, .0060), am=(.6, 1.1, 1.3), ae=(.3, .6, .7),
                             level=dict(form="logou", sd=.78, tau=9000), marks=(M_B, M_F, M_E),
                             alarm=dict(r=2.5, mu=0.6, rb=(2.5, 3.0), w=(.3, .4, .3), mean=8.2),
                             sil=dict(form="exp", psi0=.18, k=450.0)),
    "hidden/dataset_6": dict(seed=7106, A=((.45, .15, .00), (.00, .40, .15), (.15, .00, .45)), c=(12.4, 14.8, 11.6), g=(0.56, 0.50, 0.58), m=(.0060, .0060, .0060), am=(1.0, 1.0, 1.0), ae=(.5, .5, .5),
                             level=dict(form="semimarkov", sd=.80, tau=7000), marks=(M_A, M_C, M_F),
                             alarm=dict(r=3.0, mu=0.65, rb=(2.0, 3.0), w=(.3, .3, .4), mean=8.0),
                             sil=dict(form="logistic", psi0=.10, mid=320.0, wid=70.0)),
}


def _logistic(x):
    return 0.5 * (1.0 + np.tanh(0.5 * x))


def sun_hours(day_index):
    """(sunrise, sunset, civil dawn, civil dusk) in local mean solar hours for record day day_index (array)."""
    doy = (FIRST_DOY - 1 + np.asarray(day_index)) % 365 + 1
    g = 2.0 * np.pi / 365.0 * (doy - 1)
    eot = 229.18 * (0.000075 + 0.001868 * np.cos(g) - 0.032077 * np.sin(g) - 0.014615 * np.cos(2 * g)
                    - 0.040849 * np.sin(2 * g))
    dec = (0.006918 - 0.399912 * np.cos(g) + 0.070257 * np.sin(g) - 0.006758 * np.cos(2 * g)
           + 0.000907 * np.sin(2 * g) - 0.002697 * np.cos(3 * g) + 0.00148 * np.sin(3 * g))
    lat = np.radians(LAT_DEG)
    out = []
    for zen in (90.833, 96.0):
        ha = np.degrees(np.arccos(np.cos(np.radians(zen)) / (np.cos(lat) * np.cos(dec)) - np.tan(lat) * np.tan(dec)))
        out += [12.0 - ha / 15.0 - eot / 60.0, 12.0 + ha / 15.0 - eot / 60.0]
    return out[0], out[1], out[2], out[3]


def day_window(t):
    """Daylight window at times t (s): zero outside civil twilight, logistic edges at sunrise and sunset."""
    t = np.asarray(t, float)
    d = np.floor(t / DAY).astype(int)
    h = (t - d * DAY) / 3600.0
    sr, ss, cd, ck = sun_hours(d)
    w = _logistic((h - sr) / EDGE) * _logistic((ss - h) / EDGE)
    return np.where((h >= cd) & (h < ck), w, 0.0), h, sr, ss


def active(t):
    t = np.asarray(t, float)
    d = np.floor(t / DAY).astype(int)
    h = (t - d * DAY) / 3600.0
    _, _, cd, ck = sun_hours(d)
    return (h >= cd) & (h < ck)


def call_shape(t, sp, i):
    w, h, sr, ss = day_window(t)
    bumps = (1.0 + sp["am"][i] * np.exp(-0.5 * ((h - sr - 1.0) / 0.9) ** 2)
             + sp["ae"][i] * np.exp(-0.5 * ((h - ss + 1.2) / 0.9) ** 2))
    return w * bumps


def recovery(u, sil):
    """psi(u) for u in (0, SPAN); 1 elsewhere."""
    u = np.asarray(u, float)
    v = np.clip(u, 0.0, SPAN)
    if sil["form"] == "exp":
        k = sil["k"]
        r = (np.exp(-v / k) - np.exp(-SPAN / k)) / (1.0 - np.exp(-SPAN / k))
    elif sil["form"] == "ramp":
        r = np.clip((sil["d2"] - v) / (sil["d2"] - sil["d1"]), 0.0, 1.0)
    else:
        z = lambda w: _logistic((sil["mid"] - w) / sil["wid"])
        r = (z(v) - z(SPAN)) / (z(0.0) - z(SPAN))
    out = 1.0 - (1.0 - sil["psi0"]) * np.clip(r, 0.0, 1.0)
    return np.where((u > 0.0) & (u < SPAN), out, 1.0)


def deficit(sil):
    u = np.linspace(0.0, SPAN, 900001)
    return float(np.trapz(1.0 - recovery(np.maximum(u, 1e-9), sil), u))


def silence_at(t, seet_t, sil):
    t = np.asarray(t, float)
    k = np.searchsorted(seet_t, t, side="left") - 1
    since = np.where(k >= 0, t - seet_t[np.maximum(k, 0)], SPAN)
    return recovery(since, sil)


def answer_delay(rng, c, g, n):
    z = 1.0 - (1.0 + KW / c) ** (-g)
    return LATENCY + c * ((1.0 - rng.random(n) * z) ** (-1.0 / g) - 1.0)


def flock_level(rng, lev):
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
    edges = [-WARM]
    while edges[-1] < T_END:
        edges.append(edges[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    edges = np.asarray(edges[:-1])
    vals = np.exp(sd * rng.normal(0.0, 1.0, len(edges)) - 0.5 * sd * sd)
    first = np.searchsorted(edges, 0.0, side="right") - 1
    edges, vals = edges[first:].copy(), vals[first:]
    edges[0] = 0.0
    return edges, vals


def truncnorm(rng, mu, sd, lo, hi, n):
    got = np.empty(0)
    while len(got) < n:
        x = rng.normal(mu, sd, 2 * (n - len(got)) + 16)
        got = np.r_[got, x[(x >= lo) & (x <= hi)]]
    return got[:n]


def regular_marks(rng, comps, n):
    (w1, mu, sd), (w2, a, b) = comps
    high = rng.random(n) < w2 / (w1 + w2)
    out = np.empty(n)
    out[~high] = truncnorm(rng, mu, sd, REG[0], REG[1], int((~high).sum()))
    nh = int(high.sum())
    got = np.empty(0)
    while len(got) < nh:
        x = rng.uniform(a, b, 2 * (nh - len(got)) + 16) + rng.normal(0.0, BLUR, 2 * (nh - len(got)) + 16)
        got = np.r_[got, x[(x >= REG[0]) & (x <= REG[1])]]
    out[high] = got[:nh]
    return out


def thinned(rng, rate, top):
    x = np.sort(rng.uniform(0.0, T_END, rng.poisson(top * T_END)))
    return x[rng.uniform(0.0, top, len(x)) < rate(x)]


def simulate(sp, rng):
    """times, labels, peak frequencies, causes (0 spontaneous, 1 seet call, 2 answer), sorted by time."""
    A = np.asarray(sp["A"], float)
    sil, al = sp["sil"], sp["alarm"]
    edges, vals = flock_level(rng, sp["level"])
    lev = lambda x: vals[np.searchsorted(edges, x, side="right") - 1]
    ra = al["r"] / 3600.0
    enc = thinned(rng, lambda x: ra * lev(x) * day_window(x)[0], ra * vals.max() * 1.001)
    seet, gen = [enc], enc
    while len(gen):
        k = rng.poisson(al["mu"], len(gen))
        nxt = np.repeat(gen, k) + RELAY[0] + (RELAY[1] - RELAY[0]) * rng.beta(al["rb"][0], al["rb"][1], int(k.sum()))
        nxt = nxt[nxt < T_END]
        seet.append(nxt)
        gen = nxt
    seet_t = np.sort(np.concatenate(seet))
    seet_s = rng.choice(S, len(seet_t), p=np.asarray(al["w"]) / np.sum(al["w"]))
    # the caller of a seet call (latent) is drawn independently of the detector's label, with the same probabilities
    seet_caller = rng.choice(S, len(seet_t), p=np.asarray(al["w"]) / np.sum(al["w"]))
    seet_x = np.empty(0)
    while len(seet_x) < len(seet_t):
        m = 2 * (len(seet_t) - len(seet_x)) + 16
        x = rng.uniform(al["mean"] - 1.0, al["mean"] + 0.8, m) + rng.normal(0.0, BLUR, m)
        seet_x = np.r_[seet_x, x[(x >= SEET[0]) & (x <= SEET[1])]]
    seet_x = seet_x[:len(seet_t)]
    parts_t, parts_s = [], []
    probe = np.arange(0.0, DAY, 30.0)
    for i in range(S):
        top = sp["m"][i] * vals.max() * float(call_shape(probe, sp, i).max()) * 1.01

        def rate(x, i=i):
            return sp["m"][i] * lev(x) * call_shape(x, sp, i)

        x = thinned(rng, rate, top)
        x = x[rng.random(len(x)) < silence_at(x, seet_t, sil)]
        parts_t.append(x); parts_s.append(np.full(len(x), i))
    causes = [np.zeros(len(p), int) for p in parts_t]
    # every recorded call evokes responses by its species' column; a seet call by the column of its latent caller
    # (its responses fall in the freeze it starts and are mostly suppressed)
    gen_t, gen_s = np.concatenate([seet_t] + parts_t), np.concatenate([seet_caller] + parts_s).astype(int)
    while len(gen_t):
        nt, ns = [], []
        for j in range(S):
            par = gen_t[gen_s == j]
            for i in range(S):
                k = rng.poisson(A[i, j], len(par))
                if not k.sum():
                    continue
                tc = np.repeat(par, k) + answer_delay(rng, sp["c"][j], sp["g"][j], int(k.sum()))
                tc = tc[tc < T_END]
                tc = tc[rng.random(len(tc)) < silence_at(tc, seet_t, sil) * active(tc)]
                nt.append(tc); ns.append(np.full(len(tc), i))
        gen_t = np.concatenate(nt) if nt else np.empty(0)
        gen_s = np.concatenate(ns).astype(int) if ns else np.empty(0, int)
        parts_t.append(gen_t); parts_s.append(gen_s); causes.append(np.full(len(gen_t), 2))
    t = np.concatenate([seet_t] + parts_t)
    s = np.concatenate([seet_s] + parts_s).astype(int)
    cause = np.concatenate([np.ones(len(seet_t), int)] + causes)
    x = np.empty(len(t))
    x[cause == 1] = seet_x
    for i in range(S):
        sel = (cause != 1) & (s == i)
        x[sel] = regular_marks(rng, sp["marks"][i], int(sel.sum()))
    t = np.round(t, 3); x = np.round(x, 2)
    order = np.lexsort((s, t))
    return t[order], s[order], x[order], cause[order], len(enc)


def truth_of(sp, t, s, x, cause, n_enc):
    A = np.asarray(sp["A"], float)
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": round(float(np.max(np.abs(np.linalg.eigvals(A)))), 12),
        "response_fraction": [float((cause[s == i] == 2).mean()) for i in range(S)],
        "alarm_share": float((cause == 1).mean()),
        "silence_deficit": round(deficit(sp["sil"]), 6),
        "n_calls": int(len(t)), "n_by_label": np.bincount(s, minlength=S).tolist(),
        "n_seet": int((cause == 1).sum()), "n_encounters": int(n_enc), "seed": sp["seed"],
        "spec": {k: v for k, v in sp.items() if k != "seed"},
    }


def write_dataset(folder, t, s, x, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species,peak_khz\n")
        for a, b, c in zip(t, s, x):
            fh.write(f"{a:.3f},{b},{c:.2f}\n")


def run_one(name, out_dir, offset, keep_cause=False):
    sp = SPECS[name]
    t, s, x, cause, ne = simulate(sp, np.random.default_rng(sp["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, t, s, x)
    rec = truth_of(sp, t, s, x, cause, ne)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    if keep_cause:
        np.save(out / "cause.npy", cause)
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden, dev = {}, {}
    for name, sp in SPECS.items():
        t, s, x, cause, ne = simulate(sp, np.random.default_rng(sp["seed"]))
        kind, ds = name.split("/")
        rec = truth_of(sp, t, s, x, cause, ne)
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, t, s, x)
            dev[ds] = rec
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, t, s, x, prefix="hidden_")
            hidden[ds] = rec
        print(f"{name:18s} calls={rec['n_calls']:6d} seet={rec['n_seet']:5d} rho={rec['spectral_radius']:.3f} "
              f"f={np.round(rec['response_fraction'], 3)} alarm={rec['alarm_share']:.4f} "
              f"deficit={rec['silence_deficit']:.1f}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    opts = {}
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag); opts[flag] = args[k + 1]; del args[k:k + 2]
    keep = "--cause" in args
    if keep:
        args.remove("--cause")
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K [--cause]]")
    if "--only" in opts:
        r = run_one(opts["--only"], args[0], int(opts.get("--seed-offset", "0")), keep)
        print(opts["--only"], r["n_calls"], r["n_seet"], r["n_encounters"], np.round(r["response_fraction"], 3),
              round(r["alarm_share"], 4), r["silence_deficit"])
    else:
        main(args[0], opts.get("--dev-truth"))
