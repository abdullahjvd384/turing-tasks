"""Synthetic passive-acoustic call records for audience-salience (task #404488).

Generative model (per dataset: three calling species i = 0, 1, 2 at one autonomous recorder, a continuous record of
30 days, call onsets in seconds from 00:00 of the first day, millisecond resolution):

  * Exogenous calls of species i (calls not evoked by an earlier call): a Cox process with intensity
        L_i(t) * base_i * day_shape(hour; sunrise_i, sunset_i, dawn and evening peaks)   (near-silent nights)
    where L_i is a hidden activity level, mean 1, independent between species and of everything else. Its form
    differs between datasets:
      jump        a fresh log-normal value at the epochs of a Poisson process (mean spacing tau)
      semimarkov  regimes of gamma(shape 3) length with mean tau, a fresh log-normal value per regime
      logou       exp(X - sd^2 / 2), X a stationary Ornstein-Uhlenbeck process (sd, correlation time tau),
                  simulated exactly in continuous time inside the thinning (no time grid)
    Every form satisfies corr(L_i(t), L_i(t + u)) >= 1 - u / 1200 for all u >= 0 (jump / semimarkov: the
    correlation is P(no new regime within u) >= 1 - u / tau with tau >= 1500; logou: the correlation is convex in u
    with slope kappa / tau at 0, kappa = sd^2 e^{sd^2} / (e^{sd^2} - 1), and tau >= 1200 kappa).
  * Co-evoked calls: with probability p_cm the stimulus behind an exogenous call evokes n >= 1 further calls at
    delays in [0.2, 2] s; the law of n, the species mix (row of a mixing matrix chosen by the species of the
    exogenous call) and the delay shape differ between datasets. They are not responses.
  * Salience PAIR: every call (whatever its cause) carries (x, y), drawn independently of everything else from one
    joint law per dataset with E[x] = E[y] = 1 and support in [0, 8]^2. x scales the responses of the call's own
    species (conspecific responses), y those of each of the two other species (heterospecific responses).
    The law is a finite mixture of components; in a component x = ax * Fx and y = ay * Fy with mean-1 factors that
    are independent ("ind") or one shared factor ("com", Fx = Fy). A factor is the constant 1 or
    Beta(a, b) * (a + b) / a. Every moment used below is exact (closed form).
  * Vocal responses: a call of species j with pair (x, y) evokes Poisson(A[j][j] x) calls of species j and
    Poisson(A[i][j] y) calls of each species i != j, at delays d + s, d the reply floor (D_CON = 1.2 s for its own
    species, D_HET = 0.3 s for the others) and s from the Lomax density proportional to (1 + s / c_j)^(-(1 + gamma_j))
    truncated to d + s <= 600 s.
    Calls after the end of the record are not recorded; no call exists before time 0.

The simulation uses the cluster representation, so every call carries its cause. Ground truth per dataset: the
generating A (expected responses per call, since E x = E y = 1), its spectral radius, the realised response
fraction of every species, and Var(x), Var(y), corr(x, y) of the generating law. Nothing is fitted. All randomness
comes from fixed per-dataset seeds; with numpy 1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json
  python generate_data.py <out_dir> --only NAME [--seed-offset K]
      one specification with seed + 1000 K, written as a development-style folder with truth.json
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

D = 3
N_DAYS = 30
DAY = 86400.0
T_END = N_DAYS * DAY
L_CUT = 600.0
W_CM = 2.0
CM_MIN = 0.2
D_CON = 1.2            # reply floor of conspecific responses (s): perception, end of the song, refractoriness
D_HET = 0.3            # reply floor of heterospecific responses (s): perception and motor latency
BURN = 3 * 3600.0
SAL_MAX = 8.0
OU_CAP_SD = 7.0


def _mix(d):
    o = (1.0 - d) / 2.0
    return [[d, o, o], [o, d, o], [o, o, d]]


# ---------------------------------------------------------------- salience pair laws (exact moments)
def factor_moment(f, r):
    """E[F^r] of a mean-1 factor: ("one",) or ("beta", a, b) meaning Beta(a, b) * (a + b) / a."""
    if f[0] == "one":
        return 1.0
    a, b = f[1], f[2]
    s = (a + b) / a
    v = s ** r
    for k in range(r):
        v *= (a + k) / (a + b + k)
    return v


def factor_max(f):
    return 1.0 if f[0] == "one" else (f[1] + f[2]) / f[1]


def factor_draw(rng, f, n):
    if f[0] == "one":
        return np.ones(n)
    a, b = f[1], f[2]
    return rng.beta(a, b, n) * (a + b) / a


def normalised(sal):
    """Components with the scales rescaled so that E[x] = E[y] = 1 (exact)."""
    comps = sal["comp"]
    w = np.array([c[0] for c in comps], float)
    assert abs(w.sum() - 1.0) < 1e-12, "component weights must sum to 1"
    ex = sum(c[0] * c[2] for c in comps)
    ey = sum(c[0] * c[4] for c in comps)
    out = []
    for c in comps:
        kind, wt, ax, fx, ay, fy = c[1], c[0], c[2] / ex, c[3], c[4] / ey, c[5]
        if kind == "com":
            assert fx == fy, "a shared factor must be the same for x and y"
        out.append((wt, kind, ax, fx, ay, fy))
    return out


def salience_moments(sal):
    comps = normalised(sal)
    m = {}
    for r in (1, 2, 4):
        m[f"x{r}"] = sum(w * ax ** r * factor_moment(fx, r) for w, k, ax, fx, ay, fy in comps)
        m[f"y{r}"] = sum(w * ay ** r * factor_moment(fy, r) for w, k, ax, fx, ay, fy in comps)
    m["xy"] = sum(w * ax * ay * (factor_moment(fx, 2) if k == "com" else 1.0) for w, k, ax, fx, ay, fy in comps)
    vx, vy = m["x2"] - 1.0, m["y2"] - 1.0
    cov = m["xy"] - 1.0
    return dict(var_con=vx, var_het=vy, cov=cov, corr=cov / math.sqrt(vx * vy),
                kurt_con=m["x4"] / m["x2"] ** 2, kurt_het=m["y4"] / m["y2"] ** 2,
                max_con=max(ax * factor_max(fx) for w, k, ax, fx, ay, fy in comps),
                max_het=max(ay * factor_max(fy) for w, k, ax, fx, ay, fy in comps),
                mean_con=m["x1"], mean_het=m["y1"])


def salience_draw(rng, sal, n):
    comps = normalised(sal)
    w = np.array([c[0] for c in comps])
    k = rng.choice(len(comps), size=n, p=w)
    x = np.empty(n); y = np.empty(n)
    for ci, (wt, kind, ax, fx, ay, fy) in enumerate(comps):
        sel = np.nonzero(k == ci)[0]
        if len(sel) == 0:
            continue
        if kind == "com":
            f = factor_draw(rng, fx, len(sel))
            x[sel] = ax * f; y[sel] = ay * f
        else:
            x[sel] = ax * factor_draw(rng, fx, len(sel)); y[sel] = ay * factor_draw(rng, fy, len(sel))
    return x, y


# ---------------------------------------------------------------- specifications
# A: response matrix (rows: responding species, columns: evoking species); c, g: Lomax scale (s) and tail exponent
# per evoking species; base: exogenous base rate per s; shape: (sunrise, sunset, dawn-peak and evening-peak amplitudes) of the daily shape; level: form, sd, tau (s);
# cm: co-evoked law; sal: salience-pair law (components (weight, kind, ax, Fx, ay, Fy), rescaled to means 1).
_B = lambda a, b: ("beta", a, b)
_ONE = ("one",)
# salience-pair laws (exact moments in solution/evidence/facts.txt)
_LAW = {
    # call kinds: songs draw rivals, alarms draw other species, contact calls draw little
    "kinds_soft": dict(comp=[(0.35, "ind", 1.0, _B(1.5, 3.0), 0.25, _ONE),
                             (0.30, "ind", 0.2, _ONE, 1.0, _B(1.0, 2.0)),
                             (0.35, "com", 0.25, _B(2.0, 6.0), 0.25, _B(2.0, 6.0))]),
    "kinds_strong": dict(comp=[(0.40, "ind", 1.0, _B(2.0, 2.0), 0.08, _ONE),
                               (0.36, "ind", 0.12, _ONE, 1.0, _B(2.0, 3.0)),
                               (0.24, "ind", 0.05, _ONE, 0.05, _ONE)]),
    "kinds_skew": dict(comp=[(0.25, "ind", 1.0, _B(1.2, 1.5), 0.1, _ONE),
                             (0.40, "ind", 0.1, _ONE, 1.0, _B(1.2, 2.0)),
                             (0.35, "ind", 0.3, _B(2.0, 2.0), 0.15, _ONE)]),
    # unrelated audiences
    "indep": dict(comp=[(1.0, "ind", 1.0, _B(0.5, 3.5), 1.0, _B(0.4, 1.6))]),
    "indep_mix": dict(comp=[(0.5, "ind", 1.0, _B(0.7, 2.0), 1.0, _B(0.6, 1.8)),
                            (0.5, "ind", 0.35, _ONE, 1.0, _B(0.5, 2.5))]),
    # loudness / caller status shared by both audiences
    "loud_part": dict(comp=[(0.5, "com", 1.0, _B(0.5, 2.5), 1.0, _B(0.5, 2.5)),
                            (0.5, "ind", 1.0, _B(0.6, 2.4), 1.0, _B(0.6, 2.4))]),
    "loud": dict(comp=[(0.7, "com", 1.0, _B(0.6, 3.0), 1.0, _B(0.6, 3.0)),
                       (0.3, "ind", 0.6, _B(1.0, 3.0), 0.6, _B(1.0, 3.0))]),
    "loud_unequal": dict(comp=[(0.6, "com", 1.0, _B(0.6, 2.4), 1.6, _B(0.6, 2.4)),
                               (0.4, "ind", 1.0, _B(0.4, 1.6), 0.3, _ONE)]),
    "status": dict(comp=[(0.3, "com", 2.2, _B(2.0, 2.0), 2.2, _B(2.0, 2.0)),
                         (0.4, "ind", 0.6, _B(1.5, 1.5), 0.8, _B(1.0, 3.0)),
                         (0.3, "ind", 0.2, _ONE, 0.1, _ONE)]),
}
_CM = {
    "poisson": lambda p, d: dict(p=p, law="poisson", nu=1.2, mix=_mix(d), delay="exp", scale=0.6),
    "geom": lambda p, d: dict(p=p, law="geom", nmean=2.2, mix=_mix(d), delay="unif"),
    "unif": lambda p, d: dict(p=p, law="unif", nmax=4, mix=_mix(d), delay="beta", a=1.5, b=3.0),
}
SPECS = {
    "dev/dataset_1": dict(seed=4881, sal=_LAW["kinds_soft"], A=[[0.264, 0.16, 0.128], [0.176, 0.238, 0.208], [0.208, 0.176, 0.281]],
                          c=[3.0, 5.0, 2.5], g=[1.2, 1.4, 1.1], base=[.0025, .0024, .0026], 
                          shape=[(5.0, 20.0, 2.0, 0.6), (5.5, 19.5, 2.5, 0.3), (4.5, 20.5, 1.5, 1.0)], level=dict(form="jump", sd=0.6, tau=2400.0), cm=_CM["poisson"](.15, .75)),
    "dev/dataset_2": dict(seed=4882, sal=_LAW["indep_mix"], A=[[0.246, 0.224, 0.144], [0.144, 0.281, 0.176], [0.224, 0.128, 0.255]],
                          c=[2.5, 4.0, 6.0], g=[1.45, 1.1, 1.3], base=[.0026, .0023, .0025], 
                          shape=[(5.5, 20.0, 3.0, 0.8), (4.5, 19.5, 2.0, 0.4), (5.0, 20.5, 1.5, 0.6)], level=dict(form="logou", sd=0.6, tau=3000.0), cm=_CM["geom"](.12, .65)),
    "dev/dataset_3": dict(seed=4883, sal=_LAW["status"], A=[[0.289, 0.144, 0.176], [0.16, 0.221, 0.144], [0.16, 0.208, 0.264]],
                          c=[5.0, 3.0, 4.0], g=[1.05, 1.5, 1.2], base=[.0024, .0026, .0024], 
                          shape=[(4.5, 19.5, 2.5, 0.5), (5.0, 20.5, 2.0, 1.0), (5.5, 20.0, 3.0, 0.3)], level=dict(form="semimarkov", sd=0.65, tau=2400.0), cm=_CM["unif"](.18, .8)),
    "hidden/dataset_1": dict(seed=48801, sal=_LAW["kinds_strong"], A=[[0.289, 0.144, 0.16], [0.208, 0.255, 0.176], [0.16, 0.224, 0.238]],
                             c=[3.0, 5.5, 2.5], g=[1.2, 1.35, 1.05], base=[.0025, .0025, .0024], 
                          shape=[(5.0, 19.5, 2.5, 0.4), (4.5, 20.0, 2.0, 0.8), (5.5, 20.5, 1.5, 0.5)], level=dict(form="jump", sd=0.6, tau=2400.0), cm=_CM["poisson"](.16, .7)),
    "hidden/dataset_2": dict(seed=48802, sal=_LAW["indep"], A=[[0.238, 0.176, 0.208], [0.16, 0.272, 0.128], [0.208, 0.16, 0.306]],
                             c=[4.0, 2.5, 6.0], g=[1.1, 1.45, 1.25], base=[.0024, .0026, .0023], 
                          shape=[(5.5, 20.5, 2.0, 0.3), (5.0, 19.5, 3.0, 0.6), (4.5, 20.0, 2.5, 1.0)], level=dict(form="semimarkov", sd=0.65, tau=3000.0), cm=_CM["geom"](.13, .7)),
    "hidden/dataset_3": dict(seed=48803, sal=_LAW["loud"], A=[[0.272, 0.208, 0.128], [0.128, 0.246, 0.224], [0.224, 0.144, 0.264]],
                             c=[2.5, 3.5, 5.0], g=[1.5, 1.0, 1.2], base=[.0026, .0024, .0025], 
                          shape=[(4.5, 20.0, 1.5, 0.8), (5.5, 20.0, 2.5, 0.4), (5.0, 19.5, 2.0, 0.6)], level=dict(form="logou", sd=0.55, tau=2400.0), cm=_CM["unif"](.20, .75)),
    "hidden/dataset_4": dict(seed=48804, sal=_LAW["kinds_skew"], A=[[0.255, 0.16, 0.176], [0.176, 0.289, 0.16], [0.144, 0.176, 0.246]],
                             c=[6.0, 3.0, 4.0], g=[1.25, 1.2, 1.4], base=[.0025, .0023, .0026], 
                          shape=[(5.0, 20.5, 3.0, 0.5), (4.5, 19.5, 1.5, 0.3), (5.5, 20.0, 2.0, 0.9)], level=dict(form="logou", sd=0.7, tau=3600.0), cm=_CM["poisson"](.12, .8)),
    "hidden/dataset_5": dict(seed=48805, sal=_LAW["loud_part"], A=[[0.281, 0.224, 0.144], [0.144, 0.238, 0.208], [0.176, 0.16, 0.272]],
                             c=[2.0, 4.5, 6.0], g=[1.0, 1.3, 1.15], base=[.0024, .0025, .0025], 
                          shape=[(5.5, 19.5, 1.5, 0.6), (5.0, 20.0, 2.0, 1.0), (4.5, 20.5, 3.0, 0.4)], level=dict(form="jump", sd=0.5, tau=1800.0), cm=_CM["geom"](.19, .6)),
    "hidden/dataset_6": dict(seed=48806, sal=_LAW["loud_unequal"], A=[[0.246, 0.128, 0.176], [0.208, 0.264, 0.16], [0.176, 0.208, 0.255]],
                             c=[3.5, 6.0, 3.0], g=[1.35, 1.1, 1.5], base=[.0026, .0024, .0024], 
                          shape=[(4.5, 20.5, 2.0, 0.4), (5.5, 20.0, 1.5, 0.8), (5.0, 19.5, 2.5, 0.3)], level=dict(form="semimarkov", sd=0.6, tau=2000.0), cm=_CM["unif"](.15, .7)),
}


# ---------------------------------------------------------------- simulation
def lomax_delays(rng, c, g, n, d):
    """Delays d + Lomax(c, g) truncated to [d, L_CUT]."""
    z = 1.0 - (1.0 + (L_CUT - d) / c) ** (-g)
    return d + c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def _shape_raw(hour, shp):
    """Periodic in the hour: the daylight window of the day itself plus those of the previous and next day."""
    rise, sset, ad, ae = shp
    v = 0.03
    for h in (hour - 24.0, hour, hour + 24.0):
        day = 1.0 / (1.0 + np.exp(-(h - rise) / 0.8)) / (1.0 + np.exp(-(sset - h) / 0.8))
        v = v + day * (1.0 + ad * np.exp(-0.5 * (h - rise - 0.75) ** 2) + ae * np.exp(-0.5 * (h - sset + 1.0) ** 2))
    return v


_HGRID = np.arange(86400) / 3600.0


def day_shape(hour, shp):
    """Mean-1 daily shape of a diurnal species: a night floor (0.03 before normalisation), logistic sunrise and
    sunset ramps (width 0.8 h) and Gaussian dawn-chorus and evening peaks (sd 1 h, amplitudes ad and ae, at
    sunrise + 0.75 h and sunset - 1 h). shp = (sunrise, sunset, ad, ae) in hours. The mean over the day (1-s grid) is 1;
    night (23:00-03:00) / mean and the largest max / min within any 15 minutes (wrapped across midnight) are
    checked on every shape by dev/task-404488/design/dayshape.py."""
    return _shape_raw(hour, shp) / _shape_raw(_HGRID, shp).mean()


def piecewise_level(rng, lev):
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    ts = [-BURN]
    while ts[-1] < T_END:
        ts.append(ts[-1] + (rng.exponential(tau) if form == "jump" else rng.gamma(3.0, tau / 3.0)))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    first = np.searchsorted(ts, 0.0, side="right") - 1
    ts, lv = ts[first:].copy(), lv[first:]
    ts[0] = 0.0
    return ts, lv


def exogenous_times(rng, lev, base, shp, shared=None):
    """Lewis-Shedler thinning of the Cox intensity L(t) * base * day_shape."""
    if lev["form"] == "logou":
        sd, tau = lev["sd"], lev["tau"]
        cap = np.exp(OU_CAP_SD * sd - 0.5 * sd * sd)
        lam_max = cap * base * day_shape(_HGRID, shp).max() * 1.001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        z = rng.normal(0.0, 1.0, n)
        a = np.exp(-np.diff(np.concatenate([[0.0], x])) / tau)
        b = sd * np.sqrt(1.0 - a * a)
        u = np.empty(n)
        prev = sd * rng.normal()
        for k in range(n):
            prev = a[k] * prev + b[k] * z[k]
            u[k] = prev
        lv = np.exp(u - 0.5 * sd * sd)
        assert np.all(lv <= cap), "log-OU level above the thinning bound"
    else:
        ts, vals = piecewise_level(rng, lev)
        smax = 1.0 if shared is None else shared[1].max()
        lam_max = vals.max() * smax * base * day_shape(_HGRID, shp).max() * 1.001
        n = rng.poisson(lam_max * T_END)
        x = np.sort(rng.uniform(0.0, T_END, n))
        lv = vals[np.searchsorted(ts, x, side="right") - 1]
        if shared is not None:          # measurement-only option (never in SPECS): a level shared by the species
            lv = lv * shared[1][np.searchsorted(shared[0], x, side="right") - 1]
    lam = lv * base * day_shape((x % DAY) / 3600.0, shp)
    assert np.all(lam <= lam_max), "intensity above the thinning bound"
    keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
    return x[keep]


def cm_count(rng, cm):
    if cm["law"] == "poisson":
        return 1 + int(rng.poisson(cm["nu"]))
    if cm["law"] == "geom":
        return int(rng.geometric(1.0 / cm["nmean"]))
    return int(rng.integers(1, cm["nmax"] + 1))


def cm_delays(rng, cm, n):
    span = W_CM - CM_MIN
    if cm["delay"] == "exp":
        s = cm["scale"]
        u = rng.uniform(0.0, 1.0, n)
        x = -s * np.log(1.0 - u * (1.0 - np.exp(-span / s)))
    elif cm["delay"] == "unif":
        x = rng.uniform(0.0, span, n)
    else:
        x = span * rng.beta(cm["a"], cm["b"], n)
    return CM_MIN + x


def simulate(spec, rng):
    A = np.asarray(spec["A"], float)
    cm = spec["cm"]
    times, species, cause = [], [], []          # cause: 0 exogenous, 1 co-evoked, 2 response
    lev_i, shared = spec["level"], None
    if "shared_sd" in lev_i:            # measurement-only option: log level = shared part + species part
        s0 = lev_i["shared_sd"]
        shared = piecewise_level(rng, dict(lev_i, sd=s0))
        lev_i = dict(lev_i, sd=math.sqrt(lev_i["sd"] ** 2 - s0 ** 2))
    for i in range(D):
        for t0 in exogenous_times(rng, lev_i, spec["base"][i], spec["shape"][i], shared):
            times.append(t0); species.append(i); cause.append(0)
            if rng.uniform() < cm["p"]:
                nf = cm_count(rng, cm)
                kinds = rng.choice(D, nf, p=cm["mix"][i])
                for r, dl in zip(kinds, cm_delays(rng, cm, nf)):
                    if t0 + dl < T_END:
                        times.append(t0 + dl); species.append(int(r)); cause.append(1)
    frontier = list(range(len(times)))
    while frontier:
        xs, ys = salience_draw(rng, spec["sal"], len(frontier))
        nxt = []
        for k, x, y in zip(frontier, xs, ys):
            j, tk = species[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j] * (x if i == j else y))
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc, D_CON if i == j else D_HET):
                        if tk + dl < T_END:
                            times.append(tk + dl); species.append(i); cause.append(2); nxt.append(len(times) - 1)
        frontier = nxt
    times = np.round(np.asarray(times), 3); species = np.asarray(species); cause = np.asarray(cause)
    order = np.lexsort((species, times))
    return times[order], species[order], cause[order]


def truth_record(spec, times, species, cause):
    A = np.asarray(spec["A"], float)
    sm = salience_moments(spec["sal"])
    r12 = lambda v: round(float(v), 12)       # closed forms: libm differs in the last bits between platforms
    return {
        "response_matrix": A.tolist(),
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))),
        "response_fraction": [float((cause[species == i] == 2).mean()) for i in range(D)],
        "salience_variance": [r12(sm["var_con"]), r12(sm["var_het"])],
        "salience_correlation": r12(sm["corr"]),
        "salience_detail": {k: r12(v) for k, v in sm.items()},
        "coevoked_share": [float((cause[species == i] == 1).mean()) for i in range(D)],
        "n_calls": int(len(times)), "n_by_species": np.bincount(species, minlength=D).tolist(),
        "kernel": {"c": spec["c"], "gamma": spec["g"]}, "level": spec["level"], "coevoked": spec["cm"],
        "salience": spec["sal"], "base_rate": spec["base"], "day_shape": spec["shape"],
        "seed": spec["seed"],
    }


def write_dataset(folder, times, species, prefix=""):
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / f"{prefix}record.csv", "w", newline="\n") as fh:
        fh.write("start,end\n")
        fh.write(f"{0.0:.3f},{T_END:.3f}\n")
    with open(folder / f"{prefix}calls.csv", "w", newline="\n") as fh:
        fh.write("time,species\n")
        fh.write("".join(f"{t:.3f},{r}\n" for t, r in zip(times, species)))


def run_one(name, out_dir, offset=0, specs=None):
    spec = (specs or SPECS)[name]
    times, species, cause = simulate(spec, np.random.default_rng(spec["seed"] + 1000 * offset))
    out = Path(out_dir)
    write_dataset(out, times, species)
    rec = truth_record(spec, times, species, cause)
    rec["seed_offset"] = offset
    with open(out / "truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(rec, indent=1))
    return rec


def main(out_dir, dev_truth_path=None):
    out_dir = Path(out_dir)
    hidden_truth, dev_truth = {}, {}
    for name, spec in SPECS.items():
        times, species, cause = simulate(spec, np.random.default_rng(spec["seed"]))
        kind, ds = name.split("/")
        if kind == "dev":
            write_dataset(out_dir / "environment" / "data" / ds, times, species)
            rec = dev_truth[ds] = truth_record(spec, times, species, cause)
        else:
            ds = ds.replace("dataset_", "hidden_")
            write_dataset(out_dir / "tests" / "data" / ds, times, species, prefix="hidden_")
            rec = hidden_truth[ds] = truth_record(spec, times, species, cause)
        print(f"{name:18s} calls={rec['n_calls']:6d} rho={rec['spectral_radius']:.3f} "
              f"V={rec['salience_variance']} corr={rec['salience_correlation']:.3f}")
    with open(out_dir / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(hidden_truth, indent=1))
    if dev_truth_path:
        with open(dev_truth_path, "w", newline="\n") as fh:
            fh.write(json.dumps(dev_truth, indent=1))


if __name__ == "__main__":
    args = sys.argv[1:]
    dev = only = None; off = 0
    for flag in ("--dev-truth", "--only", "--seed-offset"):
        if flag in args:
            k = args.index(flag); val = args[k + 1]; del args[k:k + 2]
            if flag == "--dev-truth":
                dev = val
            elif flag == "--only":
                only = val
            else:
                off = int(val)
    if len(args) != 1:
        sys.exit("usage: python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME --seed-offset K]")
    if only:
        print(json.dumps(run_one(only, args[0], off))[:400])
    else:
        main(args[0], dev)
