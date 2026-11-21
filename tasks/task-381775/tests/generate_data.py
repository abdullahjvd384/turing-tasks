"""Synthetic service event records for remediation-audit-cascades.

Generative model (per dataset: one production web service, N_EPOCHS consecutive 72-h operating epochs separated by
6-h maintenance drains, times in seconds from 00:00 of the first day, millisecond resolution):

  * Event types: 0 application alerts, 1 infrastructure alerts (stamped by the alert pipeline when they fire, at
    their true times), 2 actions of the automated remediation controller (stamped with the time their audit record
    is written, see below).
  * Exogenous events of type i (not caused by an earlier event): a Cox process with intensity
        L_i(t) * m_i * s_i(hour of day),   s_i(h) = 1 + amp_i * cos(2 pi (h - peak_i) / 24)
    times a hidden LOAD LEVEL L_i(t) = C(t) * D_i(t): a COMMON factor C shared by the three types (the cluster's
    client traffic) times a TYPE factor D_i (each type's own sources). In every epoch the four paths C, D_0, D_1, D_2
    are drawn afresh and mutually independent, exogenous (no event influences them); the D_i share one law, C has
    its own. Each factor has mean 1, a log-normal marginal, and a form that differs between datasets and between C
    and the D_i:
      jump        Markov jump: a fresh log-normal value at the times of a Poisson process (mean spacing tau)
      logou       exp of a stationary Ornstein-Uhlenbeck process (correlation time tau), exact on a 10-s grid
      semimarkov  semi-Markov: gamma(shape 3) regimes with mean tau, a fresh log-normal value per regime
    Every factor X satisfies corr(X(t), X(t + u)) >= 1 - u / 1200 for all u >= 30 s within an epoch (jump and
    semimarkov: P(no switch in u) >= 1 - u / tau with tau >= 1500; logou: slope kappa(sigma) / tau at 0 with
    tau >= 1200 kappa). Every factor is started stationary at the beginning of each epoch.
  * Cascades: every event (whatever its cause) of type j causes Poisson(A[i, j]) events of type i at delays drawn
    from the truncated Lomax density g_j(s) proportional to (1 + s / c_j)^(-(1 + gamma_j)), 0 <= s <= 600 s,
    1 <= c_j <= 10 s, 0.4 <= gamma_j <= 0.9. Events after the end of the epoch do not occur (the service is drained).
  * Audit records of actions: the controller writes the record when the action finishes, D0 seconds after it
    started, D0 iid (independent of everything else) from a law that differs between datasets (an instantaneous
    component on [0, rt] with weight w >= 0.30, plus a longer component: uniform, gamma or log-normal shapes),
    always D0 <= 300 s (the per-action timeout). The audit writer HOLDS writes during the Q = 60 s after every alert
    (type 0 or 1); a write attempted while held is written when the hold ends (the first moment with no alert in the
    preceding 60 s). Records whose write time would fall after the end of the epoch are lost (the writer's queue is
    discarded at the drain; the action still caused its events).

Simulation uses the cluster representation, so every event carries its cause. Ground truth per dataset: the generating
matrix A, its spectral radius, and the realised caused fraction (share of caused events among the RECORDED events of
each type). Nothing is fitted; the oracle plays no part. All randomness comes from fixed per-dataset seeds; with numpy
1.26.4 a run reproduces every file byte for byte.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K] [--true-dir DIR]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ (files hidden_*.csv)
      and <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth; --only /
      --seed-offset write one specification with seed + 1000 K (calibration replicates); --true-dir saves the true
      event times and causes (calibration only, never shipped).
"""
import json
import sys
from pathlib import Path

import numpy as np

D = 3
DAY = 86400.0
L_CUT = 600.0
Q_BUSY = 60.0
D0_MAX = 300.0
N_EPOCHS = 10
EPOCH_DAYS = 3.0
GAP = 6 * 3600.0                    # maintenance drain between epochs


def epochs():
    out, t = [], 7 * 3600.0         # first epoch starts 07:00 on day 1
    for _ in range(N_EPOCHS):
        out.append((t, t + EPOCH_DAYS * DAY))
        t += EPOCH_DAYS * DAY + GAP
    return out


SPECS = {
    # A: rows caused type, columns causing type; m: exogenous base rate (per s); audit: law of the action duration D0
    "dev/dataset_1": dict(seed=51, A=[[.15, .05, .45], [.05, .10, .25], [.30, .20, .05]], c=[6, 8, 1.5], g=[.6, .5, .7],
                          m=[.0015, .0010, .0012], amp=[.4, .3, .5], peak=[14, 13, 11],
                          level=dict(common=dict(form="jump", sd=.45, tau=2400), idio=dict(form="logou", sd=.40, tau=1800)),
                          audit=dict(w=.45, rt=1.0, form="unif", lo=30.0, hi=240.0)),
    "dev/dataset_2": dict(seed=52, A=[[.20, .10, .15], [.05, .15, .50], [.25, .30, .10]], c=[4, 9, 2.5], g=[.5, .7, .6],
                          m=[.0018, .0009, .0010], amp=[.5, .4, .4], peak=[15, 12, 10],
                          level=dict(common=dict(form="logou", sd=.50, tau=3000), idio=dict(form="semimarkov", sd=.30, tau=2000)),
                          audit=dict(w=.40, rt=2.0, form="gamma", lo=10.0, k=2.0, scale=45.0)),
    "dev/dataset_3": dict(seed=53, A=[[.10, .05, .30], [.00, .10, .10], [.45, .15, .00]], c=[3, 5, 1.2], g=[.7, .6, .8],
                          m=[.0012, .0012, .0014], amp=[.3, .5, .6], peak=[13, 14, 12],
                          level=dict(common=dict(form="semimarkov", sd=.45, tau=2000), idio=dict(form="jump", sd=.45, tau=2400)),
                          audit=dict(w=.55, rt=0.5, form="lognormal", lo=5.0, mlog=4.2, slog=.5)),
    "hidden/dataset_1": dict(seed=4121, A=[[.15, .05, .55], [.05, .10, .20], [.25, .20, .05]], c=[5, 7, 1.3], g=[.6, .5, .75],
                             m=[.0014, .0010, .0011], amp=[.4, .4, .5], peak=[14, 12, 11],
                             level=dict(common=dict(form="jump", sd=.50, tau=2700), idio=dict(form="semimarkov", sd=.35, tau=1800)),
                             audit=dict(w=.40, rt=1.0, form="unif", lo=20.0, hi=270.0)),
    "hidden/dataset_2": dict(seed=4122, A=[[.25, .05, .10], [.05, .20, .45], [.10, .35, .05]], c=[3, 9, 2.0], g=[.45, .7, .6],
                             m=[.0016, .0010, .0012], amp=[.3, .5, .4], peak=[15, 13, 10],
                             level=dict(common=dict(form="logou", sd=.55, tau=3000), idio=dict(form="jump", sd=.35, tau=2400)),
                             audit=dict(w=.50, rt=1.5, form="gamma", lo=15.0, k=1.5, scale=60.0)),
    "hidden/dataset_3": dict(seed=4123, A=[[.10, .10, .25], [.05, .05, .15], [.40, .25, .10]], c=[2, 4, 3.0], g=[.55, .45, .65],
                             m=[.0013, .0011, .0010], amp=[.6, .4, .5], peak=[13, 15, 12],
                             level=dict(common=dict(form="semimarkov", sd=.40, tau=1600), idio=dict(form="logou", sd=.40, tau=2000)),
                             audit=dict(w=.35, rt=2.0, form="lognormal", lo=5.0, mlog=4.0, slog=.6)),
    "hidden/dataset_4": dict(seed=4124, A=[[.20, .00, .35], [.10, .15, .35], [.15, .15, .15]], c=[8, 6, 1.0], g=[.8, .6, .5],
                             m=[.0012, .0009, .0012], amp=[.5, .3, .6], peak=[14, 14, 11],
                             level=dict(common=dict(form="jump", sd=.40, tau=1500), idio=dict(form="logou", sd=.40, tau=3000)),
                             audit=dict(w=.60, rt=0.8, form="unif", lo=40.0, hi=200.0)),
    "hidden/dataset_5": dict(seed=4125, A=[[.10, .05, .60], [.05, .10, .10], [.20, .10, .00]], c=[4, 3, 1.6], g=[.5, .8, .85],
                             m=[.0016, .0012, .0013], amp=[.4, .6, .3], peak=[15, 13, 12],
                             level=dict(common=dict(form="logou", sd=.45, tau=2000), idio=dict(form="semimarkov", sd=.40, tau=1500)),
                             audit=dict(w=.45, rt=1.2, form="gamma", lo=5.0, k=3.0, scale=30.0)),
    "hidden/dataset_6": dict(seed=4126, A=[[.05, .05, .20], [.05, .05, .20], [.40, .40, .05]], c=[6, 6, 4.0], g=[.6, .6, .6],
                             m=[.0013, .0013, .0011], amp=[.5, .5, .5], peak=[14, 14, 11],
                             level=dict(common=dict(form="semimarkov", sd=.55, tau=3600), idio=dict(form="jump", sd=.40, tau=2700)),
                             audit=dict(w=.35, rt=1.0, form="lognormal", lo=10.0, mlog=4.4, slog=.4)),
}


def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)


def shape(hour, amp, peak):
    return 1.0 + amp * np.cos(2.0 * np.pi * (hour - peak) / 24.0)


def level_path(rng, lev, T):
    """Piecewise-constant level on [0, T): (breakpoints starting at 0, values), mean 1, stationary at 0."""
    sd, tau, form = lev["sd"], lev["tau"], lev["form"]
    if form == "logou":
        dt = 10.0
        n = int(T / dt) + 1
        a = np.exp(-dt / tau)
        x = np.empty(n)
        x[0] = sd * rng.normal()
        e = rng.normal(0.0, sd * np.sqrt(1.0 - a * a), n)
        for k in range(1, n):
            x[k] = a * x[k - 1] + e[k]
        return np.arange(n) * dt, np.exp(x - 0.5 * sd * sd)
    if form == "jump":
        ts = [0.0]
        while ts[-1] < T:
            ts.append(ts[-1] + rng.exponential(tau))
    else:   # semimarkov, stationary start: first regime from the length-biased residual law
        first = rng.gamma(4.0, tau / 3.0) * rng.uniform()
        ts = [0.0, first]
        while ts[-1] < T:
            ts.append(ts[-1] + rng.gamma(3.0, tau / 3.0))
    ts = np.asarray(ts[:-1])
    lv = np.exp(sd * rng.normal(0.0, 1.0, len(ts)) - 0.5 * sd * sd)
    return ts, lv


def draw_d0(rng, ch, n):
    rt = rng.uniform(0.0, 1.0, n) < ch["w"]
    out = rng.uniform(0.0, ch["rt"], n)
    nd = int((~rt).sum())
    if ch["form"] == "unif":
        dl = rng.uniform(ch["lo"], ch["hi"], nd)
    elif ch["form"] == "gamma":
        dl = ch["lo"] + rng.gamma(ch["k"], ch["scale"], nd)
    else:
        dl = ch["lo"] + rng.lognormal(ch["mlog"], ch["slog"], nd)
    out[~rt] = np.minimum(dl, D0_MAX)
    return out


def simulate_epoch(spec, rng, t0, t1):
    A = np.asarray(spec["A"], float)
    T = t1 - t0
    times, types, cause = [], [], []
    cts, clv = level_path(rng, spec["level"]["common"], T)          # common factor C, shared by the three types
    for i in range(D):
        ts, lv = level_path(rng, spec["level"]["idio"], T)           # type factor D_i
        lam_max = clv.max() * lv.max() * spec["m"][i] * (1.0 + spec["amp"][i]) * 1.0001
        n = rng.poisson(lam_max * T)
        x = np.sort(rng.uniform(0.0, T, n))
        reg = np.searchsorted(ts, x, side="right") - 1
        creg = np.searchsorted(cts, x, side="right") - 1
        lam = (clv[creg] * lv[reg] * spec["m"][i]
               * shape(((x + t0) % DAY) / 3600.0, spec["amp"][i], spec["peak"][i]))
        keep = rng.uniform(0.0, 1.0, n) < lam / lam_max
        for tt in x[keep]:
            times.append(tt); types.append(i); cause.append(0)
    front = list(range(len(times)))
    while front:
        nxt = []
        for k in front:
            j, tk = types[k], times[k]
            for i in range(D):
                nc = rng.poisson(A[i, j])
                if nc:
                    for dl in lomax_delays(rng, spec["c"][j], spec["g"][j], nc):
                        if tk + dl < T:
                            times.append(tk + dl); types.append(i); cause.append(1); nxt.append(len(times) - 1)
        front = nxt
    times = np.asarray(times) + t0; types = np.asarray(types, np.int64); cause = np.asarray(cause, np.int64)
    # audit records (held while an alert fired in the preceding Q_BUSY seconds)
    rec = times.copy()
    al = np.sort(times[types < 2])
    iv = np.where(types == 2)[0]
    x = times[iv] + draw_d0(rng, spec["audit"], len(iv))
    for n_, xx in enumerate(x):
        p = np.searchsorted(al, xx, side="right") - 1
        if p >= 0 and xx - al[p] < Q_BUSY:
            e = al[p] + Q_BUSY
            q = p + 1
            while q < len(al) and al[q] < e:
                e = al[q] + Q_BUSY; q += 1
            x[n_] = e
    rec[iv] = x
    keep = rec < t1
    return times[keep], rec[keep], types[keep], cause[keep]


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    T, R, K, C = [], [], [], []
    for (a, b) in epochs():
        t, r, k, c = simulate_epoch(spec, rng, a, b)
        T.append(t); R.append(r); K.append(k); C.append(c)
    t = np.concatenate(T); r = np.round(np.concatenate(R), 3); k = np.concatenate(K); c = np.concatenate(C)
    order = np.lexsort((k, r))
    return t[order], r[order], k[order], c[order]


def truth_record(spec, r, k, c):
    A = np.asarray(spec["A"], float)
    return {"A": A.tolist(), "rho": float(max(abs(np.linalg.eigvals(A)))),
            "fraction": [float(np.mean(c[k == i] == 1)) for i in range(D)],
            "n_events": [int((k == i).sum()) for i in range(D)]}


def write(spec, seed, d, prefix="", true_dir=None):
    t, r, k, c = simulate(spec, seed)
    d.mkdir(parents=True, exist_ok=True)
    with open(d / f"{prefix}events.csv", "w", newline="\n") as fh:
        fh.write("time,type\n")
        for x, y in zip(r, k):
            fh.write(f"{x:.3f},{y}\n")
    with open(d / f"{prefix}epochs.csv", "w", newline="\n") as fh:
        fh.write("epoch,start,end\n")
        for s, (a, b) in enumerate(epochs()):
            fh.write(f"{s},{a:.3f},{b:.3f}\n")
    if true_dir is not None:
        true_dir.mkdir(parents=True, exist_ok=True)
        np.savez(true_dir / "true_times.npz", true=t, rec=r, type=k, cause=c)
    return truth_record(spec, r, k, c)


def main():
    out = Path(sys.argv[1]).resolve()
    args = sys.argv[2:]
    only = args[args.index("--only") + 1] if "--only" in args else None
    koff = int(args[args.index("--seed-offset") + 1]) if "--seed-offset" in args else 0
    tdir = Path(args[args.index("--true-dir") + 1]).resolve() if "--true-dir" in args else None
    dev_truth = Path(args[args.index("--dev-truth") + 1]).resolve() if "--dev-truth" in args else None
    truth, dtruth = {}, {}
    for name, spec in SPECS.items():
        if only and name != only:
            continue
        seed = spec["seed"] + 1000 * koff
        short = name.split("/")[1]
        if only:
            d = out / name.replace("/", "_"); prefix = ""
        elif name.startswith("dev/"):
            d = out / "environment" / "data" / short; prefix = ""
        else:
            short = short.replace("dataset", "hidden")
            d = out / "tests" / "data" / short; prefix = "hidden_"
        tr = write(spec, seed, d, prefix, None if tdir is None else tdir / name.replace("/", "_"))
        (dtruth if name.startswith("dev/") else truth)[short] = tr
        print(name, seed, json.dumps(tr))
    if only:
        (out / f"{only.replace('/', '_')}_truth.json").write_text(json.dumps({**truth, **dtruth}, indent=1), encoding="utf-8")
        return
    gt = {ds: {"cascade_matrix": v["A"], "spectral_radius": v["rho"], "caused_fraction": v["fraction"],
               "n_events": int(sum(v["n_events"]))} for ds, v in sorted(truth.items())}
    with open(out / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(gt, indent=1, sort_keys=True) + "\n")
    if dev_truth is not None:
        with open(dev_truth, "w", newline="\n") as fh:
            fh.write(json.dumps(dtruth, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
