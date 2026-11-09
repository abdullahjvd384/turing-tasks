"""Synthetic regional earthquake catalogs for masked-aftershock-triggering.

Generative model (per dataset; one region, a continuous record of 3650 days; times in days since the start of the
record; magnitudes M >= 2.0, written as m = M - 2.0 internally):

  * Background (spontaneous) events: a Cox process with intensity mu0 * L(t). L is a hidden FORCING LEVEL, mean 1,
    stationary, exogenous (not influenced by the earthquakes): a baseline b0 plus transients that start at the times
    of a Poisson process of rate r, each with an independent random amplitude A (mean set so that E L = 1) and one
    of three shapes, which differ between datasets (every form is simulated exactly, no time grid; transients
    start from 10 shape lengths before the record, so the level is stationary at time 0):
      episodes    swarm episodes: a boxcar of gamma(shape 3) duration with mean D (30-50 days), A log-normal
                  (log-sd sa); corr(u) = E[(D - u)+] / E[D] >= 1 - u / E[D]
      pulses      fluid-pressure pulses: an exponential decay with time constant theta (25-35 days), A exponential;
                  corr(u) = exp(-u / theta)
      transients  aseismic-slip transients: a raised cosine (1 - cos(2 pi x / W)) / 2 of width W (70-100 days),
                  A log-normal; corr(u) is the shape's normalised autocorrelation
    Every form satisfies corr(L(t), L(t+u)) >= 1 - u / TAU_MIN for all u >= 0 (TAU_MIN = 20 days) and
    sd(L) <= 0.9 mean(L) (checked by solution/evidence/facts.py).
  * Magnitudes: every event (background or triggered) draws m independently from the Gutenberg-Richter law
    truncated to [0, MMAX] (M 2.0 to 7.0): density beta exp(-beta m) / (1 - exp(-beta MMAX)), beta = b ln 10.
  * Triggering (ETAS): an event of magnitude m at time t0 triggers Poisson(K exp(alpha m)) direct aftershocks at
    delays with the truncated Omori-Utsu density
        g(s) proportional to (1 + s / c)^(-p),  0 <= s <= TT = 100 days,
    with independent magnitudes from the same law. K follows from the branching ratio n = K E[exp(alpha m)].
    No event exists before time 0; events after the end of the record are not simulated further.
  * Recording (short-term aftershock incompleteness; Helmstetter, Kagan and Jackson 2006): events are processed in
    time order; an event of magnitude m at time t is MISSING from the catalog if an earlier event IN THE CATALOG,
    of magnitude m' at time t', has
        m < min(m', m' - delta - kappa * log10((t - t') / 1 day)).
    Missing events still trigger aftershocks (the cluster representation below simulates them like any other).

The truth per dataset is computed from the generating parameters and the simulated cluster tree (nothing is fitted):
alpha, the b-value b, the realised triggered fraction (share of triggered events among ALL
events of the record, recorded or missing), the realised number of missing events and the realised share of catalog
events whose parent is missing from the catalog (hidden_parent_fraction). Times are written with 7
decimals (0.009 s), magnitudes with 2; all randomness comes from fixed per-dataset seeds (numpy 1.26.4).

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE] [--only NAME] [--seed-offset K]
      writes <out_dir>/environment/data/dataset_{1,2,3}/{catalog,record}.csv,
      <out_dir>/tests/data/hidden_{1..6}/hidden_{catalog,record}.csv and <out_dir>/tests/data/ground_truth.json;
      --dev-truth also writes the development truth; --only NAME (e.g. hidden_3) writes one specification,
      --seed-offset K uses seed + 1000 K (calibration replicates).
"""
import json
import math
import sys
from pathlib import Path

import numpy as np

T_END = 3650.0
TT = 100.0
MMAX = 5.0
M0 = 2.0
TAU_MIN = 20.0
N_TARGET = 28000.0

# level: form and its parameters (days); etas: b, alpha, n, c (days), p; stai: delta, kappa
SPECS = {
    "dev/dataset_1": dict(seed=71, level=dict(form="episodes", r=1 / 60.0, D=40.0, sa=0.5, b0=0.50),
                          b=1.00, alpha=1.60, n=0.60, c=0.005, p=1.28, delta=4.40, kappa=0.75),
    "dev/dataset_2": dict(seed=72, level=dict(form="transients", r=1 / 50.0, W=80.0, sa=0.5, b0=0.50),
                          b=0.95, alpha=1.80, n=0.55, c=0.008, p=1.35, delta=4.20, kappa=0.82),
    "dev/dataset_3": dict(seed=73, level=dict(form="pulses", r=1 / 40.0, theta=30.0, b0=0.50),
                          b=1.05, alpha=1.45, n=0.65, c=0.003, p=1.22, delta=4.60, kappa=0.70),
    "hidden/hidden_1": dict(seed=7101, level=dict(form="episodes", r=1 / 50.0, D=35.0, sa=0.6, b0=0.45),
                            b=0.98, alpha=1.70, n=0.62, c=0.004, p=1.25, delta=4.30, kappa=0.80),
    "hidden/hidden_2": dict(seed=7102, level=dict(form="pulses", r=1 / 35.0, theta=25.0, b0=0.45),
                            b=1.03, alpha=1.55, n=0.58, c=0.010, p=1.32, delta=4.15, kappa=0.72),
    "hidden/hidden_3": dict(seed=7103, level=dict(form="transients", r=1 / 45.0, W=70.0, sa=0.5, b0=0.50),
                            b=0.92, alpha=1.85, n=0.52, c=0.006, p=1.38, delta=4.35, kappa=0.84),
    "hidden/hidden_4": dict(seed=7104, level=dict(form="episodes", r=1 / 70.0, D=50.0, sa=0.5, b0=0.55),
                            b=1.08, alpha=1.38, n=0.66, c=0.002, p=1.21, delta=4.65, kappa=0.70),
    "hidden/hidden_5": dict(seed=7105, level=dict(form="pulses", r=1 / 45.0, theta=35.0, b0=0.55),
                            b=1.00, alpha=1.75, n=0.60, c=0.012, p=1.30, delta=4.25, kappa=0.78),
    "hidden/hidden_6": dict(seed=7106, level=dict(form="transients", r=1 / 60.0, W=100.0, sa=0.6, b0=0.45),
                            b=0.96, alpha=1.62, n=0.64, c=0.003, p=1.26, delta=4.50, kappa=0.80),
}


def mean_productivity(alpha, beta):
    """E[exp(alpha m)] under the truncated Gutenberg-Richter law."""
    d = beta - alpha
    return beta * (1.0 - math.exp(-d * MMAX)) / (d * (1.0 - math.exp(-beta * MMAX)))


def gr_sample(rng, n, beta):
    u = rng.random(n)
    return -np.log1p(-u * (1.0 - math.exp(-beta * MMAX))) / beta


def omori_sample(rng, n, c, p):
    u = rng.random(n)
    a = 1.0 - (1.0 + TT / c) ** (1.0 - p)
    return c * ((1.0 - u * a) ** (1.0 / (1.0 - p)) - 1.0)


def background(rng, mu0, lev):
    """Exact background event times on [0, T_END] for the level b0 + sum_k A_k shape((t - t_k) / length_k)."""
    form, r, b0 = lev["form"], lev["r"], lev["b0"]
    tb = rng.random(rng.poisson(mu0 * b0 * T_END)) * T_END
    if form == "episodes":
        k = 3.0
        mean_len = lev["D"]
    elif form == "pulses":
        mean_len = lev["theta"]
    elif form == "transients":
        mean_len = lev["W"] / 2.0                    # integral of the raised cosine
    else:
        raise ValueError(form)
    amp_mean = (1.0 - b0) / (r * mean_len)           # E L = b0 + r E[A] E[integral of the shape] = 1
    start = -10.0 * (lev.get("D", 0.0) + lev.get("theta", 0.0) + lev.get("W", 0.0))
    n_tr = rng.poisson(r * (T_END - start))
    t0 = start + rng.random(n_tr) * (T_END - start)
    if form == "pulses":
        amp = rng.exponential(amp_mean, n_tr)
    else:
        sa = lev["sa"]
        amp = amp_mean * np.exp(sa * rng.standard_normal(n_tr) - 0.5 * sa * sa)
    out = [tb]
    if form == "episodes":
        dur = rng.gamma(k, lev["D"] / k, n_tr)
        cnt = rng.poisson(mu0 * amp * dur)
        te = np.repeat(t0, cnt) + rng.random(cnt.sum()) * np.repeat(dur, cnt)
    elif form == "pulses":
        cnt = rng.poisson(mu0 * amp * lev["theta"])
        te = np.repeat(t0, cnt) + rng.exponential(lev["theta"], cnt.sum())
    else:
        W = lev["W"]
        cnt = rng.poisson(mu0 * amp * W / 2.0)
        tot = int(cnt.sum())
        x = np.empty(0)
        while x.size < tot:                          # rejection sampling from the raised-cosine density
            u = rng.random(2 * (tot - x.size) + 16)
            v = rng.random(u.size)
            x = np.concatenate([x, u[v < 0.5 * (1.0 - np.cos(2.0 * np.pi * u))]])
        te = np.repeat(t0, cnt) + W * x[:tot]
    out.append(te[(te >= 0.0) & (te < T_END)])
    return np.sort(np.concatenate(out))


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    beta = spec["b"] * math.log(10.0)
    K = spec["n"] / mean_productivity(spec["alpha"], beta)
    mu0 = N_TARGET * (1.0 - spec["n"]) / T_END
    tb = background(rng, mu0, spec["level"])
    times, mags, parents = [tb], [gr_sample(rng, tb.size, beta)], [np.full(tb.size, -1, dtype=np.int64)]
    gen_t, gen_m, gen_i = times[0], mags[0], np.arange(tb.size)
    total = tb.size
    while gen_t.size:
        nk = rng.poisson(K * np.exp(spec["alpha"] * gen_m))
        tot = int(nk.sum())
        if tot == 0:
            break
        ct = np.repeat(gen_t, nk) + omori_sample(rng, tot, spec["c"], spec["p"])
        par = np.repeat(gen_i, nk)
        cm = gr_sample(rng, tot, beta)
        keep = ct < T_END
        ct, par, cm = ct[keep], par[keep], cm[keep]
        times.append(ct)
        mags.append(cm)
        parents.append(par)
        gen_i = np.arange(total, total + ct.size)
        total += ct.size
        gen_t, gen_m = ct, cm
    t = np.concatenate(times)
    m = np.concatenate(mags)
    par = np.concatenate(parents)
    order = np.argsort(t, kind="stable")
    inv = np.empty_like(order)
    inv[order] = np.arange(order.size)
    t, m, par = t[order], m[order], par[order]
    par = np.where(par >= 0, inv[np.maximum(par, 0)], -1)   # parent indices in time order
    rec = recorded(t, m, spec["delta"], spec["kappa"])
    return t, m, par, rec


def recorded(t, m, delta, kappa):
    """Short-term aftershock incompleteness: masking by earlier events in the catalog, in time order."""
    rec = np.ones(t.size, dtype=bool)
    act_t, act_m, act_d = [], [], []
    for k in range(t.size):
        tk, mk = t[k], m[k]
        h = -1.0
        j = 0
        while j < len(act_t):
            d = tk - act_t[j]
            if d > act_d[j]:
                del act_t[j], act_m[j], act_d[j]
                continue
            hl = act_m[j] if d <= 0.0 else min(act_m[j], act_m[j] - delta - kappa * math.log10(d))
            if hl > h:
                h = hl
            j += 1
        if mk < h:
            rec[k] = False
        else:
            act_t.append(tk)
            act_m.append(mk)
            act_d.append(10.0 ** ((mk - delta) / kappa))   # masking ends when the threshold reaches m = 0
    return rec


def write_csv(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n", encoding="utf-8") as f:
        f.write(header + "\n")
        for r in rows:
            f.write(r + "\n")


def truth_of(spec, t, m, par, rec):
    # catalog events whose direct trigger (parent) is missing from the catalog
    hidden_parent = np.array([p >= 0 and not rec[p] for p in par[rec]], dtype=bool)
    return {
        "alpha": spec["alpha"],
        "b_value": spec["b"],
        "triggered_fraction": round(float(np.mean(par >= 0)), 12),
        "missed_events": int(np.sum(~rec)),
        "hidden_parent_fraction": round(float(np.mean(hidden_parent)), 12),
    }


def generate(out, names, offset):
    truth = {}
    for name in names:
        spec = SPECS[name]
        t, m, par, rec = simulate(spec, spec["seed"] + 1000 * offset)
        kind, label = name.split("/")
        tr, mr = t[rec], m[rec] + M0
        rows = ["%.7f,%.2f" % (a, b) for a, b in zip(tr, mr)]
        rec_rows = ["%.7f,%.7f" % (0.0, T_END)]
        if kind == "dev":
            d = out / "environment" / "data" / label
            write_csv(d / "catalog.csv", "time,magnitude", rows)
            write_csv(d / "record.csv", "start,end", rec_rows)
        else:
            d = out / "tests" / "data" / label
            write_csv(d / "hidden_catalog.csv", "time,magnitude", rows)
            write_csv(d / "hidden_record.csv", "start,end", rec_rows)
        truth[label] = truth_of(spec, t, m, par, rec)
        truth[label]["n_recorded"] = int(rec.sum())
    return truth


def main(argv):
    out = Path(argv[0]).resolve()
    dev_truth = None
    only = None
    offset = 0
    i = 1
    while i < len(argv):
        if argv[i] == "--dev-truth":
            dev_truth = Path(argv[i + 1]).resolve()
            i += 2
        elif argv[i] == "--only":
            only = argv[i + 1]
            i += 2
        elif argv[i] == "--seed-offset":
            offset = int(argv[i + 1])
            i += 2
        else:
            raise SystemExit("unknown argument " + argv[i])
    if only is not None:
        names = [n for n in SPECS if n.split("/")[1] == only]
        truth = generate(out, names, offset)
        with open(out / ("truth_%s_k%d.json" % (only, offset)), "w", newline="\n", encoding="utf-8") as f:
            json.dump(truth, f, indent=1)
        return
    truth = generate(out, list(SPECS), offset)
    hidden = {k: {q: v for q, v in truth[k].items() if q != "n_recorded"} for k in truth if k.startswith("hidden")}
    gt = out / "tests" / "data" / "ground_truth.json"
    gt.parent.mkdir(parents=True, exist_ok=True)
    with open(gt, "w", newline="\n", encoding="utf-8") as f:
        json.dump(hidden, f, indent=1)
    if dev_truth is not None:
        dev_truth.parent.mkdir(parents=True, exist_ok=True)
        with open(dev_truth, "w", newline="\n", encoding="utf-8") as f:
            json.dump({k: v for k, v in truth.items()}, f, indent=1)


if __name__ == "__main__":
    main(sys.argv[1:])
