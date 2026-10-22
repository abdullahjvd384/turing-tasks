"""Synthetic clinic-cohort generator for patient-initiated-visit-multistate-progression.

Generative model (per dataset, one cohort of patients with a relapsing chronic disease):

  * true condition X(t) in {1 = remission, 2 = active disease, 3 = severe flare}, plus death (absorbing).
    Given patient i's RELAPSE-PRONENESS factor Z_i, X is a time-homogeneous continuous-time Markov chain
    (time in days since the patient's entry visit) with transitions only between adjacent conditions or to
    death:
        1 -> 2 at rate Z_i q12,  2 -> 1 at q21,  2 -> 3 at Z_i q23,  3 -> 2 at q32,
        j -> death at rate d_j (j = 1, 2, 3).
    Z_i is drawn independently for each patient (independently of the entry condition) from a distribution
    with mean exactly 1 whose FORM differs between datasets (`frailty`, below); every form lies inside
    [0.30, 3.81], within the stated [1/4, 4] (frailty_facts()). The scored quantities are q12, q21, q23, q32 (ground truth = these
    generating values; q12 and q23 are the population means of the patient-level worsening intensities):
        - "subgroup": two points, 0.55 and 3.05 (probabilities 0.82, 0.18), rescaled to mean 1: a minority
          of patients with a highly relapsing course;
        - "three":    three points 0.4, 1.0, 2.1 (probabilities 0.35, 0.47, 0.18), rescaled to mean 1;
        - "gamma":    0.3 + 0.7 G, G gamma(shape 2, scale 1/2) truncated to G <= 5.0, rescaled to mean 1;
        - "uniform":  uniform on [0.35, 1.65] (mean 1).
  * entry: every patient is enrolled at a clinic visit at time 0; the true condition at entry is drawn
    from `pi0` (not stated in the instruction).
  * visits after entry are patient-initiated: at time t the visit intensity is
        g(u) * lam[X(t)],   u = t - (time of the previous visit),
    with lam[j] per condition (sicker patients come more often) and g a positive function of the time
    since the previous visit whose FORM differs between datasets (`g_form`, below). The instruction
    states the multiplicative structure, that g is an unknown positive function of u, and a bound on
    how fast log g can change (|d log g / du| <= 0.25 per day; every form here stays below 0.23, see
    g_facts()); it never states the form.
        - "refractory": g(u) = 1 - 0.85 exp(-u / 25)        (patients rarely come back right away)
        - "bump":       g(u) = 0.35 + 1.6 exp(-((u - 90) / 18)^2)  (a three-month review reminder)
        - "early":      g(u) = 0.4 + 1.6 exp(-u / 40)       (patients often return soon after a visit)
        - "rising":     g(u) = 0.3 + 1.7 (1 - exp(-u / 40))
    Visits happen only while the patient is alive and in follow-up.
  * URGENT visits: at each worsening (1 -> 2 or 2 -> 3), if no urgent visit is pending, the patient books one
    with probability `beta`; it takes place after an exponentially distributed delay with mean `delay` days,
    unless a visit of either kind happens first, which cancels it (a worsening while one is pending books
    nothing more). The instruction states this mechanism; beta and the mean delay are not given.
  * at every visit (the entry visit included) the clinic's assessment `condition` is recorded; it is the
    true condition except for adjacent misclassification: true 1 is recorded as 2 with probability
    e12; true 2 as 1 with e21 and as 3 with e23; true 3 as 2 with e32 (all <= 0.15 here; the
    instruction states <= 0.2). Assessments are independent given the true conditions.
  * follow-up ends at death (exact time recorded, the condition at death is not) or, alive, at an
    administrative censoring time drawn uniformly from [cens_lo, cens_hi] days, independent of
    everything else.

Simulation is exact: the condition changes by competing exponential clocks, and visits are drawn by
thinning a Poisson process of rate lam[X] * max(g) within each sojourn.

This file is the source of every expected value the verifier uses: tests/data/ground_truth.json (the
generating q12, q21, q23, q32) is written by main() below, together with the hidden and development
datasets. Nothing is fitted; the oracle plays no part. With numpy 1.26.4 (the version in both images) a
run reproduces every file byte for byte, because all randomness comes from the fixed per-dataset seeds.

Usage:
  python generate_data.py <out_dir> [--dev-truth FILE]
      writes <out_dir>/environment/data/dataset_{1,2,3}/, <out_dir>/tests/data/hidden_{1..6}/ and
      <out_dir>/tests/data/ground_truth.json; --dev-truth also writes the development truth.
  Reproduce the shipped files (e.g. in the verifier image):
      python3 /tests/generate_data.py /tmp/regen && diff -r /tmp/regen/tests/data /tests/data
"""
import json
import sys
from pathlib import Path

import numpy as np

# ----------------------------------------------------------------------------- g forms


def g_fun(form, u):
    u = np.asarray(u, float)
    if form == "refractory":
        return 1.0 - 0.85 * np.exp(-u / 25.0)
    if form == "bump":
        return 0.35 + 1.6 * np.exp(-((u - 90.0) / 18.0) ** 2)
    if form == "early":
        return 0.4 + 1.6 * np.exp(-u / 40.0)
    if form == "rising":
        return 0.3 + 1.7 * (1.0 - np.exp(-u / 40.0))
    raise ValueError(form)


G_MAX = {"refractory": 1.0, "bump": 1.95, "early": 2.0, "rising": 2.0}


FRAILTY_POINTS = {"subgroup": ((0.55, 3.05), (0.82, 0.18)), "three": ((0.4, 1.0, 2.1), (0.35, 0.47, 0.18))}
GAMMA_CUT = 5.0


def _gamma_mean():
    """Mean of 0.3 + 0.7 G, G ~ gamma(2, scale 1/2) truncated to G <= GAMMA_CUT (exact, closed form)."""
    c = 2.0 * GAMMA_CUT                                    # G = X / 2, X ~ gamma(2, 1)
    p2 = 1.0 - np.exp(-c) * (1.0 + c)                      # P(X <= c)
    m2 = 2.0 - np.exp(-c) * (c * c + 2.0 * c + 2.0)        # E[X; X <= c]
    return 0.3 + 0.7 * (m2 / p2) / 2.0


def draw_frailty(form, rng):
    """One patient's relapse-proneness factor Z (mean exactly 1 for every form)."""
    if form in FRAILTY_POINTS:
        v, pr = FRAILTY_POINTS[form]
        v = np.asarray(v) / np.dot(v, pr)
        return float(v[rng.choice(len(v), p=pr)])
    if form == "gamma":
        while True:
            g = rng.gamma(2.0, 0.5)
            if g <= GAMMA_CUT:
                return (0.3 + 0.7 * g) / _gamma_mean()
    if form == "uniform":
        return float(rng.uniform(0.35, 1.65))
    raise ValueError(form)


def frailty_facts():
    """Support and mean of every form (checked against the stated [1/4, 4] and mean 1)."""
    out = {}
    for f, (v, pr) in FRAILTY_POINTS.items():
        v = np.asarray(v) / np.dot(v, pr)
        out[f] = dict(lo=float(v.min()), hi=float(v.max()), mean=float(np.dot(v, pr)))
    m = _gamma_mean()
    out["gamma"] = dict(lo=0.3 / m, hi=(0.3 + 0.7 * GAMMA_CUT) / m, mean=1.0)
    out["uniform"] = dict(lo=0.35, hi=1.65, mean=1.0)
    return out


def g_facts():
    """Largest |d log g / du| (per day) of every form, on a fine grid."""
    u = np.linspace(0.0, 2000.0, 400001)
    out = {}
    for f in G_MAX:
        lg = np.log(g_fun(f, u))
        out[f] = float(np.max(np.abs(np.diff(lg) / np.diff(u))))
    return out


# ----------------------------------------------------------------------------- parameter specs
# rates per day; e = (e12, e21, e23, e32); lam = visit-intensity factors per condition (per day, g ~ 1)
SPECS = {
    # development datasets (no ground truth shipped)
    "dataset_1": dict(seed=930101, frailty="subgroup", beta=0.7, delay=7.0, n=2000, q=(1 / 300, 1 / 110, 1 / 230, 1 / 55), d=(1 / 30000, 1 / 9000, 1 / 1800),
                      lam=(1 / 130, 1 / 40, 1 / 14), g_form="refractory", e=(0.10, 0.12, 0.08, 0.14),
                      pi0=(0.50, 0.35, 0.15), cens=(900, 1800)),
    "dataset_2": dict(seed=930102, frailty="gamma", beta=0.55, delay=10.0, n=1900, q=(1 / 220, 1 / 150, 1 / 170, 1 / 40), d=(1 / 25000, 1 / 10000, 1 / 1500),
                      lam=(1 / 183, 1 / 58, 1 / 20), g_form="early", e=(0.08, 0.10, 0.10, 0.12),
                      pi0=(0.55, 0.30, 0.15), cens=(900, 1800)),
    "dataset_3": dict(seed=930103, frailty="three", beta=0.8, delay=5.0, n=2100, q=(1 / 340, 1 / 80, 1 / 250, 1 / 75), d=(1 / 35000, 1 / 8000, 1 / 2000),
                      lam=(1 / 140, 1 / 45, 1 / 16), g_form="bump", e=(0.12, 0.09, 0.07, 0.15),
                      pi0=(0.45, 0.40, 0.15), cens=(900, 1800)),
    # hidden datasets (graded)
    "hidden_1": dict(seed=930201, frailty="gamma", beta=0.6, delay=8.0, n=2000, q=(1 / 200, 1 / 150, 1 / 150, 1 / 38), d=(1 / 28000, 1 / 9000, 1 / 1700),
                     lam=(1 / 235, 1 / 74, 1 / 26), g_form="rising", e=(0.10, 0.11, 0.09, 0.13),
                     pi0=(0.50, 0.35, 0.15), cens=(900, 1800)),
    "hidden_2": dict(seed=930202, frailty="subgroup", beta=0.75, delay=6.0, n=1950, q=(1 / 330, 1 / 85, 1 / 240, 1 / 80), d=(1 / 32000, 1 / 8500, 1 / 1900),
                     lam=(1 / 135, 1 / 42, 1 / 15), g_form="refractory", e=(0.12, 0.10, 0.08, 0.12),
                     pi0=(0.50, 0.30, 0.20), cens=(900, 1800)),
    "hidden_3": dict(seed=930203, frailty="three", beta=0.5, delay=12.0, n=2050, q=(1 / 190, 1 / 210, 1 / 180, 1 / 45), d=(1 / 26000, 1 / 11000, 1 / 1600),
                     lam=(1 / 115, 1 / 36, 1 / 12), g_form="bump", e=(0.09, 0.12, 0.10, 0.14),
                     pi0=(0.55, 0.30, 0.15), cens=(900, 1800)),
    "hidden_4": dict(seed=930204, frailty="subgroup", beta=0.7, delay=9.0, n=2000, q=(1 / 320, 1 / 72, 1 / 220, 1 / 62), d=(1 / 30000, 1 / 9500, 1 / 1800),
                     lam=(1 / 175, 1 / 56, 1 / 19), g_form="early", e=(0.11, 0.09, 0.07, 0.15),
                     pi0=(0.45, 0.40, 0.15), cens=(900, 1800)),
    "hidden_5": dict(seed=930205, frailty="uniform", beta=0.65, delay=5.0, n=2000, q=(1 / 250, 1 / 120, 1 / 135, 1 / 88), d=(1 / 29000, 1 / 9000, 1 / 1750),
                     lam=(1 / 130, 1 / 39, 1 / 13), g_form="bump", e=(0.08, 0.12, 0.09, 0.12),
                     pi0=(0.50, 0.35, 0.15), cens=(900, 1800)),
    "hidden_6": dict(seed=930206, frailty="three", beta=0.8, delay=10.0, n=1950, q=(1 / 280, 1 / 100, 1 / 150, 1 / 50), d=(1 / 27000, 1 / 10000, 1 / 1650),
                     lam=(1 / 120, 1 / 37, 1 / 15), g_form="refractory", e=(0.10, 0.10, 0.10, 0.13),
                     pi0=(0.50, 0.30, 0.20), cens=(900, 1800)),
}


def emission(e):
    e12, e21, e23, e32 = e
    return np.array([[1 - e12, e12, 0.0], [e21, 1 - e21 - e23, e23], [0.0, e32, 1 - e32]])


def simulate(spec, seed=None):
    """One cohort. Returns (visits rows [patient, time, condition], patients rows [patient, exit, died],
    summary). Conditions are 1-based in the files."""
    rng = np.random.default_rng(spec["seed"] if seed is None else seed)
    q12, q21, q23, q32 = spec["q"]
    d1, d2, d3 = spec["d"]
    lam = np.asarray(spec["lam"], float)
    gform, gmax = spec["g_form"], G_MAX[spec["g_form"]]
    E = emission(spec["e"])
    visits, patients = [], []
    n_true_jumps = 0
    n_urgent = 0
    for p in range(spec["n"]):
        z = draw_frailty(spec["frailty"], rng)
        r12, r23 = q12 * z, q23 * z
        out_rate = np.array([r12 + d1, q21 + r23 + d2, q32 + d3])
        cens = rng.uniform(*spec["cens"])
        x = int(rng.choice(3, p=spec["pi0"]))
        t, last = 0.0, 0.0
        visits.append((p, 0.0, int(rng.choice(3, p=E[x])) + 1))
        died = 0
        pend = np.inf                                       # time of the pending urgent visit, if any
        while True:
            tj = t + rng.exponential(1.0 / out_rate[x])
            tv = t + rng.exponential(1.0 / (lam[x] * gmax))
            tn = min(tj, tv, pend)
            if tn >= cens:
                t = cens
                break
            if pend <= tj and pend <= tv:                   # the urgent visit
                t = pend
                visits.append((p, t, int(rng.choice(3, p=E[x])) + 1))
                last, pend = t, np.inf
                n_urgent += 1
                continue
            if tv < tj:
                t = tv
                if rng.uniform() < g_fun(gform, t - last) / gmax:
                    visits.append((p, t, int(rng.choice(3, p=E[x])) + 1))
                    last, pend = t, np.inf
                continue
            t = tj
            n_true_jumps += 1
            x_old = x
            if x == 0:
                x = 1 if rng.uniform() < r12 / out_rate[0] else -1
            elif x == 1:
                r = rng.uniform() * out_rate[1]
                x = 0 if r < q21 else (2 if r < q21 + r23 else -1)
            else:
                x = 1 if rng.uniform() < q32 / out_rate[2] else -1
            if x < 0:
                died = 1
                break
            if x > x_old and not np.isfinite(pend) and rng.uniform() < spec["beta"]:
                pend = t + rng.exponential(spec["delay"])
        patients.append((p, t, died))
    summary = dict(n_patients=spec["n"], n_visits=len(visits), n_deaths=int(sum(r[2] for r in patients)),
                   n_true_jumps=n_true_jumps, n_urgent=n_urgent)
    return visits, patients, summary


def write_dataset(spec, out, prefix=""):
    visits, patients, summary = simulate(spec)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{prefix}visits.csv", "w", newline="\n") as fh:
        fh.write("patient,time,condition\n")
        prev = None
        for p, t, c in visits:
            tt = round(t, 3)
            if prev is not None and prev[0] == p and tt <= prev[1]:     # keep times strictly increasing
                tt = round(prev[1] + 0.001, 3)
            fh.write(f"{p},{tt:.3f},{c}\n")
            prev = (p, tt)
    last_visit = {}
    for p, t, c in visits:
        last_visit[p] = t
    with open(out / f"{prefix}patients.csv", "w", newline="\n") as fh:
        fh.write("patient,exit,died\n")
        for p, t, died in patients:
            te = max(round(t, 3), round(last_visit[p], 3) + 0.001)    # exit strictly after the last visit
            fh.write(f"{p},{te:.3f},{died}\n")
    return summary


def truth_of(spec):
    q12, q21, q23, q32 = spec["q"]
    return {"q12": q12, "q21": q21, "q23": q23, "q32": q32}


def main():
    out = Path(sys.argv[1])
    dev_truth = sys.argv[sys.argv.index("--dev-truth") + 1] if "--dev-truth" in sys.argv else None
    truth, devt = {}, {}
    for name, spec in SPECS.items():
        if name.startswith("dataset_"):
            s = write_dataset(spec, out / "environment" / "data" / name)
            devt[name] = {**truth_of(spec), "summary": s}
        else:
            write_dataset(spec, out / "tests" / "data" / name, prefix="hidden_")
            truth[name] = truth_of(spec)
    (out / "tests" / "data").mkdir(parents=True, exist_ok=True)
    with open(out / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        fh.write(json.dumps(truth, indent=1, sort_keys=True) + "\n")
    if dev_truth:
        with open(dev_truth, "w", newline="\n") as fh:
            fh.write(json.dumps(devt, indent=1, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
