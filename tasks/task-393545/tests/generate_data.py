"""Generate the development and hidden datasets of fleet-tyre-replacement-counterfactual-schemes, with the exact
values the program must estimate (ground truth by construction; nothing is fitted).

Model (stated in instruction.md). A fleet of vans, one operator per van, observed monthly. Tread depth of the van's
tyre set takes the values 8.0, 7.8, ..., 1.6 mm (state x = 0..32, tread = 8.0 - 0.2 x). Each month the operator sees
the tread and two private shocks and either keeps the tyres (cost c(x) EUR this month) or replaces them (cost R_i
minus any bonus paid for that replacement); at 1.6 mm replacement is mandatory. Shocks sigma * eps, eps standard
Gumbel, independent across options, months and vans. Each operator minimises expected discounted cost with the
monthly discount factor beta. Monthly tread loss j in {0, ..., 5} steps of 0.2 mm, iid with law g; a loss reaching
1.6 mm is recorded as 1.6 mm. A replacement in month t gives tread 8.0 - 0.2 j at month t + 1.
One temporary trade-in programme: bonus b EUR on every replacement in months S..E (1-based, inclusive) of tyres with
tread <= max_tread mm, announced at the start of month A; before A nobody expected any bonus, after E nobody expects
one. The fleet is in the steady state of the no-bonus behaviour at month 1.

Scored, per scheme in schemes.json (a permanent bonus of bonus_eur on every replacement of tyres with tread
<= max_tread_mm, expected to last forever): change = (fleet long-run replacement rate under the scheme) /
(fleet long-run replacement rate without bonus) - 1, the fleet rate being the average over the dataset's vans of each
van's long-run fraction of months with a replacement. Computed exactly from each van's own R_i by solving the
stationary dynamic programme (Newton iterations to 1e-13, checked against plain value iteration) and the stationary
distribution of the controlled tread chain.

Usage: python3 generate_data.py --task-dir <task folder>   (writes environment/data and tests/data)
       python3 generate_data.py --check <task folder>       (regenerates into a temporary directory and compares
                                                            every file byte for byte)
"""
import argparse
import filecmp
import json
import os
import sys
import tempfile

import numpy as np

X = 33
TREAD = 8.0 - 0.2 * np.arange(X)
J = 6


def logistic(mm, width):
    return 1.0 / (1.0 + np.exp(-((mm - TREAD) / width)))


# keep-cost shapes (EUR per month as a function of the state x); c(0) = 0, non-decreasing in x
def cost(spec):
    xs = np.arange(X, dtype=float)
    kind = spec[0]
    if kind == "lin_logistic":            # fuel/grip loss + a smooth rise of risk around a tread level
        _, a, h, mm, w = spec
        c = a * xs + h * logistic(mm, w)
    elif kind == "power":                 # convex deterioration
        _, a, p = spec
        c = a * xs ** p
    elif kind == "step_quad":             # insurer surcharge below a tread level + convex wear cost
        _, a, q, h, mm = spec
        c = a * xs + q * xs ** 2 + h * (TREAD < mm - 1e-9)
    elif kind == "two_logistic":          # two risk rises (wet grip, then legal margin)
        _, a, h1, mm1, w1, h2, mm2, w2 = spec
        c = a * xs + h1 * logistic(mm1, w1) + h2 * logistic(mm2, w2)
    else:
        raise ValueError(kind)
    c = c - c[0]
    assert np.all(np.diff(c) >= -1e-12) and c[0] == 0.0 and c.max() <= 400.0
    return c


def draw_R(spec, n, rng):
    kind = spec[0]
    if kind == "points":
        _, vals, probs = spec
        R = rng.choice(np.asarray(vals, float), size=n, p=np.asarray(probs, float))
    elif kind == "lognormal":
        _, med, sd = spec
        R = np.exp(rng.normal(np.log(med), sd, n))
    elif kind == "bimodal":
        _, p1, m1, s1, m2, s2 = spec
        R = np.where(rng.random(n) < p1, rng.normal(m1, s1, n), rng.normal(m2, s2, n))
    elif kind == "uniform":
        _, lo, hi = spec
        R = rng.uniform(lo, hi, n)
    elif kind == "gamma":
        _, shape, mean = spec
        R = rng.gamma(shape, mean / shape, n)
    else:
        raise ValueError(kind)
    R = np.round(np.clip(R, 320.0, 1450.0), 2)          # stated support [300, 1500], with margin
    return R


def keep_trans(g):
    F = np.zeros((X, X))
    for x in range(X):
        for j, pj in enumerate(g):
            F[x, min(x + j, X - 1)] += pj
    return F


def bellman(V, u0, u1, beta, F):
    EV = V @ F.T
    v0 = u0[None, :] + beta * EV
    v1 = u1 + beta * EV[:, :1]
    v0[:, -1] = -np.inf                                    # 1.6 mm: replacement mandatory
    m = np.maximum(v0, v1)
    TV = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
    return TV, np.exp(v1 - TV)


def solve(c, R, sigma, beta, F, bonus):
    """stationary soft values (sigma units) and replacement probabilities for every R (Newton iterations, stopped
    when the Bellman residual is at the level of floating-point rounding of the values)"""
    R = np.asarray(R, float)
    u0 = -c / sigma
    u1 = -(R[:, None] - bonus[None, :]) / sigma
    V = np.zeros((len(R), X))
    I = np.eye(X)
    B = np.tile(F[0], (X, 1))
    for _ in range(60):
        TV, p = bellman(V, u0, u1, beta, F)
        if np.abs(TV - V).max() < 1e-13 * (1.0 + np.abs(TV).max()):
            V = TV
            break
        P = F[None] + p[:, :, None] * (B - F)[None]
        V = V - np.linalg.solve(I[None] - beta * P, (V - TV)[:, :, None])[:, :, 0]
    TV, p = bellman(V, u0, u1, beta, F)
    if np.abs(TV - V).max() > 1e-11 * (1.0 + np.abs(TV).max()):
        raise RuntimeError("Newton iteration did not converge")
    TV, p = bellman(V, u0, u1, beta, F)
    return V, p


def check_value_iteration(c, R, sigma, beta, F, bonus, V):
    """independent check of the Newton solution by plain value iteration (contraction, to 1e-11)"""
    u0 = -c / sigma
    u1 = -(np.asarray(R, float)[:, None] - bonus[None, :]) / sigma
    W = np.zeros_like(V)
    scale = 1.0 + np.abs(V).max()
    for _ in range(200000):
        TW, _ = bellman(W, u0, u1, beta, F)
        done = np.abs(TW - W).max() < 1e-12 * scale * (1 - beta)
        W = TW
        if done:
            break
    assert np.abs(W - V).max() < 1e-8 * scale, np.abs(W - V).max()


def stationary_dist(p, F):
    """stationary distributions of the controlled tread chains, one per row of p"""
    B = np.tile(F[0], (X, 1))
    out = np.empty_like(p)
    for k in range(p.shape[0]):
        P = F + p[k][:, None] * (B - F)
        M = np.vstack([P.T - np.eye(X), np.ones(X)])
        rhs = np.zeros(X + 1)
        rhs[-1] = 1.0
        pi = np.linalg.lstsq(M, rhs, rcond=None)[0]
        assert pi.min() > -1e-12
        pi = np.clip(pi, 0.0, None)
        out[k] = pi / pi.sum()
        assert np.abs(out[k] @ P - out[k]).max() < 1e-12
    return out


def bonus_vec(amount, max_tread):
    return float(amount) * (TREAD <= max_tread + 1e-9)


def programme_ccps(c, R, sigma, beta, F, prog, T):
    """replacement probabilities p[t, k, x] for months t = 1..T (index t-1)"""
    zero = np.zeros(X)
    V0, p0 = solve(c, R, sigma, beta, F, zero)
    A, S, E = prog["announced_month"], prog["first_month"], prog["last_month"]
    b = bonus_vec(prog["bonus_eur"], prog["max_tread_mm"])
    u0 = -c / sigma
    P = np.empty((T, len(R), X))
    P[:] = p0[None]
    V = V0
    for t in range(E, A - 1, -1):                          # backward induction over the announced months
        bt = b if S <= t <= E else zero
        V, p = bellman(V, u0, -(np.asarray(R)[:, None] - bt[None, :]) / sigma, beta, F)
        P[t - 1] = p
    return P, p0


def simulate(spec, rng):
    N, T = spec["vans"], spec["months"]
    c = cost(spec["cost"])
    R = draw_R(spec["R"], N, rng)
    g = np.asarray(spec["wear"], float)
    assert len(g) == J and abs(g.sum() - 1) < 1e-12
    F = keep_trans(g)
    uniq, inv = np.unique(R, return_inverse=True)
    P, p0 = programme_ccps(c, uniq, spec["sigma"], spec["beta"], F, spec["programme"], T)
    pi0 = stationary_dist(p0, F)
    x = np.empty((N, T), np.int64)
    d = np.empty((N, T), np.int64)
    cg = np.cumsum(g)
    u = rng.random(N)
    cpi = np.cumsum(pi0, axis=1)
    x[:, 0] = np.minimum((u[:, None] > cpi[inv]).sum(1), X - 1)
    for t in range(T):
        d[:, t] = rng.random(N) < P[t][inv, x[:, t]]
        if t + 1 < T:
            base = np.where(d[:, t] == 1, 0, x[:, t])
            j = np.minimum(np.searchsorted(cg, rng.random(N), side="right"), J - 1)
            x[:, t + 1] = np.minimum(base + j, X - 1)
    assert np.all(d[x == X - 1] == 1)
    return c, R, uniq, inv, F, x, d


def truth(spec, c, R, uniq, inv, F):
    zero = np.zeros(X)
    V, p = solve(c, uniq, spec["sigma"], spec["beta"], F, zero)
    check_value_iteration(c, uniq[:3], spec["sigma"], spec["beta"], F, zero, V[:3])
    base = (stationary_dist(p, F) * p).sum(1)[inv].mean()
    out = {}
    for i, sc in enumerate(spec["schemes"], 1):
        b = bonus_vec(sc["bonus_eur"], sc["max_tread_mm"])
        Vs, ps = solve(c, uniq, spec["sigma"], spec["beta"], F, b)
        check_value_iteration(c, uniq[:3], spec["sigma"], spec["beta"], F, b, Vs[:3])
        rate = (stationary_dist(ps, F) * ps).sum(1)[inv].mean()
        out[f"change_{i}"] = rate / base - 1.0
    return out, base


def lin(a, h, mm, w):
    return ["lin_logistic", a, h, mm, w]


SPECS = {
    # development datasets (shipped to the agent, no truth shipped)
    "dataset_1": dict(seed=5451, vans=4000, months=84, beta=0.970, sigma=40.0, cost=lin(1.5, 60.0, 3.0, 0.20),
                      R=["points", [420.0, 650.0, 900.0], [0.3, 0.5, 0.2]], wear=[0.05, 0.20, 0.35, 0.25, 0.10, 0.05],
                      programme=dict(announced_month=31, first_month=35, last_month=40, bonus_eur=150, max_tread_mm=8.0),
                      schemes=[dict(bonus_eur=150, max_tread_mm=8.0), dict(bonus_eur=150, max_tread_mm=2.6)]),
    "dataset_2": dict(seed=5452, vans=3500, months=84, beta=0.990, sigma=35.0, cost=["power", 0.022, 2.5],
                      R=["lognormal", 620.0, 0.35], wear=[0.10, 0.30, 0.30, 0.20, 0.10, 0.00],
                      programme=dict(announced_month=25, first_month=28, last_month=33, bonus_eur=200, max_tread_mm=3.0),
                      schemes=[dict(bonus_eur=120, max_tread_mm=8.0), dict(bonus_eur=200, max_tread_mm=2.4)]),
    "dataset_3": dict(seed=5453, vans=4000, months=84, beta=0.940, sigma=50.0, cost=["step_quad", 1.0, 0.06, 40.0, 3.0],
                      R=["uniform", 450.0, 1000.0], wear=[0.02, 0.18, 0.40, 0.25, 0.10, 0.05],
                      programme=dict(announced_month=37, first_month=42, last_month=45, bonus_eur=180, max_tread_mm=3.4),
                      schemes=[dict(bonus_eur=100, max_tread_mm=8.0), dict(bonus_eur=150, max_tread_mm=2.8)]),
    # hidden datasets (verifier only)
    "hidden_1": dict(seed=7351, vans=4000, months=84, beta=0.970, sigma=40.0, cost=lin(1.5, 70.0, 3.0, 0.15),
                     R=["points", [330.0, 650.0, 950.0], [0.15, 0.55, 0.30]], wear=[0.05, 0.20, 0.35, 0.25, 0.10, 0.05],
                     programme=dict(announced_month=31, first_month=35, last_month=40, bonus_eur=150, max_tread_mm=8.0),
                     schemes=[dict(bonus_eur=200, max_tread_mm=8.0), dict(bonus_eur=200, max_tread_mm=2.6)]),
    "hidden_2": dict(seed=7352, vans=4000, months=84, beta=0.990, sigma=35.0, cost=["power", 0.02, 2.5],
                     R=["lognormal", 600.0, 0.45], wear=[0.05, 0.20, 0.35, 0.25, 0.10, 0.05],
                     programme=dict(announced_month=31, first_month=35, last_month=40, bonus_eur=200, max_tread_mm=3.0),
                     schemes=[dict(bonus_eur=120, max_tread_mm=8.0), dict(bonus_eur=150, max_tread_mm=2.6)]),
    "hidden_3": dict(seed=7353, vans=4000, months=84, beta=0.935, sigma=30.0, cost=["step_quad", 0.8, 0.05, 45.0, 3.0],
                     R=["bimodal", 0.35, 380.0, 30.0, 800.0, 80.0], wear=[0.08, 0.25, 0.32, 0.20, 0.10, 0.05],
                     programme=dict(announced_month=31, first_month=35, last_month=40, bonus_eur=150, max_tread_mm=3.2),
                     schemes=[dict(bonus_eur=120, max_tread_mm=8.0), dict(bonus_eur=150, max_tread_mm=2.6)]),
    "hidden_4": dict(seed=7354, vans=4000, months=84, beta=0.990, sigma=45.0, cost=lin(2.2, 30.0, 2.6, 0.30),
                     R=["uniform", 400.0, 1000.0], wear=[0.04, 0.16, 0.38, 0.26, 0.12, 0.04],
                     programme=dict(announced_month=31, first_month=34, last_month=39, bonus_eur=200, max_tread_mm=8.0),
                     schemes=[dict(bonus_eur=150, max_tread_mm=8.0), dict(bonus_eur=200, max_tread_mm=2.4)]),
    # hidden_5 was regenerated (2026-10-24) after a profile-likelihood check showed change_1 weakly determined in its
    # first design (targeted programme, sigma 55, gamma shape 6 with 6 % of vans at the 320 EUR clip): the data were
    # made more informative, the tolerance was not changed (docs/task-393545/PROJECT_LOG.md section 6)
    "hidden_5": dict(seed=7355, vans=4000, months=84, beta=0.955, sigma=45.0,
                     cost=["two_logistic", 1.2, 35.0, 3.8, 0.4, 60.0, 2.2, 0.2],
                     R=["gamma", 8.0, 700.0], wear=[0.03, 0.17, 0.30, 0.30, 0.15, 0.05],
                     programme=dict(announced_month=29, first_month=35, last_month=42, bonus_eur=180, max_tread_mm=8.0),
                     schemes=[dict(bonus_eur=150, max_tread_mm=8.0), dict(bonus_eur=120, max_tread_mm=3.0)]),
    "hidden_6": dict(seed=7356, vans=4000, months=84, beta=0.980, sigma=38.0, cost=["step_quad", 1.4, 0.08, 0.0, 3.0],
                     R=["points", [360.0, 1100.0], [0.4, 0.6]], wear=[0.06, 0.24, 0.34, 0.22, 0.10, 0.04],
                     programme=dict(announced_month=41, first_month=44, last_month=49, bonus_eur=120, max_tread_mm=8.0),
                     schemes=[dict(bonus_eur=120, max_tread_mm=8.0), dict(bonus_eur=160, max_tread_mm=2.4)]),
}


def write_dataset(name, spec, outdir, prefix):
    rng = np.random.default_rng(spec["seed"])
    c, R, uniq, inv, F, x, d = simulate(spec, rng)
    os.makedirs(outdir, exist_ok=True)
    N, T = x.shape
    lines = ["van,month,tread_mm,replaced"]
    for i in range(N):
        for t in range(T):
            lines.append(f"{i + 1},{t + 1},{TREAD[x[i, t]]:.1f},{d[i, t]}")
    with open(os.path.join(outdir, prefix + "log.csv"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(outdir, prefix + "programme.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(spec["programme"], fh, indent=2)
        fh.write("\n")
    with open(os.path.join(outdir, prefix + "schemes.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(spec["schemes"], fh, indent=2)
        fh.write("\n")
    tr, base = truth(spec, c, R, uniq, inv, F)
    forced = d[x == X - 1].sum() / d.sum()
    facts = dict(vans=N, months=T, replacements=int(d.sum()), rate=float(d.mean()), base_rate=float(base),
                 forced_share=float(forced), R_min=float(R.min()), R_max=float(R.max()), c_max=float(c[:-1].max()))
    assert forced < 0.30, (name, forced)
    return tr, facts


def generate(task_dir):
    truths, facts = {}, {}
    for name, spec in SPECS.items():
        if name.startswith("dataset_"):
            tr, f = write_dataset(name, spec, os.path.join(task_dir, "environment", "data", name), "")
        else:
            tr, f = write_dataset(name, spec, os.path.join(task_dir, "tests", "data", name), "hidden_")
            truths[name] = {k: round(v, 10) for k, v in tr.items()}
        facts[name] = dict(f, **{k: round(v, 6) for k, v in tr.items()})
    with open(os.path.join(task_dir, "tests", "data", "ground_truth.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(truths, fh, indent=2, sort_keys=True)
        fh.write("\n")
    return facts


def compare(task_dir):
    with tempfile.TemporaryDirectory() as tmp:
        generate(tmp)
        bad = []
        for sub in ("environment/data", "tests/data"):
            for root, _, files in os.walk(os.path.join(tmp, sub)):
                for f in files:
                    new = os.path.join(root, f)
                    old = os.path.join(task_dir, os.path.relpath(new, tmp))
                    if not os.path.isfile(old) or not filecmp.cmp(new, old, shallow=False):
                        bad.append(os.path.relpath(new, tmp))
        print("generator reproduces every file byte for byte" if not bad else f"MISMATCH: {bad}")
        return not bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task-dir")
    ap.add_argument("--check")
    a = ap.parse_args()
    if a.check:
        sys.exit(0 if compare(a.check) else 1)
    facts = generate(a.task_dir)
    print(json.dumps(facts, indent=1))
