"""Synthetic monthly labour-force panels for employment-state-dependence-misreported-panel.

Generative model (per dataset: `N` persons, months t = 0, ..., 36):

  * true employment state s_t in {0, 1} (1 = employed), never recorded directly; for every month t (including the
    400 months of burn-in before month 0)
        P(s_t = 1 | alpha, W_t, x_t, earlier states) = F(alpha + W_t + beta * x_t + gamma * s_{t-1}),
    F the logistic function;
  * alpha: one value per person, i.i.d. across persons from a law whose FORM differs between datasets (`alpha`:
    normal, two-component normal mixture, skewed, uniform, two or three points; continuous laws are represented on
    a grid of spacing 0.01, which is the law actually sampled), shifted by `shift` and truncated to [-6, 6];
  * W_t: a hidden, piecewise-constant, stationary process per person, independent of alpha, of the outreach and of
    the other persons, not influenced by the states, mean 0, |W_t| <= 3; in every month it keeps its value with
    probability at least 0.92 whatever its past (every form here: at least 0.93). Its FORM differs between datasets (`W`): two- or three-level regime
    switching, a nearest-neighbour birth-death walk, a slow regime plus a fast redraw component, rare deep troughs,
    a non-reversible three-level cycle, or a semi-Markov two-regime process whose switching hazard grows with the
    time spent in the regime (not memoryless). Every form is a finite Markov chain, on an augmented state space for
    the semi-Markov form, so its stationary law is computed exactly;
  * outreach x_t in {0, 1}: assigned independently for every person-month with probability `px`;
  * stationary start: the process is run for 400 months before month 0 from the stationary law of W;
  * reports: `reported` = s_t, except that an employed person is reported not employed with probability e1 and a
    non-employed person is reported employed with probability e0, independently across months given the states;
  * verification: in each person-month, independently of everything else with probability VERIFY_P = 0.10, the
    true state is also recorded from administrative records (`verified` = s_t); otherwise `verified` = -1.

Truth (tests/data/ground_truth.json), known by construction (nothing is fitted; the oracle plays no part):
  gamma  the generating state-dependence coefficient;
  delta  E[F(alpha + W + gamma) - F(alpha + W)] with alpha from its law and W from the stationary law of W_t,
         independent, computed exactly as a finite sum over the alpha grid and the chain's states (rounded to 12
         decimals so the file is identical on every platform).
With numpy 1.26.4 a run reproduces every file byte for byte (fixed per-dataset seeds).

usage: python3 generate_data.py <task_dir>   (writes <task_dir>/environment/data/dataset_*/panel.csv and
                                              <task_dir>/tests/data/hidden_*/hidden_panel.csv + ground_truth.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

T_MONTHS = 37
BURN = 400
VERIFY_P = 0.10


def F(z):
    return 1.0 / (1.0 + np.exp(-z))


def stationary(P):
    n = P.shape[0]
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1.0
    return np.linalg.lstsq(A, b, rcond=None)[0]


def w_form(kind):
    """(levels per state, transition matrix) of W as a finite Markov chain, levels centred to stationary mean 0."""
    if kind == "switch3":
        lv = [-1.5, 0.0, 1.2]; pm = np.array([0.25, 0.4, 0.35])
        P = 0.92 * np.eye(3) + 0.08 * np.tile(pm, (3, 1))
    elif kind == "twoscale":            # slow two-regime component plus a fast three-level redraw component
        Pa = np.array([[0.985, 0.015], [0.015, 0.985]]); a = np.array([-0.9, 0.9])
        pb = np.array([0.3, 0.4, 0.3]); Pb = 0.94 * np.eye(3) + 0.06 * np.tile(pb, (3, 1)); c = np.array([-1.0, 0.0, 1.0])
        lv = (a[:, None] + c[None, :]).ravel(); P = np.kron(Pa, Pb)
    elif kind == "twoscale_b":
        Pa = np.array([[0.98, 0.02], [0.03, 0.97]]); a = np.array([-0.7, 1.0])
        Pb = 0.94 * np.eye(2) + 0.06 * np.full((2, 2), 0.5); c = np.array([-0.8, 0.8])
        lv = (a[:, None] + c[None, :]).ravel(); P = np.kron(Pa, Pb)
    elif kind in ("birthdeath9", "birthdeath5"):
        n, m = (9, 0.035) if kind == "birthdeath9" else (5, 0.03)
        lv = np.linspace(-2.0, 2.0, n); P = np.zeros((n, n))
        for i in range(n - 1):
            P[i, i + 1] = P[i + 1, i] = m
        P[np.arange(n), np.arange(n)] = 1 - P.sum(1)
    elif kind == "skewjump":            # rare deep troughs: redraw from a skewed marginal
        lv = [-2.4, -0.4, 0.5, 1.2]; pm = np.array([0.12, 0.3, 0.38, 0.2])
        P = 0.93 * np.eye(4) + 0.07 * np.tile(pm, (4, 1))
    elif kind == "cyclic3":             # non-reversible: low -> middle -> high -> low
        lv = [-1.6, 0.1, 1.3]; P = [[0.94, 0.06, 0.0], [0.0, 0.95, 0.05], [0.06, 0.0, 0.94]]
    elif kind == "semi2":               # two regimes, switching hazard 0.01 + 0.005 d after d months, at most 0.07
        D = 13; lvl = (-1.2, 1.0); lv = []; P = np.zeros((2 * D, 2 * D))
        for r in range(2):
            for d in range(D):
                h = min(0.01 + 0.005 * d, 0.07)
                i = r * D + d
                P[i, (1 - r) * D] = h
                P[i, r * D + min(d + 1, D - 1)] += 1 - h
                lv.append(lvl[r])
    else:
        raise ValueError(kind)
    lv = np.asarray(lv, float); P = np.asarray(P, float)
    pi = stationary(P)
    return lv - pi @ lv, P, pi


def alpha_form(kind):
    """(support, weights) of the alpha law."""
    x = np.round(np.linspace(-6.0, 6.0, 1201), 2)
    if kind == "normal":
        w = np.exp(-0.5 * ((x - 1.7) / 1.1) ** 2)
    elif kind == "normal_b":
        w = np.exp(-0.5 * ((x - 1.3) / 1.3) ** 2)
    elif kind == "bimodal":
        w = 0.35 * np.exp(-0.5 * ((x + 0.1) / 0.6) ** 2) / 0.6 + 0.65 * np.exp(-0.5 * ((x - 2.7) / 0.7) ** 2) / 0.7
    elif kind == "skew":
        z = (x - 3.0) / 1.3; w = np.exp(-0.5 * z ** 2) * (1 + np.tanh(-2.0 * z))
    elif kind == "uniform":
        w = ((x >= -0.3) & (x <= 3.7)).astype(float)
    elif kind == "points2":
        x = np.array([0.2, 2.6]); w = np.array([0.3, 0.7])
    elif kind == "points3":
        x = np.array([-0.4, 1.6, 3.3]); w = np.array([0.2, 0.5, 0.3])
    else:
        raise ValueError(kind)
    return x, w / w.sum()


SPECS = {
    "dataset_1": dict(seed=11, N=3900, alpha="normal_b", shift=-0.6, W="switch3", gamma=1.2, beta=1.4, px=0.45, e0=0.03, e1=0.03),
    "dataset_2": dict(seed=12, N=4000, alpha="skew", shift=-0.8, W="birthdeath5", gamma=1.5, beta=1.3, px=0.4, e0=0.04, e1=0.025),
    "dataset_3": dict(seed=13, N=3800, alpha="points2", shift=-0.5, W="twoscale_b", gamma=1.0, beta=1.5, px=0.5, e0=0.025, e1=0.04),
    "hidden_1": dict(seed=21, N=4000, alpha="normal", shift=-0.6, W="birthdeath9", gamma=1.4, beta=1.4, px=0.45, e0=0.03, e1=0.04),
    "hidden_2": dict(seed=22, N=4200, alpha="bimodal", shift=-0.4, W="twoscale", gamma=0.9, beta=1.5, px=0.45, e0=0.04, e1=0.03),
    "hidden_3": dict(seed=23, N=3800, alpha="points3", shift=-0.7, W="skewjump", gamma=1.7, beta=1.4, px=0.5, e0=0.025, e1=0.035),
    "hidden_4": dict(seed=24, N=4000, alpha="skew", shift=-0.9, W="cyclic3", gamma=1.1, beta=1.5, px=0.45, e0=0.035, e1=0.025),
    "hidden_5": dict(seed=25, N=3900, alpha="uniform", shift=-0.5, W="semi2", gamma=0.8, beta=1.6, px=0.4, e0=0.045, e1=0.03),
}



def alpha_law(p):
    """The alpha law of a dataset: the form shifted by `shift`, truncated to [-6, 6] and renormalised."""
    ax, aw = alpha_form(p["alpha"])
    ax = np.round(ax + p.get("shift", 0.0), 2)
    keep = np.abs(ax) <= 6.0
    return ax[keep], aw[keep] / aw[keep].sum()


def truth(p):
    ax, aw = alpha_law(p); lv, P, pi = w_form(p["W"])
    s = ax[:, None] + lv[None, :]
    # rounded to 12 decimals so the file is identical on every platform (the exact sum differs in the last bit)
    return {"gamma": float(p["gamma"]), "delta": round(float(aw @ (F(s + p["gamma"]) - F(s)) @ pi), 12)}


def simulate(p, seed=None):
    """Reports R, verified states V (-1 where not verified), outreach X and true states S, each (N, months)."""
    rng = np.random.default_rng(p["seed"] if seed is None else seed)
    N, g, b, px, e0, e1 = p["N"], p["gamma"], p["beta"], p["px"], p["e0"], p["e1"]
    ax, aw = alpha_law(p); lv, P, pi = w_form(p["W"])
    alpha = ax[rng.choice(len(ax), size=N, p=aw)]
    cP = np.cumsum(P, axis=1); cP[:, -1] = 1.0
    j = rng.choice(len(lv), size=N, p=pi)
    s = np.zeros(N, np.int64)
    T = p.get("T", T_MONTHS)
    S = np.zeros((N, T), np.int64); X = np.zeros((N, T), np.int64)
    for t in range(-BURN, T):
        j = np.minimum((rng.random(N)[:, None] > cP[j]).sum(1), len(lv) - 1)
        x = (rng.random(N) < px).astype(np.int64)
        s = (rng.random(N) < F(alpha + lv[j] + b * x + g * s)).astype(np.int64)
        if t >= 0:
            S[:, t] = s; X[:, t] = x
    u = rng.random((N, T))
    R = np.where(S == 1, u >= e1, u < e0).astype(np.int64)
    V = np.where(rng.random((N, T)) < VERIFY_P, S, -1).astype(np.int64)
    return R, V, X, S


def write(R, V, X, path):
    N, T = R.shape
    lines = ["person,month,reported,verified,outreach"]
    for i in range(N):
        for t in range(T):
            lines.append(f"{i + 1},{t},{R[i, t]},{V[i, t]},{X[i, t]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        fh.write("\n".join(lines) + "\n")


def main(task_dir):
    task = Path(task_dir).resolve()
    truths = {}
    for name, p in SPECS.items():
        R, V, X, _ = simulate(p)
        if name.startswith("hidden_"):
            write(R, V, X, task / "tests" / "data" / name / "hidden_panel.csv")
            truths[name] = truth(p)
        else:
            write(R, V, X, task / "environment" / "data" / name / "panel.csv")
    with open(task / "tests" / "data" / "ground_truth.json", "w", newline="\n") as fh:
        json.dump(truths, fh, indent=2)
        fh.write("\n")


if __name__ == "__main__":
    main(sys.argv[1])
