"""Candidate dataset family (prototype of tests/generate_data.py)."""
import numpy as np
from gen import F, stat_dist


def w_form(kind):
    """(levels, P) of a finite-state chain; every state keeps its level with probability >= 0.85."""
    if kind == "switch2":
        lv = [-1.3, 1.1]; P = [[0.946, 0.054], [0.066, 0.934]]
    elif kind == "switch3":
        lv = [-1.5, 0.0, 1.2]; q = 0.10; pm = np.array([0.25, 0.4, 0.35])
        P = (1 - q) * np.eye(3) + q * np.tile(pm, (3, 1))
    elif kind == "twoscale":            # slow two-regime component x fast three-level redraw component
        Pa = np.array([[0.985, 0.015], [0.015, 0.985]]); a = np.array([-0.9, 0.9])
        pb = np.array([0.3, 0.4, 0.3]); Pb = 0.88 * np.eye(3) + 0.12 * np.tile(pb, (3, 1)); bb = np.array([-1.0, 0.0, 1.0])
        lv = (a[:, None] + bb[None, :]).ravel(); P = np.kron(Pa, Pb)
    elif kind == "twoscale_b":
        Pa = np.array([[0.98, 0.02], [0.03, 0.97]]); a = np.array([-0.7, 1.0])
        pb = np.array([0.5, 0.5]); Pb = 0.9 * np.eye(2) + 0.1 * np.tile(pb, (2, 1)); bb = np.array([-0.8, 0.8])
        lv = (a[:, None] + bb[None, :]).ravel(); P = np.kron(Pa, Pb)
    elif kind in ("birthdeath9", "birthdeath5"):
        n = 9 if kind == "birthdeath9" else 5
        lv = np.linspace(-2.0, 2.0, n); m = 0.07 if n == 9 else 0.06
        P = np.zeros((n, n))
        for i in range(n):
            if i > 0:
                P[i, i - 1] = m
            if i < n - 1:
                P[i, i + 1] = m
            P[i, i] = 1 - P[i].sum()
    elif kind == "skewjump":
        lv = [-2.4, -0.4, 0.5, 1.2]; pm = np.array([0.12, 0.3, 0.38, 0.2]); q = 0.13
        P = (1 - q) * np.eye(4) + q * np.tile(pm, (4, 1))
    elif kind == "cyclic3":             # non-reversible: low -> mid -> high -> low
        lv = [-1.6, 0.1, 1.3]; P = [[0.88, 0.12, 0.0], [0.0, 0.9, 0.1], [0.11, 0.0, 0.89]]
    lv = np.asarray(lv, float); P = np.asarray(P, float)
    pi = stat_dist(P)
    return lv - pi @ lv, P, pi


def alpha_form(kind):
    """(support, weights) of the alpha law (fine grid for continuous laws)."""
    x = np.linspace(-6, 6, 1201)
    if kind == "normal":
        w = np.exp(-0.5 * ((x - 1.7) / 1.1) ** 2)
    elif kind == "normal_b":
        w = np.exp(-0.5 * ((x - 1.3) / 1.3) ** 2)
    elif kind == "bimodal":
        w = 0.35 * np.exp(-0.5 * ((x + 0.1) / 0.6) ** 2) / 0.6 + 0.65 * np.exp(-0.5 * ((x - 2.7) / 0.7) ** 2) / 0.7
    elif kind == "points3":
        x = np.array([-0.4, 1.6, 3.3]); w = np.array([0.2, 0.5, 0.3])
    elif kind == "points2":
        x = np.array([0.2, 2.6]); w = np.array([0.3, 0.7])
    elif kind == "skew":
        z = (x - 3.0) / 1.3; w = np.exp(-0.5 * z ** 2) * (1 + np.tanh(-2.0 * z))
    elif kind == "uniform":
        w = ((x >= -0.3) & (x <= 3.7)).astype(float)
    return x, w / w.sum()


CONFIGS = {
    "dataset_1": dict(N=2800, alpha="normal_b", W="switch3", gamma=1.2, beta=0.6, e0=0.02, e1=0.02, px=0.3),
    "dataset_2": dict(N=3000, alpha="skew", W="birthdeath5", gamma=1.5, beta=0.5, e0=0.03, e1=0.01, px=0.25),
    "dataset_3": dict(N=2600, alpha="points2", W="twoscale_b", gamma=1.0, beta=0.8, e0=0.015, e1=0.03, px=0.35),
    "hidden_1": dict(N=3000, alpha="normal", W="birthdeath9", gamma=1.4, beta=0.7, e0=0.02, e1=0.03, px=0.3),
    "hidden_2": dict(N=3200, alpha="bimodal", W="twoscale", gamma=0.9, beta=0.5, e0=0.03, e1=0.015, px=0.3),
    "hidden_3": dict(N=2800, alpha="points3", W="skewjump", gamma=1.7, beta=0.8, e0=0.015, e1=0.025, px=0.35),
    "hidden_4": dict(N=3000, alpha="skew", W="cyclic3", gamma=1.1, beta=0.6, e0=0.025, e1=0.02, px=0.25),
    "hidden_5": dict(N=2900, alpha="uniform", W="switch2", gamma=0.8, beta=0.9, e0=0.01, e1=0.035, px=0.3),
}
T_MONTHS = 25
BURN = 400


def truth(cfg):
    ax, aw = alpha_form(cfg["alpha"]); lv, P, pi = w_form(cfg["W"])
    s = ax[:, None] + lv[None, :]
    return dict(gamma=cfg["gamma"], delta=float(aw @ (F(s + cfg["gamma"]) - F(s)) @ pi))


def simulate(cfg, seed):
    rng = np.random.default_rng(seed)
    N = cfg["N"]; g, b, e0, e1, px = cfg["gamma"], cfg["beta"], cfg["e0"], cfg["e1"], cfg["px"]
    ax, aw = alpha_form(cfg["alpha"]); lv, P, pi = w_form(cfg["W"])
    alpha = ax[rng.choice(len(ax), size=N, p=aw)]
    cP = np.cumsum(P, axis=1); cP[:, -1] = 1.0
    j = rng.choice(len(lv), size=N, p=pi)
    s = (rng.random(N) < F(alpha + lv[j])).astype(np.int64)
    S = np.zeros((N, T_MONTHS), np.int64); X = np.zeros((N, T_MONTHS), np.int64)
    for t in range(-BURN, T_MONTHS):
        j = (rng.random(N)[:, None] > cP[j]).sum(1)
        x = (rng.random(N) < px).astype(np.int64)
        s = (rng.random(N) < F(alpha + lv[j] + b * x + g * s)).astype(np.int64)
        if t >= 0:
            S[:, t] = s; X[:, t] = x
    u = rng.random((N, T_MONTHS))
    R = np.where(S == 1, (u >= e1), (u < e0)).astype(np.int64)
    return R, X, S
