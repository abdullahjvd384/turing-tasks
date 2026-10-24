"""Exp 3: pseudo-true (infinite data, pooled likelihood) fits of homogeneous models under a mixture truth.
Observed programme: temporary subsidy s_amt for x >= xe, months S..E, announced at A.
Counterfactuals: permanent subsidy s for x >= xt (several xt)."""
import sys
import numpy as np
from scipy.optimize import minimize
from ddc import X, trans, solve_stationary, window_ccps, stationary_dist, all_ccps, subvec, longrun_rate

g = np.array([0.15, 0.45, 0.30, 0.10])
F = trans(g)
xs = np.arange(X)
T, A, S, E = 84, 36, 42, 47
s_amt, xe = float(sys.argv[2]) if len(sys.argv) > 2 else 4.0, int(sys.argv[3]) if len(sys.argv) > 3 else 0
beta_true, sig_true = 0.98, 1.0
case = sys.argv[1] if len(sys.argv) > 1 else "two"
c_true = 0.06 * xs + 0.003 * xs ** 2
if case == "homog":
    Rk, wk = np.array([12.0]), np.array([1.0])
elif case == "two":
    Rk, wk = np.array([7.0, 16.0]), np.array([0.5, 0.5])
elif case == "skew":
    Rk, wk = np.array([6.0, 12.0, 24.0]), np.array([0.2, 0.5, 0.3])
CF = [(4.0, 0), (4.0, 12), (4.0, 20)]


def cf(c, R, w, sig, beta):
    base = np.dot(w, longrun_rate(c, R, sig, beta, F))
    return base, [np.dot(w, longrun_rate(c, R, sig, beta, F, subvec(s, xt))) / base - 1 for s, xt in CF]


P_true, p0_true = all_ccps(c_true, Rk, sig_true, beta_true, F, T, A, S, E, s_amt, xe)
K = len(Rk)
mk = np.empty((T, K, X))
for k in range(K):
    mk[0, k] = stationary_dist(p0_true[k], F)
for t in range(T - 1):
    for k in range(K):
        Pm = (1 - P_true[t, k])[:, None] * F + P_true[t, k][:, None] * F[0][None, :]
        mk[t + 1, k] = mk[t, k] @ Pm
m = np.einsum("k,tkx->tx", wk, mk)
pbar = np.einsum("k,tkx,tkx->tx", wk, mk, P_true) / m
N = 3000.0
knots = np.arange(0, X, 4)
kn = np.concatenate([knots, [X - 1]])


def unpack(th):
    inc = np.exp(th[:len(knots)])
    c = np.interp(xs, kn, np.concatenate([[0], np.cumsum(inc * np.diff(kn))]))
    return c, np.exp(th[len(knots)]), np.exp(th[len(knots) + 1])


def model_ccps(c, R, sig, beta, mode):
    if mode == "anticip":
        P, _ = all_ccps(c, [R], sig, beta, F, T, A, S, E, s_amt, xe)
    elif mode == "surprise":                 # operators learn of the programme only when it starts
        P, _ = all_ccps(c, [R], sig, beta, F, T, S, S, E, s_amt, xe)
    elif mode == "static":                   # reduced form: today's subsidy shifts today's choice only
        V0, p0 = solve_stationary(c, [R], sig, beta, F)
        P = np.repeat(p0[None], T, 0)
        for t in range(S, E + 1):
            Vw, pw = solve_stationary(c, [R], sig, beta, F)  # same continuation, subsidy only in flow
            EV = V0 @ F.T
            v0 = -c / sig + beta * EV[0]
            v1 = -(R - subvec(s_amt, xe)) / sig + beta * EV[0, 0]
            P[t, 0] = 1 / (1 + np.exp(v0 - v1))
    return P[:, 0]


def negll(th, beta, mode):
    c, R, sig = unpack(th)
    P = np.clip(model_ccps(c, R, sig, beta, mode), 1e-12, 1 - 1e-12)
    return -N * np.sum(m * (pbar * np.log(P) + (1 - pbar) * np.log(1 - P)))


b, eff = cf(c_true, Rk, wk, sig_true, beta_true)
print(f"[{case} obs s={s_amt} xe={xe}] TRUTH base {b:.4f} effects " + " ".join(f"{e:+.3f}" for e in eff))
nk = len(knots)
th0 = np.concatenate([np.log(np.full(nk, 0.15)), [np.log(10.0), np.log(1.0)]])
Pc = np.clip(pbar, 1e-12, 1 - 1e-12)
ent = -N * np.sum(m * (pbar * np.log(Pc) + (1 - pbar) * np.log(1 - Pc)))
for mode, betas in [("anticip", [0.0, 0.95, 0.98, 0.995]), ("surprise", [0.95, 0.98, 0.995]), ("static", [0.98])]:
    for beta in betas:
        r = minimize(negll, th0, args=(beta, mode), method="L-BFGS-B", options={"maxiter": 3000})
        c, R, sig = unpack(r.x)
        bb, ee = cf(c, [R], [1.0], sig, beta)
        print(f"  {mode:8s} beta {beta:5.3f}: excess {r.fun-ent:8.2f} R {R:5.2f} sig {sig:4.2f} base {bb:.4f} effects "
              + " ".join(f"{e:+.3f}" for e in ee))
