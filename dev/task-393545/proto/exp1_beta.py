"""Exp 1: population (infinite-data) pseudo-true fits with beta fixed at wrong values; homogeneous truth.
How far does the counterfactual (permanent subsidy) move?"""
import numpy as np
from scipy.optimize import minimize
from ddc import X, trans, solve_stationary, window_ccps, stationary_dist, longrun_rate

g = np.array([0.15, 0.45, 0.30, 0.10])
F = trans(g)
xs = np.arange(X)
c_true = 0.06 * xs + 0.003 * xs ** 2
R_true, sig_true, beta_true = 12.0, 1.0, 0.98
T, A, S, E, s_amt = 84, 36, 42, 47, 4.0


def all_ccps(c, R, sigma, beta):
    V0, p0 = solve_stationary(c, [R], sigma, beta, F)
    sub = np.zeros(T); sub[S:E + 1] = s_amt
    wp = window_ccps(c, [R], sigma, beta, F, V0, sub, A, E)
    P = np.empty((T, X))
    for t in range(T):
        P[t] = wp[t - A][0] if A <= t <= E else p0[0]
    return P, p0[0]


P_true, p0_true = all_ccps(c_true, R_true, sig_true, beta_true)
# fleet marginal by month
m = np.empty((T, X))
m[0] = stationary_dist(p0_true, F)
for t in range(T - 1):
    Pm = (1 - P_true[t])[:, None] * F + P_true[t][:, None] * F[0][None, :]
    m[t + 1] = m[t] @ Pm
N = 3000.0


def unpack(th):
    knots = np.arange(0, X, 4)
    inc = np.exp(th[:len(knots)])
    cc = np.concatenate([[0], np.cumsum(inc)])            # value at knots 0,4,8,...? use slopes per segment
    c = np.interp(xs, np.concatenate([knots, [X - 1]]), np.concatenate([[0], np.cumsum(inc * np.diff(np.concatenate([knots, [X - 1]])))]))
    R = np.exp(th[len(knots)])
    sig = np.exp(th[len(knots) + 1])
    return c, R, sig


def negll(th, beta):
    c, R, sig = unpack(th)
    P, _ = all_ccps(c, R, sig, beta)
    P = np.clip(P, 1e-12, 1 - 1e-12)
    return -N * np.sum(m * (P_true * np.log(P) + (1 - P_true) * np.log(1 - P)))


truth0 = longrun_rate(c_true, [R_true], sig_true, beta_true, F, 0.0)[0]
truth4 = longrun_rate(c_true, [R_true], sig_true, beta_true, F, s_amt)[0]
truth2 = longrun_rate(c_true, [R_true], sig_true, beta_true, F, s_amt / 2)[0]
print(f"truth: rate0 {truth0:.5f}  rate(s=2) {truth2:.5f} ({truth2/truth0-1:+.3f})  rate(s=4) {truth4:.5f} ({truth4/truth0-1:+.3f})")
nk = len(np.arange(0, X, 4))
th0 = np.concatenate([np.log(np.full(nk, 0.15)), [np.log(10.0), np.log(1.0)]])
# entropy floor: true CCP log-lik
Pc = np.clip(P_true, 1e-12, 1 - 1e-12)
ent = -N * np.sum(m * (P_true * np.log(Pc) + (1 - P_true) * np.log(1 - Pc)))
for beta in [0.0, 0.9, 0.95, 0.97, 0.98, 0.99, 0.995]:
    r = minimize(negll, th0, args=(beta,), method="L-BFGS-B", options={"maxiter": 3000})
    c, R, sig = unpack(r.x)
    r0 = longrun_rate(c, [R], sig, beta, F, 0.0)[0]
    r2 = longrun_rate(c, [R], sig, beta, F, s_amt / 2)[0]
    r4 = longrun_rate(c, [R], sig, beta, F, s_amt)[0]
    print(f"beta {beta:5.3f}: excess -loglik (N=3000) {r.fun - ent:9.2f}  R {R:6.2f} sig {sig:5.2f}  "
          f"eff(s=2) {r2/r0-1:+.3f}  eff(s=4) {r4/r0-1:+.3f}  rate0 {r0:.5f}")
