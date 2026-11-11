"""Exact check of the stated level bounds for given (form, sd, tau): corr(M(t), M(t+u)) >= 1 - u/1200 for u >= 30 s
and sd(M) <= mean(M).  jump: corr = exp(-u/tau); logou: (exp(sd^2 e^{-u/tau}) - 1) / (exp(sd^2) - 1);
semimarkov (stationary renewal, gamma(3, tau/3) regimes, fresh value per regime): corr = P(no renewal in (t, t+u])
= (1/tau) int_u^inf S(x) dx.

usage: python level_bounds.py FORM SD TAU [FORM SD TAU ...]   or imported (check(form, sd, tau))."""
import sys

import numpy as np
from scipy import integrate, stats


def corr(form, sd, tau, u):
    if form == "jump":
        return np.exp(-u / tau)
    if form == "logou":
        return (np.exp(sd * sd * np.exp(-u / tau)) - 1.0) / (np.exp(sd * sd) - 1.0)
    surv = stats.gamma(3.0, scale=tau / 3.0).sf
    return np.array([integrate.quad(surv, x, np.inf)[0] / tau for x in np.atleast_1d(u)])


def check(form, sd, tau):
    u = np.concatenate([np.arange(30.0, 1200.0, 5.0), [1200.0]])
    m = corr(form, sd, tau, u) - (1.0 - u / 1200.0)
    k = int(np.argmin(m))
    return float(m[k]), float(u[k]), float(np.sqrt(np.exp(sd * sd) - 1.0))


if __name__ == "__main__":
    a = sys.argv[1:]
    for i in range(0, len(a), 3):
        mm, uu, cv = check(a[i], float(a[i + 1]), float(a[i + 2]))
        print(f"{a[i]:10s} sd {float(a[i+1]):.2f} tau {float(a[i+2]):6.0f}: min margin {mm:+.4f} at u = {uu:.0f} s; "
              f"sd/mean {cv:.3f}")
