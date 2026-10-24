import numpy as np
import numba as nb
from scipy.optimize import minimize
from gen import F, stat_dist


@nb.njit(cache=False)
def estep(R, X, ag, lw, PW, b, g, e0, e1, pinit, keep):
    """Forward-backward over (k, j, a). Returns loglik, init posterior, transition counts, PW counts, misclass counts."""
    N, T1 = R.shape; K = ag.shape[0]; J = lw.shape[0]
    p1 = np.empty((K, J, 2, 2))
    for k in range(K):
        for j in range(J):
            for x in range(2):
                for ap in range(2):
                    p1[k, j, x, ap] = 1.0 / (1.0 + np.exp(-(ag[k] + lw[j] + b * x + g * ap)))
    em = np.empty((2, 2)); em[0, 0] = 1 - e0; em[0, 1] = e0; em[1, 0] = e1; em[1, 1] = 1 - e1
    post0 = np.zeros((K, J, 2)); n1 = np.zeros((K, J, 2, 2)); n0 = np.zeros((K, J, 2, 2))
    cW = np.zeros((J, J)); cm = np.zeros((2, 2)); ll = 0.0
    fa = np.empty((K, T1, J, 2)); ba = np.empty((K, T1, J, 2)); ck = np.empty((K, T1))
    lk = np.empty(K)
    for i in range(N):
        for k in range(K):
            lk[k] = -1e300
            if not keep[k]:
                continue
            tot = 0.0
            for j in range(J):
                for a in range(2):
                    v = pinit[k, j, a] * em[a, R[i, 0]]; fa[k, 0, j, a] = v; tot += v
            if tot <= 0:
                continue
            for j in range(J):
                for a in range(2):
                    fa[k, 0, j, a] /= tot
            lsum = np.log(tot); ck[k, 0] = tot
            for t in range(1, T1):
                x = X[i, t]; tot = 0.0
                for j2 in range(J):
                    for a in range(2):
                        acc = 0.0
                        for j in range(J):
                            pw = PW[j, j2]
                            for ap in range(2):
                                pa = p1[k, j2, x, ap] if a == 1 else 1 - p1[k, j2, x, ap]
                                acc += fa[k, t - 1, j, ap] * pw * pa
                        v = acc * em[a, R[i, t]]; fa[k, t, j2, a] = v; tot += v
                for j2 in range(J):
                    for a in range(2):
                        fa[k, t, j2, a] /= tot
                ck[k, t] = tot; lsum += np.log(tot)
            lk[k] = lsum
        m = lk.max(); z = 0.0
        for k in range(K):
            if lk[k] > -1e299:
                z += np.exp(lk[k] - m)
        lli = m + np.log(z); ll += lli
        for k in range(K):
            if lk[k] < -1e299:
                continue
            wk = np.exp(lk[k] - lli)
            if wk < 1e-12:
                continue
            for j in range(J):
                for a in range(2):
                    ba[k, T1 - 1, j, a] = 1.0
            for t in range(T1 - 1, 0, -1):
                x = X[i, t]
                for j in range(J):
                    for ap in range(2):
                        acc = 0.0
                        for j2 in range(J):
                            pw = PW[j, j2]
                            for a in range(2):
                                pa = p1[k, j2, x, ap] if a == 1 else 1 - p1[k, j2, x, ap]
                                acc += pw * pa * em[a, R[i, t]] * ba[k, t, j2, a]
                        ba[k, t - 1, j, ap] = acc / ck[k, t]
                for j in range(J):
                    for ap in range(2):
                        f = fa[k, t - 1, j, ap]
                        if f == 0:
                            continue
                        for j2 in range(J):
                            pw = PW[j, j2]
                            for a in range(2):
                                pa = p1[k, j2, x, ap] if a == 1 else 1 - p1[k, j2, x, ap]
                                q = wk * f * pw * pa * em[a, R[i, t]] * ba[k, t, j2, a] / ck[k, t]
                                cW[j, j2] += q
                                if a == 1:
                                    n1[k, j2, x, ap] += q
                                else:
                                    n0[k, j2, x, ap] += q
            for t in range(T1):
                for j in range(J):
                    for a in range(2):
                        q = wk * fa[k, t, j, a] * ba[k, t, j, a]
                        cm[a, R[i, t]] += q
                        if t == 0:
                            post0[k, j, a] += q
    return ll, post0, n1, n0, cW, cm


def mstep_logit(ag, lw, b, g, n1, n0, fit_w=True):
    J = n1.shape[1]
    xs = np.arange(2.0)

    def nll(th):
        w = th[:J] if fit_w else lw
        bb, gg = th[-2], th[-1]
        z = ag[:, None, None, None] + w[None, :, None, None] + bb * xs[None, None, :, None] + gg * xs[None, None, None, :]
        f = (n1 * np.logaddexp(0, -z) + n0 * np.logaddexp(0, z)).sum()
        r = n1 - (n1 + n0) * F(z)
        gr = np.r_[-r.sum(axis=(0, 2, 3)), -r[:, :, 1, :].sum(), -r[:, :, :, 1].sum()]
        return f, (gr if fit_w else gr[-2:])
    th0 = np.r_[lw, b, g] if fit_w else np.r_[b, g]
    th = minimize(nll, th0, jac=True, method="L-BFGS-B").x
    return (th[:J] if fit_w else lw), th[-2], th[-1]


def fit_hmm(R, X, J=6, misclass=True, iters=500, ag=None, verbose=False):
    N = R.shape[0]
    if ag is None:
        ag = np.arange(-7.0, 7.01, 1.0)
    K = len(ag)
    lw = np.linspace(-1.5, 1.5, J) if J > 1 else np.zeros(1)
    PW = np.full((J, J), 0.1 / max(J - 1, 1)); np.fill_diagonal(PW, 0.9 if J > 1 else 1.0)
    b, g = 0.5, 0.5; e0 = e1 = 0.03 if misclass else 0.0
    pinit = np.full((K, J, 2), 1.0 / (K * J * 2))
    old = -np.inf
    for it in range(iters):
        keep = pinit.sum(axis=(1, 2)) > 1e-9
        ll, post0, n1, n0, cW, cm = estep(R, X, ag, lw, PW, b, g, e0, e1, pinit, keep)
        pinit = post0 / N
        if J > 1:
            PW = cW / cW.sum(1)[:, None]
        if misclass:
            e0 = cm[0, 1] / cm[0].sum(); e1 = cm[1, 0] / cm[1].sum()
        lw, b, g = mstep_logit(ag, lw, b, g, n1, n0, fit_w=J > 1)
        if verbose and it % 25 == 0:
            print(it, round(ll, 3), round(g, 4), round(b, 4), round(e0, 4), round(e1, 4), flush=True)
        if ll - old < 1e-3 and it > 30:
            break
        old = ll
    piW = stat_dist(PW) if J > 1 else np.ones(1)
    pa = pinit.sum(axis=(1, 2))
    s = ag[:, None] + lw[None, :]
    delta = float(pa @ (F(s + g) - F(s)) @ piW)
    return dict(gamma=g, delta=delta, beta=b, e0=e0, e1=e1, ll=ll, it=it, lw=lw, PW=PW)


def pooled_logit(R, X):
    y = R[:, 1:].ravel(); lag = R[:, :-1].ravel(); x = X[:, 1:].ravel()
    Z = np.c_[np.ones_like(y), lag, x].astype(float)

    def nll(th):
        z = Z @ th
        return np.sum(np.logaddexp(0, z) - y * z), Z.T @ (F(z) - y)
    th = minimize(nll, np.zeros(3), jac=True).x
    return dict(gamma=th[1], delta=float(F(th[0] + th[1]) - F(th[0])))


def wooldridge(R, X, nq=24):
    """Dynamic RE logit, alpha_i = c + d0 r0 + d1 xbar + sigma z (Gauss-Hermite)."""
    zq, wq = np.polynomial.hermite_e.hermegauss(nq); wq = wq / wq.sum()
    r0 = R[:, 0].astype(float); xb = X[:, 1:].mean(1)
    y = R[:, 1:]; lag = R[:, :-1]; x = X[:, 1:]

    def nll(th):
        c, d0, d1, ls, g, b = th
        base = c + d0 * r0 + d1 * xb
        z = base[:, None, None] + np.exp(ls) * zq[None, :, None] + g * lag[:, None, :] + b * x[:, None, :]
        lp = np.where(y[:, None, :] == 1, -np.logaddexp(0, -z), -np.logaddexp(0, z)).sum(2)
        m = lp.max(1, keepdims=True)
        return -np.sum(m[:, 0] + np.log(np.exp(lp - m) @ wq))
    th = minimize(nll, np.array([0, 1, 0, 0, 0.5, 0.5]), method="BFGS").x
    c, d0, d1, ls, g, b = th
    a = (c + d0 * r0 + d1 * xb)[:, None] + np.exp(ls) * zq[None, :]
    return dict(gamma=g, delta=float(np.mean((F(a + g) - F(a)) @ wq)))
