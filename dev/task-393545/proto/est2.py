"""Prototype estimators for the tyre DDC (prototype 2). Mixture over a fixed grid of replacement costs (NPMLE
weights), free monotone c, beta and sigma free; options switch off each crux for controls."""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, expit
from model2 import X, TREAD, trans, stationary, window, stat_dist, programme_bonuses, bonus_vec

BLO, BHI = 0.80, 0.999


def wear_law(x, d, J=6):
    base = np.where(d[:, :-1] == 1, 0, x[:, :-1])
    nxt = x[:, 1:]
    ok = base + J - 1 < X - 1
    inc = (nxt - base)[ok]
    g = np.bincount(inc, minlength=J)[:J].astype(float)
    return g / g.sum()


class Data:
    def __init__(self, x, d, prog):
        self.N, self.T = x.shape
        self.prog = prog
        A, E = prog["A"], prog["E"]
        out = np.ones(self.T, bool); out[A:E + 1] = False
        self.n1 = np.zeros((self.N, X)); self.n0 = np.zeros((self.N, X))
        for t in np.where(out)[0]:
            np.add.at(self.n1, (np.arange(self.N), x[:, t]), d[:, t])
            np.add.at(self.n0, (np.arange(self.N), x[:, t]), 1 - d[:, t])
        self.xw = x[:, A:E + 1]; self.dw = d[:, A:E + 1]
        self.x0 = x[:, 0]
        self.g = wear_law(x, d)
        self.F = trans(self.g)


def unpack(th, opt):
    i = 0
    if opt.get("beta") is None:
        beta = BLO + (BHI - BLO) * expit(th[0]); i = 1
    else:
        beta = opt["beta"]
    sig = np.exp(th[i]); i += 1
    if opt.get("cform", "free") == "free":
        inc = np.exp(th[i:i + X - 2]); i += X - 2
        c = np.concatenate([[0.0], np.cumsum(inc), [0.0]])
        c[-1] = c[-2]
    else:                                           # quadratic in wear
        a, b2 = np.exp(th[i]), np.exp(th[i + 1]); i += 2
        xs = np.arange(X); c = a * xs + b2 * xs ** 2
    if opt.get("homog"):
        return beta, sig, c, np.array([1.0]), np.array([np.exp(th[i])])
    K = len(opt["Rgrid"])
    w = np.exp(np.concatenate([[0.0], th[i:i + K - 1]])); w /= w.sum()
    return beta, sig, c, w, np.asarray(opt["Rgrid"], float)


def unit_ll(th, D, opt):
    beta, sig, c, w, R = unpack(th, opt)
    prog = D.prog
    V0, p0 = stationary(c, R, sig, beta, D.F)
    if opt.get("anticip", "announced") == "announced":
        wp = window(c, R, sig, beta, D.F, V0, programme_bonuses(prog["A"], prog["S"], prog["E"], prog["amount"],
                                                                   prog["max_tread"]))
    elif opt["anticip"] == "surprise":
        wp = [p0] * (prog["S"] - prog["A"]) + window(c, R, sig, beta, D.F, V0, programme_bonuses(
            prog["S"], prog["S"], prog["E"], prog["amount"], prog["max_tread"]))
    lp1 = np.log(np.clip(p0, 1e-300, None)); lp0 = np.log(np.clip(1 - p0, 1e-300, None))
    LL = D.n1 @ lp1.T + D.n0 @ lp0.T                                   # N x K
    for j, pj in enumerate(wp):
        pr = np.clip(pj[:, D.xw[:, j]], 1e-300, 1 - 1e-16)            # K x N
        LL += np.where(D.dw[:, j][None, :] == 1, np.log(pr), np.log1p(-pr)).T
    if opt.get("init", "stationary") == "stationary":
        pis = np.array([stat_dist(p0[k], D.F) for k in range(len(R))])
        LL += np.log(np.clip(pis[:, D.x0], 1e-300, None)).T
    return LL, w, (beta, sig, c, R)


def negll(th, D, opt):
    LL, w, _ = unit_ll(th, D, opt)
    return -logsumexp(LL + np.log(w)[None, :], axis=1).sum()


def init_theta(opt):
    th = []
    if opt.get("beta") is None:
        th.append(1.0)
    th.append(np.log(50.0))
    if opt.get("cform", "free") == "free":
        th += [np.log(3.0)] * (X - 2)
    else:
        th += [np.log(2.0), np.log(0.05)]
    th += [np.log(600.0)] if opt.get("homog") else [0.0] * (len(opt["Rgrid"]) - 1)
    return np.array(th, float)


def fit(D, opt, maxiter=400):
    th = init_theta(opt)
    t0 = time.time()
    r = minimize(negll, th, args=(D, opt), method="L-BFGS-B", options={"maxiter": maxiter, "maxfun": 200000})
    LL, w, (beta, sig, c, R) = unit_ll(r.x, D, opt)
    post = np.exp(LL + np.log(w)[None, :] - logsumexp(LL + np.log(w)[None, :], axis=1, keepdims=True))
    return dict(theta=r.x, nll=r.fun, beta=beta, sigma=sig, c=c, w=w, R=R, post=post, secs=time.time() - t0, nit=r.nit)


def predict(D, opt, res, scenarios):
    R = res["R"]
    def fleet(b):
        V, p1 = stationary(res["c"], R, res["sigma"], res["beta"], D.F, b)
        r = np.array([stat_dist(p1[k], D.F) @ p1[k] for k in range(len(R))])
        return (res["post"] @ r).mean()
    base = fleet(None)
    return base, [fleet(bonus_vec(s["amount"], s["max_tread"])) / base - 1 for s in scenarios]
