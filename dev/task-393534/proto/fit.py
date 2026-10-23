"""Prototype fitter: K Z-levels (redraw kernel), nd dark phases (product chain). K=1 -> no modulation,
nd=0 -> no blinking."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit
import lik

ZLO, ZHI = 0.2, 4.0


def unpack(th, K, nd):
    i = 0
    kHL, kLH = np.exp(th[0]), np.exp(th[1]); i = 2
    eH, eL = expit(th[2]), expit(th[3]); i = 4
    eD = expit(th[4]) if nd > 0 else 0.5; i = 5
    if K > 1:
        g = np.exp(np.linspace(np.log(ZLO), np.log(ZHI), K))
        w = np.exp(np.concatenate([[0], th[i:i + K - 1]])); w /= w.sum(); i += K - 1
        rho = np.exp(th[i]); i += 1
        z = g
    else:
        w = np.ones(1); z = np.ones(1); rho = 0.0
    if nd > 0:
        kb = np.exp(th[i]); i += 1
        pj = np.exp(np.concatenate([[0], th[i:i + nd - 1]])); pj /= pj.sum(); i += nd - 1
        rj = np.exp(th[i:i + nd]); i += nd
    else:
        kb, pj, rj = 0.0, np.ones(0), np.ones(0)
    return dict(kHL=kHL, kLH0=kLH, kLHavg=kLH * (w @ z), kLH=kLH * (w @ z), eH=eH, eL=eL, eD=eD, w=w, z=z, rho=rho, kb=kb, pj=pj, rj=rj)


def matrices(P):
    K = len(P["z"]); nd = len(P["rj"])
    Q1 = np.zeros((2 * K, 2 * K))
    for k in range(K):
        Q1[k, K + k] += P["kHL"]
        Q1[K + k, k] += P["kLH0"] * P["z"][k]
        for c in range(2):
            for k2 in range(K):
                if k2 != k:
                    Q1[c * K + k, c * K + k2] += P["rho"] * P["w"][k2]
    np.fill_diagonal(Q1, -Q1.sum(1))
    Q2 = np.zeros((1 + nd, 1 + nd))
    for j in range(nd):
        Q2[0, 1 + j] = P["kb"] * P["pj"][j]
        Q2[1 + j, 0] = P["rj"][j]
    np.fill_diagonal(Q2, -Q2.sum(1))
    eps = np.zeros((2 * K, 1 + nd))
    eps[:K, 0] = P["eH"]; eps[K:, 0] = P["eL"]; eps[:, 1:] = P["eD"]
    emis = np.stack([1 - eps, eps])
    return Q1, Q2, emis


def nll(th, data, K, nd):
    P = unpack(th, K, nd)
    Q1, Q2, emis = matrices(P)
    E1, E2 = lik.table(Q1), lik.table(Q2)
    return -lik.loglik(*data, E1, E2, emis, lik.stat(Q1), lik.stat(Q2))


def init_theta(K, nd, kHL=1.0, kLH=1.0, eH=0.75, eL=0.3, eD=0.05):
    th = [np.log(kHL), np.log(kLH), logit(eH), logit(eL), logit(eD)]
    if K > 1:
        th += [0.0] * (K - 1) + [np.log(0.03)]
    if nd > 0:
        th += [np.log(0.2)] + [0.0] * (nd - 1) + list(np.log(np.geomspace(5.0, 0.3, nd)))
    return np.array(th, float)


def fit(data, K, nd, th0=None, maxiter=300):
    th0 = init_theta(K, nd) if th0 is None else th0
    r = minimize(nll, th0, args=(data, K, nd), method="L-BFGS-B", options=dict(maxiter=maxiter, eps=1e-6))
    return r, unpack(r.x, K, nd)
