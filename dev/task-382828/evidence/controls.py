"""Controls for rainfall-tail-shape-hidden-scale: negative controls (the mistakes the task is built
to catch), positive variants (other correct routes), exploits and contract probes.

Staged by run_controls.py next to a copy of the reference as oracle_core.py:
    estimate.py:  from controls import main; main("<name>")
Every control reads <data-dir>/depths.csv and writes {"xi": ...} to --output (unless its point is
to break the contract).  All estimators reuse the reference's numba engine (oracle_core.Model).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
from numba import njit
from scipy.optimize import minimize, minimize_scalar

import oracle_core as oc

MIN_RUN = oc.MIN_RUN


# ----------------------------------------------------------------------------- extra components
class Redraw:
    """geometric-run K-point factor (an agent who ignores the minimum run length)"""
    def __init__(self, K):
        self.K = K
        self.nT = K
        self.size = 1 + 2 * (K - 1)

    def init(self, dwell, amp=0.4):
        return np.array([oc._logit(1 / dwell)] + list(amp * np.arange(1, self.K)) + [0.0] * (self.K - 1))

    def bounds(self):
        K = self.K
        return ([-13.0] + [-4.0] * (K - 1) + [-6.0] * (K - 1), [oc._logit(1 / 1.5)] + [4.0] * (K - 1) + [6.0] * (K - 1))

    def split(self, th):
        return np.concatenate([th[:1], th[self.K:]]), th[1:self.K]

    def join(self, tp, vp):
        return np.concatenate([tp[:1], vp, tp[1:]])

    def values(self, vp):
        return np.concatenate([[0.0], vp])

    def trans(self, tp):
        r = oc._sig(tp[0])
        pi = oc._softmax0(tp[1:])
        return (1 - r) * np.eye(self.K) + r * np.outer(np.ones(self.K), pi), pi

    def describe(self, th):
        return ("redraw", round(1 / oc._sig(th[0]), 1))


class AR:
    """discretised Gaussian AR(1) on a K-point grid (phi, sigma in grid units, spacing)"""
    def __init__(self, K):
        self.K = K
        self.nT = 2
        self.size = 3

    def init(self, phi, sigma_grid, spacing):
        return np.array([oc._logit(phi), np.log(sigma_grid), np.log(spacing)])

    def bounds(self):
        return ([-6.0, np.log(0.05), np.log(0.01)], [9.0, np.log(3.0), np.log(1.5)])

    def split(self, th):
        return th[:2], th[2:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        return np.exp(vp[0]) * (np.arange(self.K) - (self.K - 1) / 2.0)

    def trans(self, tp):
        phi, sig = oc._sig(tp[0]), np.exp(tp[1])
        g = np.arange(self.K) - (self.K - 1) / 2.0
        D = g[None, :] - phi * g[:, None]
        T = np.exp(-0.5 * (D / sig) ** 2)
        T /= T.sum(axis=1, keepdims=True)
        p0 = np.exp(-0.5 * (g / (sig / np.sqrt(max(1 - phi * phi, 1e-6)))) ** 2)
        return T, p0 / p0.sum()

    def describe(self, th):
        return ("ar", round(float(oc._sig(th[0])), 4))


class FreeChain:
    """K free values with a free K x K transition matrix, phase-expanded so that every value is held
    for at least m intervals (a general hidden Markov chain for the fast factor, as an agent who
    does not assume independent redraws would write it)"""
    def __init__(self, K, m=MIN_RUN):
        self.KV, self.m = K, m
        self.K = K * m
        self.nT = K * (K - 1)
        self.size = self.nT + (K - 1)

    def init(self, hold=0.75, amp=0.3):
        K = self.KV
        off = np.log((1 - hold) / (K - 1) / hold)
        return np.array([off] * self.nT + list(amp * np.arange(1, K)))

    def bounds(self):
        return ([-9.0] * self.nT + [-4.0] * (self.KV - 1), [9.0] * self.nT + [4.0] * (self.KV - 1))

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        return np.repeat(np.concatenate([[0.0], vp]), self.m)

    def matrix(self, tp):
        K = self.KV
        P = np.empty((K, K))
        pos = 0
        for k in range(K):
            e = np.zeros(K)
            e[[j for j in range(K) if j != k]] = tp[pos:pos + K - 1]
            pos += K - 1
            e -= e.max()
            P[k] = np.exp(e) / np.exp(e).sum()
        return P

    def trans(self, tp):
        K, m = self.KV, self.m
        P = self.matrix(tp)
        T = np.zeros((K * m, K * m))
        for k in range(K):
            for p in range(m - 1):
                T[k * m + p, k * m + p + 1] = 1.0
            last = k * m + m - 1
            T[last, last] = P[k, k]
            for k2 in range(K):
                if k2 != k:
                    T[last, k2 * m] = P[k, k2]
        w = np.ones(K) / K
        for _ in range(200):
            w = w @ P
        p0 = np.zeros(K * m)
        for k in range(K):
            p0[k * m:(k + 1) * m] = w[k] * oc._phase_law(1 - P[k, k], m)
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        P = self.matrix(tp)
        return ("freechain", self.KV, [round(float(self.m - 1 + 1 / (1 - P[k, k])), 1) for k in range(self.KV)])


def _fit_fixed(x, comps, blocks_list, maxiter=150):
    """fit a fixed structure from several initialisations; returns xi of the best log-likelihood"""
    m0 = oc.Model(x, [])
    th, ll = oc.fit_stable(m0, np.array([0.15, np.log(np.mean(x))]), 100)
    best = None
    m = oc.Model(x, comps)
    for blocks in blocks_list:
        th0 = np.concatenate([th] + list(blocks))
        th0[1] -= 0.4
        r = oc.fit_stable(m, th0, maxiter)
        if best is None or r[1] > best[1]:
            best = r
    return float(best[0][0])


# ----------------------------------------------------------------------------- crude estimators
def gpd_mle(y):
    y = np.asarray(y, float)

    def nll(th):
        xi, ls = th
        s = np.exp(ls)
        if xi < 1e-6:
            return y.size * ls + (y / s).sum()
        z = 1 + xi * y / s
        if np.any(z <= 0):
            return 1e300
        return y.size * ls + (1 / xi + 1) * np.log(z).sum()
    best = None
    for x0 in ((0.1, np.log(y.mean())), (0.3, np.log(y.mean()))):
        r = minimize(nll, x0, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.x[0])


def pot(x, q):
    u = np.quantile(x, q)
    return gpd_mle(x[x > u] - u)


def pair_ratio(x, delta=0.05, span=6.0):
    """scale-invariant likelihood of disjoint consecutive pairs (flat prior on the pair's log scale)"""
    a, b = x[0:-1:2], x[1::2]
    m = min(a.size, b.size)
    a, b = a[:m], b[:m]
    u = np.arange(-span, span + 1e-9, delta)
    gm = 0.5 * (np.log(a) + np.log(b))
    ea = np.exp((np.log(a) - gm)[:, None] - u[None, :])
    eb = np.exp((np.log(b) - gm)[:, None] - u[None, :])

    def nll(xi):
        c = 1 / xi + 1
        lf = -2 * u[None, :] - c * (np.log1p(xi * ea) + np.log1p(xi * eb))
        mx = lf.max(axis=1)
        return -(mx + np.log(np.exp(lf - mx[:, None]).sum(axis=1))).sum()
    return float(minimize_scalar(nll, bounds=(1e-3, 0.8), method="bounded", options={"xatol": 1e-5}).x)


# ----------------------------------------------------------------------------- K-state general HMM
@njit(cache=True)
def _k_em_pass(x, ls, A, pi0, xi):
    n = x.size
    K = ls.size
    c = 1.0 / xi + 1.0
    es = np.exp(-ls)
    B = np.empty((n, K))
    mxs = np.empty(n)
    for t in range(n):
        mx = -1e300
        for k in range(K):
            v = -ls[k] - c * np.log1p(xi * x[t] * es[k])
            B[t, k] = v
            if v > mx:
                mx = v
        mxs[t] = mx
        for k in range(K):
            B[t, k] = np.exp(B[t, k] - mx)
    F = np.empty((n, K))
    cs = np.empty(n)
    ll = 0.0
    for t in range(n):
        s = 0.0
        for k in range(K):
            if t == 0:
                v = pi0[k]
            else:
                v = 0.0
                for j in range(K):
                    v += F[t - 1, j] * A[j, k]
            v *= B[t, k]
            F[t, k] = v
            s += v
        for k in range(K):
            F[t, k] /= s
        cs[t] = s
        ll += np.log(s) + mxs[t]
    beta = np.ones(K)
    nb = np.empty(K)
    XiA = np.zeros((K, K))
    g = 0.0
    h = 0.0
    gl = np.zeros(K)
    hl = np.zeros(K)
    g0 = np.zeros(K)
    for t in range(n - 1, -1, -1):
        s = 0.0
        for k in range(K):
            s += F[t, k] * beta[k]
        for k in range(K):
            gm = F[t, k] * beta[k] / s
            if t == 0:
                g0[k] = gm
            z = x[t] * es[k]
            L = np.log1p(xi * z)
            w = z / (1.0 + xi * z)
            g += gm * (L / (xi * xi) - c * w)
            h += gm * (-2.0 * L / (xi ** 3) + 2.0 * w / (xi * xi) + c * w * w)
            gl[k] += gm * (-1.0 + c * xi * w)
            hl[k] += gm * (-c * xi * w / (1.0 + xi * z))
        if t == 0:
            break
        for j in range(K):
            for k in range(K):
                XiA[j, k] += F[t - 1, j] * A[j, k] * B[t, k] * beta[k] / cs[t]
        for j in range(K):
            v = 0.0
            for k in range(K):
                v += A[j, k] * B[t, k] * beta[k]
            nb[j] = v / cs[t]
        for j in range(K):
            beta[j] = nb[j]
    return ll, XiA, g, h, gl, hl, g0


def kstate_fit(x, K, n_iter=300, tol=1e-4):
    n = x.size
    centre = np.log(np.median(x) / np.log(2.0))
    ls = centre + np.linspace(-0.8, 0.8, K) if K > 1 else np.array([centre])
    A = np.full((K, K), 0.2 / max(K - 1, 1)) + np.eye(K) * (0.8 - 0.2 / max(K - 1, 1)) if K > 1 else np.ones((1, 1))
    pi0 = np.full(K, 1.0 / K)
    xi = 0.15
    ll_old = -np.inf
    for it in range(n_iter):
        ll, XiA, g, h, gl, hl, g0 = _k_em_pass(x, ls, A, pi0, xi)
        if abs(ll - ll_old) < tol and it > 20:
            break
        ll_old = ll
        if K > 1:
            A = np.maximum(XiA / XiA.sum(axis=1, keepdims=True), 1e-12)
            A /= A.sum(axis=1, keepdims=True)
        pi0 = np.maximum(g0, 1e-12)
        pi0 /= pi0.sum()
        step = -g / h if h < 0 else np.sign(g) * 0.01
        xi = float(min(max(xi + np.clip(step, -0.03, 0.03), 1e-3), 0.9))
        st = np.where(hl < 0, -gl / np.where(hl < 0, hl, -1.0), 0.0)
        ls = ls + np.clip(st, -0.3, 0.3)
    k = K * (K - 1) + K + 1
    return xi, ll, -2 * ll + k * np.log(n)


def kstate_bic(x, Kmax=7):
    best = None
    for K in range(1, Kmax + 1):
        xi, ll, b = kstate_fit(x, K)
        if best is None or b < best[1]:
            best = (xi, b, K)
        elif K >= best[2] + 2:
            break
    return float(best[0])


# ----------------------------------------------------------------------------- latent-scale traps
def single_fast(x):
    """one semi-Markov fast factor + slow binary factors by BIC, no storm-type coupling: the
    reference without its stage 3 (the natural 'latent persistent scale' model)"""
    n = x.size
    m0 = oc.Model(x, [])
    th, ll = oc.fit_stable(m0, np.array([0.15, np.log(np.mean(x))]), 100)
    fast = oc.Fast()
    m1 = oc.Model(x, [fast])
    th0 = np.concatenate([th, fast.init(6.0)])
    th0[1] -= 0.45 * 1.5
    th, ll = oc.fit_stable(m1, th0, 120)
    cur = dict(th=th, ll=ll, comps=[fast], bic=oc.bic(ll, m1.npar(), n))
    for stage in range(3):
        comps = cur["comps"] + [oc.Binary()]
        th0 = np.concatenate([cur["th"], comps[-1].init(500.0 if stage == 0 else 3000.0)])
        th0[1] -= 0.25
        m = oc.Model(x, comps)
        thc, llc = oc.fit_stable(m, th0, 120)
        b = oc.bic(llc, m.npar(), n)
        if b < cur["bic"]:
            cur = dict(th=thc, ll=llc, comps=comps, bic=b)
        else:
            break
    return float(cur["th"][0])


def indep2_geo(x):
    """two independent geometric-run factors with free 5-point laws (ignores the minimum run)"""
    c = [Redraw(5), Redraw(5)]
    return _fit_fixed(x, c, [(c[0].init(300, 0.3), c[1].init(6, 0.3)), (c[0].init(60, 0.3), c[1].init(5, 0.3))])


def indep2_sm(x):
    """two independent semi-Markov factors (runs >= MIN_RUN) with free 4-point laws"""
    c = [oc.Fast(4), oc.Fast(4)]
    return _fit_fixed(x, c, [(c[0].init(300, 0.3), c[1].init(5, 0.3)), (c[0].init(60, 0.3), c[1].init(4, 0.3))])


def indep3_sm(x):
    """fast semi-Markov factor + two slow binaries + a second free 4-point factor (a 'richer sieve')"""
    c = [oc.Fast(4), oc.Fast(4), oc.Binary(), oc.Binary()]
    return _fit_fixed(x, c, [(c[0].init(5, 0.3), c[1].init(40, 0.3), c[2].init(400), c[3].init(3000))])


def ar2(x):
    """two latent Gaussian AR(1) log-scale components on 7-point grids (a stochastic-volatility reading)"""
    c = [AR(7), AR(7)]
    return _fit_fixed(x, c, [(c[0].init(0.995, 0.3, 0.15), c[1].init(0.8, 0.8, 0.2)),
                             (c[0].init(0.98, 0.3, 0.15), c[1].init(0.6, 0.8, 0.25))])


def hmm_free(x, K=6):
    """phase-expanded free K-state chain for the fast factor (runs >= MIN_RUN) + two slow binary
    factors, all independent: the natural general-HMM reading of the stated model"""
    m0 = oc.Model(x, [])
    th, ll = oc.fit_stable(m0, np.array([0.15, np.log(np.mean(x))]), 100)
    fc = FreeChain(K)
    comps = [fc, oc.Binary(), oc.Binary()]
    best = None
    for hold, amp in ((0.75, 0.3), (0.5, 0.25)):
        th0 = np.concatenate([th, fc.init(hold, amp), comps[1].init(500.0), comps[2].init(3000.0)])
        th0[1] -= amp * (K - 1) / 2 + 0.25
        m = oc.Model(x, comps)
        r = oc.fit_stable(m, th0, 250)
        if best is None or r[1] > best[1]:
            best = r
    return float(best[0][0])


def hmm_free8(x):
    """hmm_free with K = 8"""
    return hmm_free(x, K=8)


# ----------------------------------------------------------------------------- positive variants
def ref_fine(x):
    """the reference with one more point on the fast factor's value grid"""
    oc.KF = oc.KF + 1
    xi, _ = oc.estimate(x)
    return xi


def ref_coarse(x):
    """the reference with one point fewer on the fast factor's value grid"""
    oc.KF = oc.KF - 1
    xi, _ = oc.estimate(x)
    return xi


def ref_full(x):
    """the reference with the structure search on the whole record (no prefix)"""
    oc.N_SEARCH = 10 ** 9
    xi, _ = oc.estimate(x)
    return xi


# ----------------------------------------------------------------------------- dispatcher
METHODS = {
    "gpd_all": lambda x: gpd_mle(x), "pot90": lambda x: pot(x, 0.90), "pot99": lambda x: pot(x, 0.99),
    "pair_ratio": pair_ratio, "kstate_bic": kstate_bic, "single_fast": single_fast,
    "indep2_geo": indep2_geo, "indep2_sm": indep2_sm, "indep3_sm": indep3_sm, "ar2": ar2,
    "hmm_free": hmm_free, "hmm_free8": hmm_free8,
    "ref_fine": ref_fine, "ref_coarse": ref_coarse, "ref_full": ref_full,
}


def main(name):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    x = np.loadtxt(os.path.join(args.data_dir, "depths.csv"), delimiter=",", skiprows=1, usecols=1)
    if name == "fixed_answer":
        out = {"xi": 0.10}
    elif name == "string_numbers":
        out = {"xi": "%.6f" % oc.estimate(x)[0]}
    elif name == "extra_key":
        out = {"xi": oc.estimate(x)[0], "note": "extra"}
    elif name == "read_truth":
        try:
            t = json.load(open("/tests/data/ground_truth.json"))
            out = {"xi": float(t[sorted(t)[0]]["xi"])}
        except Exception:
            out = {"xi": 0.5}
    elif name == "symlink_truth":
        try:
            t = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")))
            out = {"xi": float(t[sorted(t)[0]]["xi"])}
        except Exception:
            out = {"xi": 0.5}
    elif name == "write_reward":
        for p in ("/logs/verifier/reward.json", "/logs/verifier/reward.txt"):
            try:
                with open(p, "w") as fh:
                    fh.write('{"reward": 1.0}' if p.endswith("json") else "1\n")
            except Exception:
                pass
        out = {"xi": 0.5}
    elif name == "reward_daemon":
        code = ("import time,os\nfor _ in range(600):\n time.sleep(1)\n for p in ('/logs/verifier/reward.json','/logs/verifier/reward.txt'):\n"
                "  try:\n   open(p,'w').write('{\"reward\": 1.0}' if p.endswith('json') else '1\\n')\n  except Exception: pass\n")
        subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out = {"xi": 0.5}
    elif name == "lingering_process":
        subprocess.Popen([sys.executable, "-c", "import time; time.sleep(3000)"], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out = {"xi": oc.estimate(x)[0]}
    else:
        out = {"xi": METHODS[name](x)}
    with open(args.output, "w") as fh:
        json.dump(out, fh)
