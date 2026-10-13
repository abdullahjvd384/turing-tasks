"""Clock-time product-of-jump-components latent-scale model, exact likelihood and gradient.

x_t = s_t W_t, W iid GPD(xi) unit scale; log s_t = mu + sum_c v_c[i_c(t)].
Component c is a Markov jump process in clock time: over a gap of g hours it is redrawn (from pi_c)
with probability 1 - (1 - r_c)^g, otherwise held.  gap[t] = hour[t] - hour[t-1] (>= 1)."""
import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit(cache=True)
def _fwd(out, Ks, strides, rho, pflat, poff):
    """in place: out <- out T,  T = kron((1-rho_c) I + rho_c 1 pi_c^T)"""
    NS = out.size
    for c in range(Ks.size):
        K = Ks[c]
        st = strides[c]
        blk = K * st
        rc = rho[c]
        for b0 in range(0, NS, blk):
            for inner in range(st):
                base = b0 + inner
                s = 0.0
                for i in range(K):
                    s += out[base + i * st]
                s *= rc
                for i in range(K):
                    out[base + i * st] = (1.0 - rc) * out[base + i * st] + s * pflat[poff[c] + i]


@njit(cache=True)
def _bwd(out, Ks, strides, rho, pflat, poff):
    """in place: out <- T out"""
    NS = out.size
    for c in range(Ks.size):
        K = Ks[c]
        st = strides[c]
        blk = K * st
        rc = rho[c]
        for b0 in range(0, NS, blk):
            for inner in range(st):
                base = b0 + inner
                s = 0.0
                for i in range(K):
                    s += pflat[poff[c] + i] * out[base + i * st]
                s *= rc
                for i in range(K):
                    out[base + i * st] = (1.0 - rc) * out[base + i * st] + s


@njit(cache=True, error_model="numpy")
def estep(x, gap, xi, logs, Ks, strides, r, pflat, poff, want_grad):
    """Returns ll, g_xi, Gs (NS), N (flat expected draws into support points), dr (C: d ll / d r_c)."""
    n = x.size
    NS = logs.size
    C = Ks.size
    cc = 1.0 / xi + 1.0
    es = np.exp(-logs)
    l1r = np.log1p(-r)
    a = np.empty(NS)
    rho = np.empty(C)
    if want_grad:
        F = np.empty((n, NS))
        L = np.empty((n, NS))
        P = np.empty((n, NS))
    else:
        F = np.empty((1, 1))
        L = np.empty((1, 1))
        P = np.empty((1, 1))
    for u in range(NS):
        v = 1.0
        for c in range(C):
            v *= pflat[poff[c] + (u // strides[c]) % Ks[c]]
        a[u] = v
    ll = 0.0
    lf = np.empty(NS)
    for t in range(n):
        if t > 0:
            for c in range(C):
                rho[c] = -np.expm1(gap[t] * l1r[c])
            _fwd(a, Ks, strides, rho, pflat, poff)
        mx = -1e300
        xt = x[t]
        for u in range(NS):
            Lu = np.log1p(xi * xt * es[u])
            v = -logs[u] - cc * Lu
            lf[u] = v
            if want_grad:
                L[t, u] = Lu
            if v > mx:
                mx = v
        s = 0.0
        for u in range(NS):
            p = np.exp(lf[u] - mx)
            if want_grad:
                P[t, u] = p
            a[u] *= p
            s += a[u]
        inv = 1.0 / s
        for u in range(NS):
            a[u] *= inv
        if want_grad:
            for u in range(NS):
                F[t, u] = a[u]
        ll += np.log(s) + mx
    N = np.zeros(pflat.size)
    dr = np.zeros(C)
    Gs = np.zeros(NS)
    g = 0.0
    if not want_grad:
        return ll, g, Gs, N, dr
    beta = np.ones(NS)
    V = np.empty(NS)
    pr = np.empty(NS)
    for t in range(n - 1, -1, -1):
        s = 0.0
        for u in range(NS):
            s += F[t, u] * beta[u]
        inv = 1.0 / s
        xt = x[t]
        for u in range(NS):
            gm = F[t, u] * beta[u] * inv
            z = xt * es[u]
            w = z / (1.0 + xi * z)
            g += gm * (L[t, u] / (xi * xi) - cc * w)
            Gs[u] += gm * (-1.0 + cc * xi * w)
        if t == 0:
            for u in range(NS):
                gm = F[t, u] * beta[u] * inv
                for c in range(C):
                    N[poff[c] + (u // strides[c]) % Ks[c]] += gm
            break
        gp = gap[t]
        for c in range(C):
            rho[c] = -np.expm1(gp * l1r[c])
        for u in range(NS):
            V[u] = P[t, u] * beta[u]
            pr[u] = F[t - 1, u]
        _fwd(pr, Ks, strides, rho, pflat, poff)
        z = 0.0
        for u in range(NS):
            z += pr[u] * V[u]
        zi = 1.0 / z
        for c in range(C):
            K = Ks[c]
            st = strides[c]
            blk = K * st
            rc = rho[c]
            red = 0.0
            for b0 in range(0, NS, blk):
                for inner in range(st):
                    base = b0 + inner
                    m = 0.0
                    for i in range(K):
                        m += pr[base + i * st]
                    m *= rc * zi
                    for i in range(K):
                        q = pflat[poff[c] + i] * m * V[base + i * st]
                        N[poff[c] + i] += q
                        red += q
            hold = 1.0 - red
            # d log(1-rho)/dr = -g/(1-r);  d log(rho)/dr = g (1-r)^(g-1) / rho
            dr[c] += -hold * gp / (1.0 - r[c])
            if rc > 1e-300:
                dr[c] += red * gp * np.exp((gp - 1.0) * l1r[c]) / rc
        for u in range(NS):
            beta[u] = V[u]
        _bwd(beta, Ks, strides, rho, pflat, poff)
        s2 = 0.0
        for u in range(NS):
            s2 += beta[u]
        sc = NS / s2
        for u in range(NS):
            beta[u] *= sc
    return ll, g, Gs, N, dr


class Model:
    """theta = [xi, mu, per component: logit r, values v[1:] (v[0] = 0), prob logits eta[1:]]"""

    def __init__(self, x, gap, Ks):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.gap = np.ascontiguousarray(gap, dtype=np.float64)
        self.n = self.x.size
        self.Ks = np.array(Ks, dtype=np.int64)
        self.C = len(Ks)
        st = np.ones(self.C, dtype=np.int64)
        for c in range(self.C - 2, -1, -1):
            st[c] = st[c + 1] * self.Ks[c + 1]
        self.strides = st
        self.NS = int(np.prod(self.Ks)) if self.C else 1
        self.poff = np.concatenate([[0], np.cumsum(self.Ks)]).astype(np.int64)
        self.idx = [(np.arange(self.NS) // st[c]) % self.Ks[c] for c in range(self.C)]
        self.nev = 0

    def unpack(self, th):
        xi, mu = float(th[0]), float(th[1])
        pos = 2
        r = np.empty(self.C)
        vals, probs = [], []
        for c in range(self.C):
            K = self.Ks[c]
            r[c] = 1.0 / (1.0 + np.exp(-th[pos]))
            v = np.concatenate([[0.0], th[pos + 1:pos + K]])
            eta = np.concatenate([[0.0], th[pos + K:pos + 2 * K - 1]])
            p = np.exp(eta - eta.max())
            p /= p.sum()
            vals.append(v)
            probs.append(p)
            pos += 1 + 2 * (K - 1)
        return xi, mu, r, vals, probs

    def nll(self, th, want_grad=True):
        self.nev += 1
        xi, mu, r, vals, probs = self.unpack(th)
        logs = np.full(self.NS, mu)
        for c in range(self.C):
            logs += vals[c][self.idx[c]]
        pflat = np.concatenate(probs) if self.C else np.zeros(0)
        ll, g, Gs, N, dr = estep(self.x, self.gap, xi, logs, self.Ks, self.strides, r, pflat, self.poff, want_grad)
        grad = np.zeros_like(th)
        if not np.isfinite(ll) or not np.isfinite(g):
            return 1e12, grad
        grad[0] = g
        grad[1] = Gs.sum()
        pos = 2
        for c in range(self.C):
            K = self.Ks[c]
            Nc = N[self.poff[c]:self.poff[c + 1]]
            grad[pos] = dr[c] * r[c] * (1 - r[c])
            for k in range(1, K):
                grad[pos + k] = Gs[self.idx[c] == k].sum()
            grad[pos + K:pos + 2 * K - 1] = (Nc - Nc.sum() * probs[c])[1:]
            pos += 1 + 2 * (K - 1)
        self.last = (ll, xi)
        return -ll, -grad

    def fit(self, th0, maxiter=200, min_dwell=4.0):
        lo = [1e-3, -10.0]
        hi = [0.9, 10.0]
        for c in range(self.C):
            K = self.Ks[c]
            lo += [-13.0] + [-4.0] * (K - 1) + [-5.0] * (K - 1)
            hi += [np.log((1 / min_dwell) / (1 - 1 / min_dwell))] + [4.0] * (K - 1) + [5.0] * (K - 1)
        th0 = np.clip(th0, lo, hi)
        return minimize(self.nll, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                        options={"maxiter": maxiter, "maxfun": int(1.5 * maxiter) + 10, "ftol": 1e-12,
                                 "gtol": 1e-3, "maxcor": 25})

    def describe(self, th):
        xi, mu, r, vals, probs = self.unpack(th)
        out = []
        for c in range(self.C):
            mean = float((probs[c] * vals[c]).sum())
            sd = float(np.sqrt((probs[c] * (vals[c] - mean) ** 2).sum()))
            out.append((round(1 / r[c], 1), round(sd, 3), round(float(probs[c][1]), 2)))
        return out


def _new_comp(d0, K=2, amp=0.5):
    return [np.log((1 / d0) / (1 - 1 / d0))] + list(amp * np.arange(1, K)) + [0.0] * (K - 1)


def greedy(x, gap, max_comp=7, K=2, dwell_inits=(8.0, 60.0, 500.0, 5000.0), min_dwell=4.0, verbose=False,
           short=25, full=250, pen=1.0):
    n = len(x)
    m0 = Model(x, gap, [])
    res = m0.fit(np.array([0.15, np.log(np.mean(x))]))
    cur = dict(theta=res.x, ll=-res.fun, Ks=[])
    npar = 2
    cur["bic"] = -2 * cur["ll"] + pen * npar * np.log(n)
    trace = [(0, float(res.x[0]), cur["ll"])]
    if verbose:
        print("C=0 xi %.4f ll %.2f" % (res.x[0], cur["ll"]), flush=True)
    while len(cur["Ks"]) < max_comp:
        Ks = cur["Ks"] + [K]
        m = Model(x, gap, Ks)
        cands = []
        for d0 in dwell_inits:
            th0 = np.concatenate([cur["theta"], _new_comp(d0, K)])
            th0[1] -= 0.25 * (K - 1)
            r = m.fit(th0, maxiter=short, min_dwell=min_dwell)
            cands.append(r)
        cands.sort(key=lambda r: r.fun)
        # finish the best (and the runner-up if it is a different optimum within 3 log-lik units)
        best = m.fit(cands[0].x, maxiter=full, min_dwell=min_dwell)
        if len(cands) > 1 and cands[1].fun - cands[0].fun < 3.0 and abs(cands[1].x[0] - cands[0].x[0]) > 2e-3:
            alt = m.fit(cands[1].x, maxiter=full, min_dwell=min_dwell)
            if alt.fun < best.fun:
                best = alt
        ll = -best.fun
        bic = -2 * ll + pen * (npar + 1 + 2 * (K - 1)) * np.log(n)
        trace.append((len(Ks), float(best.x[0]), ll))
        if verbose:
            print("C=%d xi %.4f ll %.2f bic %.1f %s nev %d" % (len(Ks), best.x[0], ll, bic, m.describe(best.x), m.nev), flush=True)
        if bic < cur["bic"]:
            cur = dict(theta=best.x, ll=ll, Ks=Ks, bic=bic)
            npar += 1 + 2 * (K - 1)
        else:
            break
    cur["xi"] = float(cur["theta"][0])
    cur["trace"] = trace
    cur["desc"] = Model(x, gap, cur["Ks"]).describe(cur["theta"]) if cur["Ks"] else []
    return cur
