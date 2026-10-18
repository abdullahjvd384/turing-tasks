"""Product-of-jump-components latent-scale model (exact likelihood).

x_t = s_t W_t,  W iid GPD(xi) (unit scale),  log s_t = mu + sum_c v_c[i_c(t)],
component c: holds its state w.p. 1 - r_c, else redraws it from pi_c (K_c support points with
free values v_c and free probabilities).  State space = product of the K_c (flat index, last
component fastest index).  E-step returns the exact log-likelihood and its exact gradient
(Fisher's identity)."""
import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit(cache=True)
def _apply_fwd(A, out, Ks, strides, r, pflat, poff, tmp):
    """out = A T  (T = kron of (1-r_c) I + r_c 1 pi_c^T)"""
    NS = A.size
    C = Ks.size
    for u in range(NS):
        out[u] = A[u]
    for c in range(C):
        K = Ks[c]
        st = strides[c]
        blk = K * st
        rc = r[c]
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
def _apply_bwd(V, out, Ks, strides, r, pflat, poff):
    """out = T V"""
    NS = V.size
    C = Ks.size
    for u in range(NS):
        out[u] = V[u]
    for c in range(C):
        K = Ks[c]
        st = strides[c]
        blk = K * st
        rc = r[c]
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
def estep(x, xi, logs, Ks, strides, r, pflat, poff, want_grad):
    """Returns ll, g_xi, Gs (NS: sum_t gamma_t(u) dlogf/dlogs), N (flat: expected redraws into
    each support point, incl. the initial draw), H (C: expected holds)."""
    n = x.size
    NS = logs.size
    C = Ks.size
    cc = 1.0 / xi + 1.0
    es = np.exp(-logs)
    a = np.empty(NS)
    pr = np.empty(NS)
    tmp = np.empty(NS)
    # initial law
    for u in range(NS):
        v = 1.0
        for c in range(C):
            v *= pflat[poff[c] + (u // strides[c]) % Ks[c]]
        pr[u] = v
    if want_grad:
        F = np.empty((n, NS))
        L = np.empty((n, NS))
        P = np.empty((n, NS))
    else:
        F = np.empty((1, 1))
        L = np.empty((1, 1))
        P = np.empty((1, 1))
    ll = 0.0
    lf = np.empty(NS)
    for t in range(n):
        if t > 0:
            _apply_fwd(a, pr, Ks, strides, r, pflat, poff, tmp)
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
            v = pr[u] * p
            a[u] = v
            s += v
        inv = 1.0 / s
        for u in range(NS):
            a[u] *= inv
        if want_grad:
            for u in range(NS):
                F[t, u] = a[u]
        ll += np.log(s) + mx
    npi = pflat.size
    N = np.zeros(npi)
    H = np.zeros(C)
    Gs = np.zeros(NS)
    g = 0.0
    if not want_grad:
        return ll, g, Gs, N, H
    beta = np.ones(NS)
    V = np.empty(NS)
    Tb = np.empty(NS)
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
        for u in range(NS):
            V[u] = P[t, u] * beta[u]
            a[u] = F[t - 1, u]
        _apply_fwd(a, pr, Ks, strides, r, pflat, poff, tmp)     # predictive at t
        z = 0.0
        for u in range(NS):
            z += pr[u] * V[u]
        zi = 1.0 / z
        for c in range(C):
            K = Ks[c]
            st = strides[c]
            blk = K * st
            rc = r[c]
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
            H[c] += 1.0 - red
        _apply_bwd(V, Tb, Ks, strides, r, pflat, poff)
        s2 = 0.0
        for u in range(NS):
            s2 += Tb[u]
        sc = NS / s2
        for u in range(NS):
            beta[u] = Tb[u] * sc
    return ll, g, Gs, N, H


class PJ:
    """theta = [xi, mu, (per comp) logit r, values v[1:] (v[0]=0), prob logits eta[1:] (eta[0]=0)]"""

    def __init__(self, x, Ks):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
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

    def size(self):
        return 2 + sum(1 + 2 * (k - 1) for k in self.Ks)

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

    def logs(self, mu, vals):
        ls = np.full(self.NS, mu)
        for c in range(self.C):
            ls += vals[c][self.idx[c]]
        return ls

    def nll(self, th, want_grad=True):
        self.nev += 1
        xi, mu, r, vals, probs = self.unpack(th)
        pflat = np.concatenate(probs) if self.C else np.zeros(0)
        ll, g, Gs, N, H = estep(self.x, xi, self.logs(mu, vals), self.Ks, self.strides, r, pflat,
                                self.poff, want_grad)
        grad = np.zeros_like(th)
        if not np.isfinite(ll) or not np.isfinite(g):
            return 1e12, grad
        grad[0] = g
        grad[1] = Gs.sum()
        pos = 2
        for c in range(self.C):
            K = self.Ks[c]
            Nc = N[self.poff[c]:self.poff[c + 1]]
            red = (self.n - 1) - H[c]
            grad[pos] = red * (1 - r[c]) - H[c] * r[c]            # d/d logit r
            for k in range(1, K):
                grad[pos + k] = Gs[self.idx[c] == k].sum()
            grad[pos + K:pos + 2 * K - 1] = (Nc - Nc.sum() * probs[c])[1:]
            pos += 1 + 2 * (K - 1)
        self.last = (ll, xi)
        return -ll, -grad

    def fit(self, th0, maxiter=300, min_dwell=2.0):
        lo = [1e-3, -10.0]
        hi = [0.9, 10.0]
        for c in range(self.C):
            K = self.Ks[c]
            lo += [-12.0] + [-4.0] * (K - 1) + [-6.0] * (K - 1)
            hi += [np.log((1 / min_dwell) / (1 - 1 / min_dwell))] + [4.0] * (K - 1) + [6.0] * (K - 1)
        th0 = np.clip(th0, lo, hi)
        res = minimize(self.nll, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                       options={"maxiter": maxiter, "maxfun": 2 * maxiter, "ftol": 1e-13, "gtol": 1e-3,
                                "maxcor": 25})
        return res


def gpd0(x):
    """plain GPD fit (no latent scale): returns theta=[xi, mu], ll"""
    m = PJ(x, [])
    th0 = np.array([0.15, np.log(np.mean(x))])
    res = m.fit(th0)
    return res.x, -res.fun


def describe(m, th):
    xi, mu, r, vals, probs = m.unpack(th)
    out = []
    for c in range(m.C):
        mean = float((probs[c] * vals[c]).sum())
        sd = float(np.sqrt((probs[c] * (vals[c] - mean) ** 2).sum()))
        out.append((round(1 / r[c], 1), round(sd, 3), [round(float(v), 2) for v in vals[c]], [round(float(p), 2) for p in probs[c]]))
    return out


def greedy(x, max_comp=7, K=2, dwell_inits=(6.0, 30.0, 150.0, 800.0), verbose=False, min_dwell=2.0,
           crit="bic"):
    """Forward selection: add K-point jump components while BIC improves."""
    n = len(x)
    th, ll = gpd0(x)
    Ks = []
    npar = 2
    best = dict(theta=th, ll=ll, Ks=list(Ks), bic=-2 * ll + npar * np.log(n))
    trace = [(0, th[0], ll, best["bic"])]
    if verbose:
        print("C=0 xi %.4f ll %.2f" % (th[0], ll), flush=True)
    cur_th, cur_Ks = th, []
    while len(cur_Ks) < max_comp:
        cand = None
        newKs = cur_Ks + [K]
        m = PJ(x, newKs)
        for d0 in dwell_inits:
            add = [np.log((1 / d0) / (1 - 1 / d0))] + list(np.linspace(0.5, 0.5 * (K - 1), K - 1) * (1 if K == 2 else 1)) + [0.0] * (K - 1)
            # centre the new component: shift mu by its mean
            th0 = np.concatenate([cur_th, add])
            th0[1] -= 0.25 * (K - 1)
            res = m.fit(th0, min_dwell=min_dwell)
            if verbose:
                print("  C=%d init dwell %g -> xi %.4f ll %.2f  %s" % (len(newKs), d0, res.x[0], -res.fun, describe(m, res.x)), flush=True)
            if cand is None or -res.fun > cand[1]:
                cand = (res.x, -res.fun)
        npar_new = npar + 1 + 2 * (K - 1)
        bic = -2 * cand[1] + npar_new * np.log(n)
        trace.append((len(newKs), cand[0][0], cand[1], bic))
        if bic < best["bic"] - 1e-6 or crit == "none":
            best = dict(theta=cand[0], ll=cand[1], Ks=list(newKs), bic=bic)
            cur_th, cur_Ks, npar = cand[0], newKs, npar_new
        else:
            break
    best["trace"] = trace
    best["xi"] = float(best["theta"][0])
    best["desc"] = describe(PJ(x, best["Ks"]), best["theta"]) if best["Ks"] else []
    return best
