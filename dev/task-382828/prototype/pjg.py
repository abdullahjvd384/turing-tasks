"""General product-of-axes latent-scale model with exact likelihood and gradient.

x_t = s_t W_t, W iid GPD(xi) unit scale; log s_t = mu + sum_c v_c[state_c(t)].
Each axis c has K_c states, a dense transition matrix T_c and an initial law p0_c (independent
axes: the joint chain is the product).  Component types map a parameter vector to (T, p0, v):
  Redraw(K):        hold w.p. 1-r, else redraw from pi (free values, free probabilities)
  Coupled(KT, KF):  type j (redraw rate rT, law piT, level vT[j]) x fast k whose redraw rate rF[j],
                    law piF[j] and values vF[j] depend on the current type; the fast state is
                    redrawn when the type changes
  AR(K):            discretised Gaussian AR(1) on a grid (phi, sigma, grid spacing)
E-step gives: loglik, d/dxi, Gs (sum_t gamma_t(u) dlogf/dlogs_u), per-axis expected initial counts
and transition counts; the transition-parameter gradient uses central differences of the small
function sum N log T(theta) (K^2 terms), everything else is exact (Fisher identity)."""
import numpy as np
from numba import njit
from scipy.optimize import minimize


@njit(cache=True, fastmath=True)
def _apply_axes(vec, out, Ks, strides, Tflat, toff, skip, backward):
    """out = vec with every axis except skip transformed: forward out = vec T, backward out = T vec."""
    NS = vec.size
    Kmax = 0
    for c in range(Ks.size):
        if Ks[c] > Kmax:
            Kmax = Ks[c]
    tmp = np.empty(Kmax)
    for u in range(NS):
        out[u] = vec[u]
    for c in range(Ks.size):
        if c == skip:
            continue
        K = Ks[c]
        st = strides[c]
        blk = K * st
        o = toff[c]
        for b0 in range(0, NS, blk):
            for inner in range(st):
                base = b0 + inner
                for i in range(K):
                    tmp[i] = out[base + i * st]
                for v in range(K):
                    s = 0.0
                    if backward:
                        for w in range(K):
                            s += Tflat[o + v * K + w] * tmp[w]
                    else:
                        for w in range(K):
                            s += tmp[w] * Tflat[o + w * K + v]
                    out[base + v * st] = s


@njit(cache=True, error_model="numpy")
def estep(x, xi, logs, Ks, strides, Tflat, toff, p0flat, poff, want_grad):
    n = x.size
    NS = logs.size
    C = Ks.size
    cc = 1.0 / xi + 1.0
    es = np.exp(-logs)
    a = np.empty(NS)
    pr = np.empty(NS)
    for u in range(NS):
        v = 1.0
        for c in range(C):
            v *= p0flat[poff[c] + (u // strides[c]) % Ks[c]]
        a[u] = v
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
            _apply_axes(a, pr, Ks, strides, Tflat, toff, -1, False)
            for u in range(NS):
                a[u] = pr[u]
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
    ntr = Tflat.size
    N = np.zeros(ntr)
    N0 = np.zeros(p0flat.size)
    Gs = np.zeros(NS)
    g = 0.0
    if not want_grad:
        return ll, g, Gs, N0, N
    beta = np.ones(NS)
    V = np.empty(NS)
    Ap = np.empty(NS)
    nb = np.empty(NS)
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
                    N0[poff[c] + (u // strides[c]) % Ks[c]] += gm
            break
        for u in range(NS):
            V[u] = P[t, u] * beta[u]
            a[u] = F[t - 1, u]
        _apply_axes(a, pr, Ks, strides, Tflat, toff, -1, False)
        z = 0.0
        for u in range(NS):
            z += pr[u] * V[u]
        zi = 1.0 / z
        for c in range(C):
            K = Ks[c]
            st = strides[c]
            blk = K * st
            o = toff[c]
            _apply_axes(a, Ap, Ks, strides, Tflat, toff, c, False)
            for b0 in range(0, NS, blk):
                for inner in range(st):
                    base = b0 + inner
                    for i in range(K):
                        ai = Ap[base + i * st]
                        if ai == 0.0:
                            continue
                        for j in range(K):
                            N[o + i * K + j] += ai * Tflat[o + i * K + j] * V[base + j * st] * zi
        _apply_axes(V, nb, Ks, strides, Tflat, toff, -1, True)
        s2 = 0.0
        for u in range(NS):
            s2 += nb[u]
        sc = NS / s2
        for u in range(NS):
            beta[u] = nb[u] * sc
    return ll, g, Gs, N0, N


def _softmax0(eta):
    e = np.concatenate([[0.0], eta])
    p = np.exp(e - e.max())
    return p / p.sum()


def _sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def _logit(p):
    return np.log(p / (1 - p))


class Redraw:
    def __init__(self, K):
        self.K = K
        self.Kv = K
        self.size = 1 + 2 * (K - 1)
        self.nT = 1 + (K - 1)

    def init(self, dwell, amp=0.5):
        return np.array([_logit(1 / dwell)] + list(amp * np.arange(1, self.Kv)) + [0.0] * (self.Kv - 1))

    def bounds(self, min_dwell):
        K = self.Kv
        return ([-13.0] + [-4.0] * (K - 1) + [-6.0] * (K - 1),
                [_logit(1 / min_dwell)] + [4.0] * (K - 1) + [6.0] * (K - 1))

    def split(self, th):
        K = self.Kv
        return np.concatenate([th[:1], th[K:]]), th[1:K]

    def join(self, tp, vp):
        return np.concatenate([tp[:1], vp, tp[1:]])

    def values(self, vp):
        return np.concatenate([[0.0], vp])

    def trans(self, tp):
        r = _sig(tp[0])
        pi = _softmax0(tp[1:])
        T = (1 - r) * np.eye(self.Kv) + r * np.outer(np.ones(self.Kv), pi)
        return T, pi

    def describe(self, th):
        tp, vp = self.split(th)
        T, pi = self.trans(tp)
        v = self.values(vp)
        m = (pi * v).sum()
        return ("redraw", round(1 / _sig(tp[0]), 1), round(float(np.sqrt((pi * (v - m) ** 2).sum())), 3))


class Coupled:
    def __init__(self, KT, KF):
        self.KT, self.KF = KT, KF
        self.K = KT * KF
        self.Kb = KT * KF
        self.nvT = KT - 1
        self.nvF = KT * (KF - 1)
        self.nT = 1 + (KT - 1) + KT * KF
        self.size = self.nT + self.nvT + self.nvF

    def init(self, type_dwell, fast_dwells, ampT=0.6, ampF=0.5):
        tp = [_logit(1 / type_dwell)] + [0.0] * (self.KT - 1)
        for j in range(self.KT):
            tp += [_logit(1 / fast_dwells[j])] + [0.0] * (self.KF - 1)
        vp = list(ampT * np.arange(1, self.KT)) + list(np.tile(ampF * np.arange(1, self.KF), self.KT))
        return np.concatenate([tp, vp])

    def bounds(self, min_dwell):
        lo_t = [-13.0] + [-6.0] * (self.KT - 1)
        hi_t = [_logit(1 / 20.0)] + [6.0] * (self.KT - 1)
        for j in range(self.KT):
            lo_t += [-13.0] + [-6.0] * (self.KF - 1)
            hi_t += [_logit(1 / min_dwell)] + [6.0] * (self.KF - 1)
        return (lo_t + [-4.0] * (self.nvT + self.nvF), hi_t + [4.0] * (self.nvT + self.nvF))

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(self.KT, self.KF - 1)
        v = np.empty(self.Kb)
        for j in range(self.KT):
            v[j * self.KF] = vT[j]
            v[j * self.KF + 1:(j + 1) * self.KF] = vT[j] + vF[j]
        return v

    def _parts(self, tp):
        KT, KF = self.KT, self.KF
        rT = _sig(tp[0])
        piT = _softmax0(tp[1:KT])
        pos = KT
        rF = np.empty(KT)
        piF = np.empty((KT, KF))
        for j in range(KT):
            rF[j] = _sig(tp[pos])
            piF[j] = _softmax0(tp[pos + 1:pos + KF])
            pos += KF
        return rT, piT, rF, piF

    def trans(self, tp):
        KT, KF = self.KT, self.KF
        rT, piT, rF, piF = self._parts(tp)
        p0 = (piT[:, None] * piF).ravel()
        T = rT * np.outer(np.ones(self.Kb), p0)
        for j in range(KT):
            blk = (1 - rT) * ((1 - rF[j]) * np.eye(KF) + rF[j] * np.outer(np.ones(KF), piF[j]))
            T[j * KF:(j + 1) * KF, j * KF:(j + 1) * KF] += blk
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        KT, KF = self.KT, self.KF
        rT, piT, rF, piF = self._parts(tp)
        v = self.values(vp)
        out = ["coupled", round(1 / rT, 1), [round(float(p), 2) for p in piT]]
        for j in range(KT):
            vj = v[j * KF:(j + 1) * KF]
            m = (piF[j] * vj).sum()
            out.append((round(float(m), 2), round(1 / rF[j], 1), round(float(np.sqrt((piF[j] * (vj - m) ** 2).sum())), 3)))
        return tuple(out)


class AR:
    """discretised Gaussian AR(1) on a grid: v_k = spacing (k - (K-1)/2); T[u, :] ∝ N(.; phi g_u, sigma^2)
    with sigma in grid units."""
    def __init__(self, K):
        self.K = K
        self.nT = 2
        self.size = 3

    def init(self, phi, sigma_grid, spacing):
        return np.array([_logit(phi), np.log(sigma_grid), np.log(spacing)])

    def bounds(self, min_dwell):
        return ([-6.0, np.log(0.05), np.log(0.01)], [9.0, np.log(3.0), np.log(1.5)])

    def split(self, th):
        return th[:2], th[2:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        return np.exp(vp[0]) * (np.arange(self.K) - (self.K - 1) / 2.0)

    def trans(self, tp):
        phi, sig = _sig(tp[0]), np.exp(tp[1])
        g = np.arange(self.K) - (self.K - 1) / 2.0
        D = g[None, :] - phi * g[:, None]
        T = np.exp(-0.5 * (D / sig) ** 2)
        T /= T.sum(axis=1, keepdims=True)
        s0 = sig / np.sqrt(max(1 - phi * phi, 1e-6))
        p0 = np.exp(-0.5 * (g / s0) ** 2)
        p0 /= p0.sum()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        phi, sig, sp = float(_sig(tp[0])), float(np.exp(tp[1])), float(np.exp(vp[0]))
        return ("ar", round(phi, 4), round(sig * sp / np.sqrt(max(1 - phi * phi, 1e-6)), 3), round(sp, 3))


class Model:
    def __init__(self, x, comps):
        self.x = np.ascontiguousarray(x, dtype=np.float64)
        self.n = self.x.size
        self.comps = comps
        self.C = len(comps)
        self.Ks = np.array([c.K for c in comps], dtype=np.int64)
        st = np.ones(self.C, dtype=np.int64)
        for c in range(self.C - 2, -1, -1):
            st[c] = st[c + 1] * self.Ks[c + 1]
        self.strides = st
        self.NS = int(np.prod(self.Ks)) if self.C else 1
        self.toff = np.concatenate([[0], np.cumsum(self.Ks ** 2)]).astype(np.int64)
        self.poff = np.concatenate([[0], np.cumsum(self.Ks)]).astype(np.int64)
        self.idx = [(np.arange(self.NS) // st[c]) % self.Ks[c] for c in range(self.C)]
        self.offs = np.cumsum([2] + [c.size for c in comps])
        self.nev = 0

    def unpack(self, th):
        parts = [th[self.offs[c]:self.offs[c + 1]] for c in range(self.C)]
        return float(th[0]), float(th[1]), parts

    def build(self, th):
        xi, mu, parts = self.unpack(th)
        logs = np.full(self.NS, mu)
        Tl, p0l = [], []
        for c, comp in enumerate(self.comps):
            tp, vp = comp.split(parts[c])
            logs += comp.values(vp)[self.idx[c]]
            T, p0 = comp.trans(tp)
            Tl.append(T.ravel())
            p0l.append(p0)
        Tflat = np.concatenate(Tl) if self.C else np.zeros(0)
        p0flat = np.concatenate(p0l) if self.C else np.zeros(0)
        return xi, logs, parts, Tflat, p0flat

    def nll(self, th):
        self.nev += 1
        xi, logs, parts, Tflat, p0flat = self.build(th)
        ll, g, Gs, N0, N = estep(self.x, xi, logs, self.Ks, self.strides, Tflat, self.toff, p0flat, self.poff, True)
        grad = np.zeros_like(th)
        if not np.isfinite(ll) or not np.isfinite(g):
            return 1e12, grad
        grad[0] = g
        grad[1] = Gs.sum()
        for c, comp in enumerate(self.comps):
            K = comp.K
            Nc = N[self.toff[c]:self.toff[c + 1]].reshape(K, K)
            N0c = N0[self.poff[c]:self.poff[c + 1]]
            tp, vp = comp.split(parts[c])
            gv = np.array([Gs[self.idx[c] == k].sum() for k in range(K)])
            h = 1e-6
            gvp = np.empty(vp.size)
            for i in range(vp.size):
                e = np.zeros(vp.size)
                e[i] = h
                gvp[i] = ((comp.values(vp + e) - comp.values(vp - e)) / (2 * h)) @ gv

            def Q(tpv):
                T, p0 = comp.trans(tpv)
                return (Nc * np.log(T + 1e-300)).sum() + (N0c * np.log(p0 + 1e-300)).sum()
            gtp = np.empty(tp.size)
            hh = 1e-5
            for i in range(tp.size):
                e = np.zeros(tp.size)
                e[i] = hh
                gtp[i] = (Q(tp + e) - Q(tp - e)) / (2 * hh)
            grad[self.offs[c]:self.offs[c + 1]] = comp.join(gtp, gvp)
        self.last = (ll, xi)
        return -ll, -grad

    def loglik(self, th):
        xi, logs, parts, Tflat, p0flat = self.build(th)
        return estep(self.x, xi, logs, self.Ks, self.strides, Tflat, self.toff, p0flat, self.poff, False)[0]

    def fit(self, th0, maxiter=300, min_dwell=2.0):
        lo = [1e-3, -10.0]
        hi = [0.9, 10.0]
        for comp in self.comps:
            l, h = comp.bounds(min_dwell)
            lo += l
            hi += h
        th0 = np.clip(th0, lo, hi)
        return minimize(self.nll, th0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                        options={"maxiter": maxiter, "maxfun": int(1.5 * maxiter) + 10, "ftol": 1e-12,
                                 "gtol": 1e-3, "maxcor": 25})

    def npar(self):
        return 2 + sum(c.size for c in self.comps)

    def describe(self, th):
        _, _, parts = self.unpack(th)
        return [comp.describe(parts[c]) for c, comp in enumerate(self.comps)]


def gpd0(x):
    m = Model(x, [])
    r = m.fit(np.array([0.15, np.log(np.mean(x))]))
    return r.x, -r.fun


# ----------------------------------------------------------------------------------------------
# semi-Markov variants: every run of a value lasts at least m intervals (phase-expanded chains)

def _phase_law(r, m):
    w = np.ones(m)
    w[m - 1] = 1.0 / r
    return w / w.sum()


class SMRedraw(Redraw):
    """redraw component whose runs last at least m intervals: states (value k, phase p)"""
    def __init__(self, K, m):
        super().__init__(K)
        self.m = m
        self.K = K * m

    def values(self, vp):
        return np.repeat(np.concatenate([[0.0], vp]), self.m)

    def trans(self, tp):
        r = _sig(tp[0])
        pi = _softmax0(tp[1:])
        K, m = self.Kv, self.m
        T = np.zeros((K * m, K * m))
        for k in range(K):
            for p in range(m - 1):
                T[k * m + p, k * m + p + 1] = 1.0
            T[k * m + m - 1, k * m + m - 1] = 1 - r
            for k2 in range(K):
                T[k * m + m - 1, k2 * m] += r * pi[k2]
        p0 = (pi[:, None] * _phase_law(r, m)[None, :]).ravel()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        r = _sig(tp[0])
        pi = _softmax0(tp[1:])
        v = np.concatenate([[0.0], vp])
        mu = (pi * v).sum()
        return ("smredraw", round(self.m - 1 + 1 / r, 1), round(float(np.sqrt((pi * (v - mu) ** 2).sum())), 3))


class SMCoupled(Coupled):
    """coupled block whose fast runs last at least m intervals: states (type j, fast k, phase p)"""
    def __init__(self, KT, KF, m):
        super().__init__(KT, KF)
        self.m = m
        self.Kb = KT * KF
        self.K = KT * KF * m

    def values(self, vp):
        return np.repeat(super().values(vp), self.m)

    def trans(self, tp):
        KT, KF, m = self.KT, self.KF, self.m
        rT, piT, rF, piF = self._parts(tp)
        K = KT * KF * m
        T = np.zeros((K, K))
        p0 = np.zeros(K)
        for j in range(KT):
            ph = _phase_law(rF[j], m)
            for k in range(KF):
                b = (j * KF + k) * m
                for p in range(m):
                    p0[b + p] = piT[j] * piF[j, k] * ph[p]
                    # type redraw from any phase
                    for j2 in range(KT):
                        for k2 in range(KF):
                            T[b + p, (j2 * KF + k2) * m] += rT * piT[j2] * piF[j2, k2]
                for p in range(m - 1):
                    T[b + p, b + p + 1] += 1 - rT
                T[b + m - 1, b + m - 1] += (1 - rT) * (1 - rF[j])
                for k2 in range(KF):
                    T[b + m - 1, (j * KF + k2) * m] += (1 - rT) * rF[j] * piF[j, k2]
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        KT, KF = self.KT, self.KF
        rT, piT, rF, piF = self._parts(tp)
        v = super().values(vp)
        out = ["smcoupled", round(1 / rT, 1), [round(float(p), 2) for p in piT]]
        for j in range(KT):
            vj = v[j * KF:(j + 1) * KF]
            mu = (piF[j] * vj).sum()
            out.append((round(float(mu), 2), round(self.m - 1 + 1 / rF[j], 1), round(float(np.sqrt((piF[j] * (vj - mu) ** 2).sum())), 3)))
        return tuple(out)
