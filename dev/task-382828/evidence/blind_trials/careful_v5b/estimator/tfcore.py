"""Core likelihood for Tully-Fisher calibration under magnitude + redshift selection.

Generative model (population, before selection):
  r   ~ r^2 dr  (uniform density)
  cz  = r + N(0, sigma_v)
  eta ~ phi(eta)                       (line-width function; free log-density on 0.01 bins)
  M   = a + b (eta - 2.5) + eps,  eps | eta ~ sum_k pi_k(eta) N(m_k(eta) - mbar(eta), s_k(eta)^2)
        (mixture parameters are cubic B-splines in eta; mbar enforces E[eps|eta] = 0)
  mag = M + mu(r) + N(0, mag_err^2),  logw = eta + N(0, logw_err^2)
Selection: mag <= mag_limit and cz_min <= cz <= cz_max.

Likelihood of (cz, mag, logw | mag_err, logw_err, selected):
  p = r^2-weighted integral of the population density / Ztot(mag_err)
where Ztot(sm) = int dr r^2 P(cz in range | r) P(mag <= mlim | r, sm).
"""
import os
import math
import numpy as np
from numba import njit, prange
from scipy.special import ndtr
from scipy.interpolate import BSpline

LN10 = np.log(10.0)
SQ2PI = np.sqrt(2 * np.pi)


@njit(parallel=True, fastmath=True, cache=False)
def num_kernel(jst, nj, Wv, yq, s2q, wq, nq, sm2, w, t, v, nchunk):
    N = jst.shape[0]
    J, K = w.shape
    Q = yq.shape[1]
    maxnj = Wv.shape[1]
    Gw = np.zeros((nchunk, J, K))
    Gt = np.zeros((nchunk, J, K))
    Gv = np.zeros((nchunk, J, K))
    llc = np.zeros(nchunk)
    csize = (N + nchunk - 1) // nchunk
    for c in prange(nchunk):
        nb_ = maxnj * K * Q
        qb = np.empty(nb_)
        pb = np.empty(nb_)
        dvb = np.empty(nb_)
        ivb = np.empty(nb_)
        i0 = c * csize
        i1 = min(N, i0 + csize)
        for i in range(i0, i1):
            n = 0
            qmin = 1e300
            nqi = nq[i]
            for jj in range(nj[i]):
                j = jst[i] + jj
                W = Wv[i, jj]
                for k in range(K):
                    vk = v[j, k] + sm2[i]
                    tk = t[j, k]
                    ww = W * w[j, k]
                    for q in range(nqi):
                        iv = 1.0 / (vk + s2q[i, q])
                        d = yq[i, q] - tk
                        q2 = 0.5 * d * d * iv
                        qb[n] = q2
                        pb[n] = ww * wq[i, q] * np.sqrt(iv)
                        dvb[n] = d * iv
                        ivb[n] = iv
                        if q2 < qmin:
                            qmin = q2
                        n += 1
            L = 0.0
            for m in range(n):
                pb[m] = pb[m] * np.exp(qmin - qb[m])
                L += pb[m]
            llc[c] += np.log(L) - qmin
            iL = 1.0 / L
            n = 0
            for jj in range(nj[i]):
                j = jst[i] + jj
                for k in range(K):
                    gw = 0.0
                    gt = 0.0
                    gv = 0.0
                    for q in range(nqi):
                        p = pb[n] * iL
                        gw += p
                        gt += p * dvb[n]
                        gv += p * 0.5 * (dvb[n] * dvb[n] - ivb[n])
                        n += 1
                    if w[j, k] > 0:
                        Gw[c, j, k] += gw / w[j, k]
                    Gt[c, j, k] += gt
                    Gv[c, j, k] += gv
    return llc.sum() - 0.0, Gw.sum(0), Gt.sum(0), Gv.sum(0)


@njit(parallel=True, fastmath=True, cache=False)
def z_kernel(mur, rho, mlim, smg, w, t, v):
    J, K = w.shape
    G = smg.shape[0]
    R = mur.shape[0]
    A = np.zeros((G, J, K)); Bp = np.zeros((G, J, K)); Cz = np.zeros((G, J, K))
    wmax = w.max()
    for j in prange(J):
        for k in range(K):
            if w[j, k] < 1e-14 * wmax:
                continue
            for g in range(G):
                sV = np.sqrt(v[j, k] + smg[g] ** 2)
                a_ = 0.0; b_ = 0.0; c_ = 0.0
                for r in range(R):
                    z = (mlim - mur[r] - t[j, k]) / sV
                    if z > 8.0:
                        a_ += rho[r]
                        continue
                    if z < -8.0:
                        continue
                    pdf = np.exp(-0.5 * z * z) * 0.3989422804014327
                    a_ += rho[r] * 0.5 * math.erfc(-z * 0.7071067811865476)
                    b_ += rho[r] * pdf
                    c_ += rho[r] * pdf * z
                A[g, j, k] = a_; Bp[g, j, k] = b_; Cz[g, j, k] = c_
    return A, Bp, Cz


def bspline_basis(x, lo, hi, nb, deg=3):
    nint = nb - deg
    inner = np.linspace(lo, hi, nint + 1)
    tk = np.r_[[lo] * deg, inner, [hi] * deg]
    xx = np.clip(x, lo, hi - 1e-12)
    return BSpline.design_matrix(xx, tk, deg).toarray()


class TFModel:
    def __init__(self, cz, mag, me, logw, we, mlim, czmin, czmax, sigv,
                 K=3, nb=20, h=0.015, pad=0.15, lam_gam=5.0, lam_sp=None, nchunk=8,
                 cz_gh=3500.0, nq_gh=5, eta_lo=None, eta_hi=None, nbphi=30, mu_hi=2.0, sd_hi=1.2, conditional=False):
        self.N = N = cz.size
        self.mlim = mlim
        self.K = K
        self.nb = nb
        self.h = h
        lo = np.floor((logw.min() - pad) / h) * h if eta_lo is None else eta_lo
        hi = np.ceil((logw.max() + pad) / h) * h if eta_hi is None else eta_hi
        self.c = np.arange(lo + h / 2, hi, h)
        J = self.J = self.c.size
        self.cp = self.c - 2.5
        # sparse logw bin weights
        from scipy.special import ndtr as F
        edges = np.r_[self.c - h / 2, self.c[-1] + h / 2]
        width = 5.0 * we + h
        jlo = np.clip(np.floor((logw - width - edges[0]) / h).astype(int), 0, J - 1)
        jhi = np.clip(np.ceil((logw + width - edges[0]) / h).astype(int), 0, J - 1)
        nj = jhi - jlo + 1
        maxnj = nj.max()
        Wv = np.zeros((N, maxnj))
        for jj in range(maxnj):
            j = np.minimum(jlo + jj, J - 1)
            val = F((edges[j + 1] - logw) / we) - F((edges[j] - logw) / we)
            Wv[:, jj] = np.where(jj < nj, val, 0.0)
        self.jst, self.nj, self.Wv = jlo.astype(np.int64), nj.astype(np.int64), Wv
        # r quadrature (Gauss-Hermite with r^2 weighting)
        xg, wg = np.polynomial.hermite.hermgauss(nq_gh)
        r = cz[:, None] + np.sqrt(2) * sigv * xg[None, :]
        r = np.maximum(r, 1.0)
        om = wg[None, :] * r ** 2
        om /= om.sum(1, keepdims=True)
        mu = 5 * np.log10(r) + 15
        mbar = (om * mu).sum(1)
        mvar = (om * (mu - mbar[:, None]) ** 2).sum(1)
        lowz = cz < cz_gh
        Q = nq_gh
        yq = np.zeros((N, Q)); s2q = np.zeros((N, Q)); wq = np.zeros((N, Q)); nq = np.ones(N, np.int64)
        yq[:, 0] = mag - mbar; s2q[:, 0] = mvar; wq[:, 0] = 1.0
        yq[lowz] = mag[lowz, None] - mu[lowz]
        s2q[lowz] = 0.0
        wq[lowz] = om[lowz]
        nq[lowz] = Q
        self.yq, self.s2q, self.wq, self.nq = yq, s2q, wq, nq
        self.sm2 = me ** 2
        self.nchunk = nchunk
        # Ztot integration grid over true r
        rlo = max(czmin - 7 * sigv, 20.0); rhi = czmax + 7 * sigv
        self_dlr = 0.012
        lr = np.arange(np.log(rlo), np.log(rhi) + 1e-9, self_dlr)
        rr = np.exp(lr)
        wtr = np.full(lr.size, self_dlr) * rr; wtr[0] *= 0.5; wtr[-1] *= 0.5
        S = ndtr((czmax - rr) / sigv) - ndtr((czmin - rr) / sigv)
        rho = wtr * rr ** 2 * S
        keep = rho > rho.max() * 1e-12
        self.mur = 5 * np.log10(rr[keep]) + 15
        self.rho = rho[keep] / rho[keep].sum()
        # mag_err grid with linear interpolation weights
        G = 3
        self.smg = np.linspace(me.min(), me.max() + 1e-9, G)
        pos = (me - self.smg[0]) / (self.smg[1] - self.smg[0])
        g0 = np.clip(np.floor(pos).astype(int), 0, G - 2)
        fr = pos - g0
        lam = np.zeros((N, G))
        lam[np.arange(N), g0] = 1 - fr
        lam[np.arange(N), g0 + 1] = fr
        self.lam = lam
        self.conditional = conditional
        if conditional:
            # likelihood conditional on cz: normaliser P(sel | cz, mag_err) on a (cz, mag_err) grid
            nc = 60
            lcz = np.linspace(np.log(cz.min()) - 1e-6, np.log(cz.max()) + 1e-6, nc)
            czg = np.exp(lcz)
            xg2, wg2 = np.polynomial.hermite.hermgauss(9)
            self.czgrid = []
            for c0 in czg:
                rq = np.maximum(c0 + np.sqrt(2) * sigv * xg2, 1.0)
                om2 = wg2 * rq ** 2; om2 /= om2.sum()
                self.czgrid.append((5 * np.log10(rq) + 15, om2))
            pc = (np.log(cz) - lcz[0]) / (lcz[1] - lcz[0])
            c0i = np.clip(np.floor(pc).astype(int), 0, nc - 2)
            fc = pc - c0i
            lam2 = np.zeros((N, nc * G))
            ar = np.arange(N)
            for dc, wc in ((0, 1 - fc), (1, fc)):
                for dg, wgg in ((0, 1 - fr), (1, fr)):
                    np.add.at(lam2, (ar, (c0i + dc) * G + g0 + dg), wc * wgg)
            self.lam = lam2
        # spline basis for mixture parameters, over the data range of logw
        dlo = np.quantile(logw, 0.0005) - 0.05
        dhi = np.quantile(logw, 0.9995) + 0.05
        self.blo, self.bhi = dlo, dhi
        self.B = bspline_basis(self.c, dlo, dhi, nb)
        D2 = np.diff(np.eye(nb), 2, axis=0)
        self.P2 = D2.T @ D2
        self.nbphi = nbphi
        self.Bphi = bspline_basis(self.c, self.c[0] - 1e-9, self.c[-1] + 1e-9, nbphi)
        Dg = np.diff(np.eye(nbphi), 2, axis=0)
        self.Pg = Dg.T @ Dg
        self.lam_gam = lam_gam
        self.lam_sp = lam_sp if lam_sp is not None else dict(al=2.0, m=20.0, s=5.0)
        self.mu_hi = mu_hi
        self.sd_hi = sd_hi
        self.logw = logw

    # ---- parameter handling
    def sizes(self):
        K, nb, J = self.K, self.nb, self.J
        return [('a', 1), ('b', 1), ('gam', self.nbphi), ('al', (K - 1) * nb), ('m', K * nb), ('s', K * nb)]

    def unpack(self, x):
        out = {}; p = 0
        for name, n in self.sizes():
            out[name] = x[p:p + n]; p += n
        K, nb = self.K, self.nb
        out['al'] = out['al'].reshape(K - 1, nb)
        out['m'] = out['m'].reshape(K, nb)
        out['s'] = out['s'].reshape(K, nb)
        return out

    def pack(self, d):
        return np.concatenate([np.atleast_1d(d['a']), np.atleast_1d(d['b']), d['gam'],
                               d['al'].ravel(), d['m'].ravel(), d['s'].ravel()])

    def mixture(self, P, B):
        """Mixture params at basis rows B: returns pi (n,K), mu (n,K) mean-zero, sd (n,K), raw m."""
        al = np.concatenate([np.zeros((B.shape[0], 1)), B @ P['al'].T], axis=1)
        al -= al.max(1, keepdims=True)
        pi = np.exp(al); pi /= pi.sum(1, keepdims=True)
        m = B @ P['m'].T
        mu = m - (pi * m).sum(1, keepdims=True)
        sd = np.exp(B @ P['s'].T)
        return pi, mu, sd, m

    def objective(self, x):
        P = self.unpack(x)
        a, b = P['a'][0], P['b'][0]
        gam = P['gam']
        g = self.Bphi @ gam
        g = g - g.max()
        phi = np.exp(g); phi /= phi.sum()
        pi, mu, sd, m = self.mixture(P, self.B)
        v = sd ** 2
        t = a + b * self.cp[:, None] + mu
        w = phi[:, None] * pi
        ll, Gw, Gt, Gv = num_kernel(self.jst, self.nj, self.Wv, self.yq, self.s2q, self.wq, self.nq,
                                    self.sm2, w, t, v, self.nchunk)
        # normaliser
        if self.conditional:
            outs = [z_kernel(mr, rh, self.mlim, self.smg, w, t, v) for mr, rh in self.czgrid]
            A = np.concatenate([o[0] for o in outs]); Bp = np.concatenate([o[1] for o in outs])
            Cz = np.concatenate([o[2] for o in outs])
            Vg = np.tile(v[None] + self.smg[:, None, None] ** 2, (len(self.czgrid), 1, 1))
        else:
            A, Bp, Cz = z_kernel(self.mur, self.rho, self.mlim, self.smg, w, t, v)
            Vg = v[None] + self.smg[:, None, None] ** 2
        Zg = (w[None] * A).sum((1, 2))
        dZw = A
        dZt = -w[None] * Bp / np.sqrt(Vg)
        dZv = -w[None] * Cz / (2 * Vg)
        Zi = self.lam @ Zg
        llz = -np.log(Zi).sum()
        dLdZg = -(self.lam / Zi[:, None]).sum(0)
        Gw = Gw + np.tensordot(dLdZg, dZw, axes=(0, 0))
        Gt = Gt + np.tensordot(dLdZg, dZt, axes=(0, 0))
        Gv = Gv + np.tensordot(dLdZg, dZv, axes=(0, 0))
        LL = ll + llz
        # ---- backprop to parameters
        ga = Gt.sum(); gb = (self.cp[:, None] * Gt).sum()
        # soft bound on component offsets |mu| <= mu_hi (prevents unobservable 'ghost' populations)
        ex = np.abs(mu) - self.mu_hi
        exv = np.maximum(ex, 0.0)
        pen_mu = 5.0 * (exv ** 2).sum()
        Gmu = Gt - 10.0 * exv * np.sign(mu)
        sGmu = Gmu.sum(1, keepdims=True)
        Gm = Gmu - pi * sGmu
        Gpi = -m * sGmu + Gw * phi[:, None]
        Gphi = (Gw * pi).sum(1)
        Gal = pi * (Gpi - (pi * Gpi).sum(1, keepdims=True))
        Ggam = self.Bphi.T @ (phi * (Gphi - (phi * Gphi).sum()))
        Gs = Gv * 2 * v
        grad = dict(a=np.array([ga]), b=np.array([gb]), gam=Ggam,
                    al=(self.B.T @ Gal[:, 1:]).T, m=(self.B.T @ Gm).T, s=(self.B.T @ Gs).T)
        # penalties (log-prior)
        pen = 0.5 * self.lam_gam * gam @ self.Pg @ gam
        grad['gam'] = grad['gam'] - self.lam_gam * self.Pg @ gam
        for key in ('al', 'm', 's'):
            lamk = self.lam_sp[key]
            Th = P[key]
            pen += 0.5 * lamk * np.einsum('ki,ij,kj->', Th, self.P2, Th)
            grad[key] = grad[key] - lamk * Th @ self.P2
        # weak ridge on sd log to avoid collapse/explosion: keep sd in [0.02, 3]
        sg = P['s']
        lo_v = np.log(0.03)
        viol = np.minimum(sg - lo_v, 0)
        pen += 50.0 * (viol ** 2).sum()
        grad['s'] = grad['s'] - 100.0 * viol
        vhi = np.maximum(sg - np.log(self.sd_hi), 0)
        pen += 50.0 * (vhi ** 2).sum()
        grad['s'] = grad['s'] - 100.0 * vhi
        pen += pen_mu
        f = -(LL - pen)
        gx = -self.pack(grad)
        return f / self.N, gx / self.N

    def quantiles(self, x, etas=(2.35, 2.55, 2.75), probs=(0.1, 0.9)):
        from scipy.optimize import brentq
        P = self.unpack(x)
        B = bspline_basis(np.array(etas, float), self.blo, self.bhi, self.nb)
        pi, mu, sd, _ = self.mixture(P, B)
        out = []
        for e in range(len(etas)):
            cdf = lambda y: (pi[e] * ndtr((y - mu[e]) / sd[e])).sum()
            out.append([brentq(lambda y: cdf(y) - p, -20, 20, xtol=1e-8) for p in probs])
        return out

    def init(self, a0, b0, sd0=(0.25, 0.5, 1.0)):
        K, nb, J = self.K, self.nb, self.J
        hist = np.histogram(self.logw, bins=np.r_[self.c - self.h / 2, self.c[-1] + self.h / 2])[0]
        from scipy.ndimage import gaussian_filter1d
        hs = gaussian_filter1d(hist.astype(float), 3) + 1e-3 * hist.max()
        gam = np.linalg.lstsq(self.Bphi, np.log(hs), rcond=None)[0]
        sd0 = list(sd0)[:K] + [1.0] * max(0, K - len(sd0))
        d = dict(a=a0, b=b0, gam=gam, al=np.zeros((K - 1, nb)),
                 m=np.zeros((K, nb)), s=np.tile(np.log(np.array(sd0))[:, None], (1, nb)))
        return self.pack(d)
