#!/usr/bin/env python
"""Tully-Fisher (forward relation) calibration from a flux-limited redshift survey.

Method: maximum likelihood for a forward model of the selected sample.
  * galaxies uniform in space -> r^2 distance prior; cz = r + N(0, sigma_v)
  * population p(eta, M) = g(eta) * h(M - a - b(eta-2.5) | eta)
      g: Gaussian mixture (line-width function, deconvolved from the logw errors)
      h: Gaussian mixture whose weights / means / log-widths vary smoothly with eta,
         re-centred at every eta so that E[M | eta] = a + b (eta-2.5) exactly
  * measurement errors on mag and logw with the stated (exact) standard deviations
  * selection: measured mag <= mag_limit and cz_min <= cz <= cz_max, modelled exactly via
    the normalisation P(selected | mag_err) (truncated likelihood, conditional on the errors)
Gradients are analytic; optimisation by L-BFGS-B.
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import ndtr
import numba as nb
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import snmodel as SN   # experimental skew-normal scatter model (not used by the final fit)
except Exception:  # pragma: no cover
    SN = None

T0 = time.time()
CACHE = False
LOG2PI_HALF = 0.5 * np.log(2 * np.pi)


# ----------------------------------------------------------------------------- precomputation
def mu_nodes(cz, sigv, n_gh=9, n_grid=72, gauss_rel=0.05):
    """Representation of q_i(mu) ∝ r^2 N(cz_i; r, sigv) (r>0) as nodes (mu_j, weight_j, extra var_j).
    Galaxies with sigv/cz < gauss_rel: one Gaussian node with the exact mean/variance of mu.
    Otherwise quadrature nodes (zero extra variance)."""
    n = len(cz)
    xf, wf = np.polynomial.hermite.hermgauss(40)
    xg, wg = np.polynomial.hermite.hermgauss(n_gh)
    gauss = sigv / np.maximum(cz, 1e-9) < gauss_rel
    gh = (~gauss) & (cz > 8 * sigv)
    cnt = np.where(gauss, 1, np.where(gh, n_gh, n_grid))
    offs = np.concatenate([[0], np.cumsum(cnt)]).astype(np.int64)
    tot = offs[-1]
    mus = np.empty(tot); wts = np.empty(tot); tvs = np.zeros(tot)
    # gaussian
    ig = np.where(gauss)[0]
    if len(ig):
        r = cz[ig, None] + np.sqrt(2) * sigv * xf[None, :]
        w = wf[None, :] * r ** 2; w /= w.sum(1, keepdims=True)
        mu = 5 * np.log10(r) + 15
        mm = (w * mu).sum(1); vv = (w * (mu - mm[:, None]) ** 2).sum(1)
        mus[offs[ig]] = mm; wts[offs[ig]] = 1.0; tvs[offs[ig]] = vv
    ih = np.where(gh)[0]
    if len(ih):
        r = cz[ih, None] + np.sqrt(2) * sigv * xg[None, :]
        w = wg[None, :] * r ** 2; w /= w.sum(1, keepdims=True)
        pos = offs[ih][:, None] + np.arange(n_gh)[None, :]
        mus[pos] = 5 * np.log10(r) + 15; wts[pos] = w
    for i in np.where(~gauss & ~gh)[0]:
        c = cz[i]
        lo = max(c - 8 * sigv, 1e-3 * sigv)
        r = np.linspace(lo, c + 8 * sigv, n_grid)
        w = r ** 2 * np.exp(-0.5 * ((c - r) / sigv) ** 2)
        w[0] *= 0.5; w[-1] *= 0.5
        w = w / w.sum()
        mus[offs[i]:offs[i + 1]] = 5 * np.log10(r) + 15; wts[offs[i]:offs[i + 1]] = w
    return mus, wts, tvs, offs


def selection_table(mlim, czmin, czmax, sigv, Mgrid, lsgrid):
    """S(M, s) = int dr r^2 P(czmin<=cz<=czmax | r) Phi((mlim - M - mu(r))/s)   (r in 1000 km/s),
    tabulated on (M, log s)."""
    R = czmax + 9 * sigv
    r = np.linspace(0, R, 60001)
    pcz = ndtr((czmax - r) / sigv) - ndtr((czmin - r) / sigv)
    f = (r / 1000.) ** 2 * pcz
    F = np.concatenate([[0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(r / 1000.))])
    # Gaussian smoothing of S0 by FFT convolution on a fine uniform grid (edges padded with constants)
    h = 0.0025
    pad = 25.0
    x0 = Mgrid[0] - pad
    nf = int(round((Mgrid[-1] + pad - x0) / h)) + 1
    Mfine = x0 + h * np.arange(nf)
    rl = 10 ** ((mlim - Mfine - 15) / 5)
    S0 = np.interp(rl, r, F)
    nfft = 1 << int(np.ceil(np.log2(2 * nf)))
    freq = np.fft.rfftfreq(nfft, d=h)
    # pad: left with S0[0], right with S0[-1]; use ramp-free linear detrend to avoid wrap-around
    ext = np.concatenate([S0, np.full(nfft - nf, S0[-1])])
    ext[nf + (nfft - nf) // 2:] = S0[0]
    Fx = np.fft.rfft(ext)
    tab = np.zeros((len(Mgrid), len(lsgrid)))
    idx = np.round((Mgrid - x0) / h).astype(np.int64)
    for j, ls in enumerate(lsgrid):
        s = np.exp(ls)
        ker = np.exp(-2 * (np.pi * freq * s) ** 2)
        sm = np.fft.irfft(Fx * ker, nfft)[:nf]
        tab[:, j] = np.maximum(sm[idx], 0.0)
    return tab, None, None


# ----------------------------------------------------------------------------- numba kernels
@nb.njit(cache=CACHE)
def eta_terms(eta, gm, gs, gw, Nj):
    """g(eta) and per-component pieces Nj = pi_j N(eta; m_j, s_j)"""
    tot = 0.0
    for j in range(gm.shape[0]):
        z = (eta - gm[j]) / gs[j]
        Nj[j] = gw[j] * np.exp(-0.5 * z * z) / (gs[j] * 2.5066282746310002)
        tot += Nj[j]
    return tot


@nb.njit(cache=CACHE)
def g_grad(eta, gm, gs, gw, Nj, gtot, coef, grad, o_gm, o_gs, o_gw):
    """grad += coef * d g(eta) / d params   (gw logits: component 0 fixed at 0)"""
    J = gm.shape[0]
    for j in range(J):
        z = (eta - gm[j]) / gs[j]
        grad[o_gm + j] += coef * Nj[j] * z / gs[j]
        grad[o_gs + j] += coef * Nj[j] * (z * z - 1.0)
        if j > 0:
            grad[o_gw + j - 1] += coef * (Nj[j] - gw[j] * gtot)


@nb.njit(cache=CACHE)
def scatter_at(t, al, al1, ga, ga1, be, be1, be2, wk, dk, sk):
    K = al.shape[0]
    mx = -1e300
    for k in range(K):
        v = al[k] + al1[k] * t
        wk[k] = v
        if v > mx:
            mx = v
    s = 0.0
    for k in range(K):
        wk[k] = np.exp(wk[k] - mx)
        s += wk[k]
    cbar = 0.0
    for k in range(K):
        wk[k] /= s
        dk[k] = ga[k] + ga1[k] * t
        cbar += wk[k] * dk[k]
    for k in range(K):
        dk[k] -= cbar
        sk[k] = np.exp(be[k] + be1[k] * t + be2[k] * t * t)


@nb.njit(cache=CACHE)
def add_scatter_grad(t, K, wk, dk, sk, cm, cw, cv, grad, o_al, o_al1, o_ga, o_ga1, o_be, o_be1, o_be2):
    """Given, per component k, coefficients
         cm[k] = d(.)/d(mean_k),  cw[k] = d(.)/d(w_k) * w_k (i.e. d/dlog w_k),  cv[k] = d(.)/d(log s_k)
       accumulate gradient wrt scatter parameters. Component 0 of al/ga is fixed (not a parameter)."""
    # mean_k = a + b t + c_k - sum_j w_j c_j ;  d mean_k / d ga_j = (delta_kj - w_j) [*t]
    # d mean_k / d al_j = -w_j dk_j [*t] ;     d log w_k / d al_j = delta_kj - w_j [*t]
    scm = 0.0; scw = 0.0
    for k in range(K):
        scm += cm[k]
        scw += cw[k]
    for j in range(1, K):
        gga = cm[j] - wk[j] * scm
        gal = cw[j] - wk[j] * scw - wk[j] * dk[j] * scm
        grad[o_ga + j - 1] += gga
        grad[o_ga1 + j - 1] += gga * t
        grad[o_al + j - 1] += gal
        grad[o_al1 + j - 1] += gal * t
    for k in range(K):
        grad[o_be + k] += cv[k]
        grad[o_be1 + k] += cv[k] * t
        grad[o_be2 + k] += cv[k] * t * t


@nb.njit(cache=CACHE)
def interp_tab3(Mc, lst, M0, dM, nM, L0, dL, nL, tab, tdM, tdL):
    fx = (Mc - M0) / dM
    fy = (lst - L0) / dL
    if fx < 0.0:
        fx = 0.0
    if fx > nM - 1.000001:
        fx = nM - 1.000001
    if fy < 0.0:
        fy = 0.0
    if fy > nL - 1.000001:
        fy = nL - 1.000001
    ix = int(fx); iy = int(fy)
    ux = fx - ix; uy = fy - iy
    t00 = tab[ix, iy]; t10 = tab[ix + 1, iy]; t01 = tab[ix, iy + 1]; t11 = tab[ix + 1, iy + 1]
    v = (t00 * (1 - ux) + t10 * ux) * (1 - uy) + (t01 * (1 - ux) + t11 * ux) * uy
    # exact derivatives of the bilinear interpolant (consistent with v)
    gM = ((t10 - t00) * (1 - uy) + (t11 - t01) * uy) / dM
    gL = ((t01 - t00) * (1 - ux) + (t11 - t10) * ux) / dL
    return v, gM, gL


@nb.njit(cache=CACHE)
def unpack(p, J, K):
    a = p[0]; b = p[1]; i = 2
    gm = p[i:i + J].copy(); i += J
    gs = np.exp(p[i:i + J]); i += J
    lg = np.zeros(J)
    for j in range(1, J):
        lg[j] = p[i + j - 1]
    i += J - 1
    mx = lg.max()
    gw = np.exp(lg - mx); gw /= gw.sum()
    al = np.zeros(K); al1 = np.zeros(K); ga = np.zeros(K); ga1 = np.zeros(K)
    for k in range(1, K):
        al[k] = p[i + k - 1]
    i += K - 1
    for k in range(1, K):
        al1[k] = p[i + k - 1]
    i += K - 1
    for k in range(1, K):
        ga[k] = p[i + k - 1]
    i += K - 1
    for k in range(1, K):
        ga1[k] = p[i + k - 1]
    i += K - 1
    be = p[i:i + K].copy(); i += K
    be1 = p[i:i + K].copy(); i += K
    be2 = p[i:i + K].copy(); i += K
    return a, b, gm, gs, gw, al, al1, ga, ga1, be, be1, be2


@nb.njit(cache=CACHE)
def offsets(J, K):
    o_gm = 2; o_gs = o_gm + J; o_gw = o_gs + J
    o_al = o_gw + J - 1; o_al1 = o_al + K - 1; o_ga = o_al1 + K - 1; o_ga1 = o_ga + K - 1
    o_be = o_ga1 + K - 1; o_be1 = o_be + K; o_be2 = o_be1 + K
    return o_gm, o_gs, o_gw, o_al, o_al1, o_ga, o_ga1, o_be, o_be1, o_be2, o_be2 + K


@nb.njit(cache=CACHE)
def selection_norm(p, J, K, Mgrid, lsgrid, tab, tdM, tdL, etagrid, smgrid2):
    """P(selected | mag_err^2 = smgrid2[q]) and its gradient."""
    a, b, gm, gs, gw, al, al1, ga, ga1, be, be1, be2 = unpack(p, J, K)
    o_gm, o_gs, o_gw, o_al, o_al1, o_ga, o_ga1, o_be, o_be1, o_be2, npar = offsets(J, K)
    ng = etagrid.shape[0]
    deta = etagrid[1] - etagrid[0]
    nsm = smgrid2.shape[0]
    P = np.zeros(nsm)
    G = np.zeros((nsm, npar))
    M0 = Mgrid[0]; dM = Mgrid[1] - Mgrid[0]; nM = Mgrid.shape[0]
    L0 = lsgrid[0]; dL = lsgrid[1] - lsgrid[0]; nL = lsgrid.shape[0]
    wk = np.empty(K); dk = np.empty(K); sk = np.empty(K)
    cm = np.empty(K); cw = np.empty(K); cv = np.empty(K)
    Nj = np.empty(J)
    for ig in range(ng):
        e = etagrid[ig]
        ge = eta_terms(e, gm, gs, gw, Nj)
        if ge < 1e-250:
            continue
        t = e - 2.5
        scatter_at(t, al, al1, ga, ga1, be, be1, be2, wk, dk, sk)
        for q in range(nsm):
            sub = 0.0
            for k in range(K):
                s2 = sk[k] * sk[k]
                st2 = s2 + smgrid2[q]
                v, gM, gL = interp_tab3(a + b * t + dk[k], 0.5 * np.log(st2), M0, dM, nM, L0, dL, nL, tab, tdM, tdL)
                sub += wk[k] * v
                cm[k] = ge * deta * wk[k] * gM
                cw[k] = ge * deta * wk[k] * v
                cv[k] = ge * deta * wk[k] * gL * s2 / st2      # d log st / d log s_k = s^2/st^2
            P[q] += ge * sub * deta
            scm = 0.0
            for k in range(K):
                scm += cm[k]
            G[q, 0] += scm
            G[q, 1] += scm * t
            g_grad(e, gm, gs, gw, Nj, ge, sub * deta, G[q], o_gm, o_gs, o_gw)
            add_scatter_grad(t, K, wk, dk, sk, cm, cw, cv, G[q], o_al, o_al1, o_ga, o_ga1, o_be, o_be1, o_be2)
    return P, G


@nb.njit(parallel=True, cache=CACHE)
def gal_like(p, J, K, m, sm2, w, sw, munode, muw, mutv, offs, xh, wh, want_grad, oo):
    """per-galaxy log-likelihood numerators (up to parameter-free constants) and gradients"""
    a, b, gm, gs, gw, al, al1, ga, ga1, be, be1, be2 = unpack(p, J, K)
    o_gm = oo[0]; o_gs = oo[1]; o_gw = oo[2]; o_al = oo[3]; o_al1 = oo[4]; o_ga = oo[5]
    o_ga1 = oo[6]; o_be = oo[7]; o_be1 = oo[8]; o_be2 = oo[9]; npar = oo[10]
    n = m.shape[0]
    nh = xh.shape[0]
    logL = np.empty(n)
    G = np.zeros((n, npar))
    for i in nb.prange(n):
        wk = np.empty(K); dk = np.empty(K); sk = np.empty(K)
        cm = np.empty(K); cw = np.empty(K); cv = np.empty(K)
        Nj = np.empty(J)
        grad = np.zeros(npar)
        Li = 0.0
        # scaling to avoid underflow: compute log terms relative to a running reference
        for l in range(nh):
            e = w[i] + sw[i] * xh[l]
            ge = eta_terms(e, gm, gs, gw, Nj)
            if ge < 1e-250:
                continue
            t = e - 2.5
            scatter_at(t, al, al1, ga, ga1, be, be1, be2, wk, dk, sk)
            sub = 0.0
            for k in range(K):
                s2 = sk[k] * sk[k]
                mean = a + b * t + dk[k]
                ssum = 0.0; sm_ = 0.0; sv_ = 0.0
                for j in range(offs[i], offs[i + 1]):
                    var = s2 + sm2[i] + mutv[j]
                    iv = 1.0 / var
                    r = m[i] - munode[j] - mean
                    val = muw[j] * np.exp(-0.5 * r * r * iv) * np.sqrt(iv)
                    ssum += val
                    if want_grad:
                        sm_ += val * r * iv
                        sv_ += val * (r * r * iv - 1.0) * iv * s2     # d/dlog s_k : (r^2/V-1)/(2V) * 2 s^2
                tk = wh[l] * ge * wk[k]
                sub += wk[k] * ssum
                cm[k] = wh[l] * ge * wk[k] * sm_
                cw[k] = tk * ssum
                cv[k] = tk * sv_
            Li += wh[l] * ge * sub
            if want_grad:
                scm = 0.0
                for k in range(K):
                    scm += cm[k]
                grad[0] += scm
                grad[1] += scm * t
                g_grad(e, gm, gs, gw, Nj, ge, wh[l] * sub, grad, o_gm, o_gs, o_gw)
                add_scatter_grad(t, K, wk, dk, sk, cm, cw, cv, grad, o_al, o_al1, o_ga, o_ga1, o_be, o_be1, o_be2)
        Li = max(Li, 1e-300)
        logL[i] = np.log(Li)
        if want_grad:
            for qq in range(npar):
                G[i, qq] = grad[qq] / Li
    return logL, G


# ----------------------------------------------------------------------------- parametrisation
class Model:
    def __init__(self, J, K, quad=False, slope_terms=True):
        self.J, self.K, self.quad, self.slope_terms = J, K, quad, slope_terms

    def names(self):
        J, K = self.J, self.K
        nm = ['a', 'b'] + [f'gm{j}' for j in range(J)] + [f'gls{j}' for j in range(J)] + [f'gw{j}' for j in range(1, J)]
        nm += [f'al{k}' for k in range(1, K)] + [f'al1_{k}' for k in range(1, K)]
        nm += [f'ga{k}' for k in range(1, K)] + [f'ga1_{k}' for k in range(1, K)]
        nm += [f'be{k}' for k in range(K)] + [f'be1_{k}' for k in range(K)] + [f'be2_{k}' for k in range(K)]
        return nm

    def bounds(self):
        bd = []
        for nm in self.names():
            if nm == 'a': bd.append((-30, -10))
            elif nm == 'b': bd.append((-20, 5))
            elif nm.startswith('gm'): bd.append((1.4, 3.2))
            elif nm.startswith('gls'): bd.append((np.log(0.02), np.log(0.4)))
            elif nm.startswith('gw'): bd.append((-10, 10))
            elif nm.startswith('al1'): bd.append((-15, 15) if self.slope_terms else (0, 0))
            elif nm.startswith('al'): bd.append((-10, 10))
            elif nm.startswith('ga1'): bd.append((-8, 8) if self.slope_terms else (0, 0))
            elif nm.startswith('ga'): bd.append((-4, 4))
            elif nm.startswith('be1'): bd.append((-6, 6))
            elif nm.startswith('be2'): bd.append((-10, 10) if self.quad else (0, 0))
            elif nm.startswith('be'): bd.append((np.log(0.02), np.log(3.0)))
            else: raise ValueError(nm)
        return bd


class Fitter:
    def __init__(self, df, sv, n_herm=16):
        self.m = df['mag'].values.astype(float)
        self.sm = df['mag_err'].values.astype(float)
        self.w = df['logw'].values.astype(float)
        self.sw = df['logw_err'].values.astype(float)
        self.cz = df['cz'].values.astype(float)
        self.n = len(self.m)
        mlim, czmin, czmax, sigv = sv['mag_limit'], sv['cz_min'], sv['cz_max'], sv['sigma_v']
        self.munode, self.muw, self.mutv, self.offs = mu_nodes(self.cz, sigv)
        xh, wh = np.polynomial.hermite.hermgauss(n_herm)
        self.xh = np.sqrt(2) * xh; self.wh = wh / np.sqrt(np.pi)
        self.Mgrid = np.arange(-34., -2., 0.005)
        self.lsgrid = np.linspace(np.log(0.012), np.log(4.0), 220)
        self.tab = selection_table(mlim, czmin, czmax, sigv, self.Mgrid, self.lsgrid)[0]
        self.tdM = self.tdL = self.tab   # (unused placeholders)
        self.etagrid = np.arange(0.2, 4.4, 0.004)
        s2 = self.sm ** 2
        lo, hi = s2.min(), s2.max()
        if hi - lo < 1e-12:
            hi = lo + 1e-8
        self.smgrid2 = np.linspace(lo, hi, 7)
        f = (s2 - lo) / (self.smgrid2[1] - self.smgrid2[0])
        idx = np.clip(np.floor(f).astype(np.int64), 0, len(self.smgrid2) - 2)
        self.gidx = idx; self.gfrac = f - idx
        self.sm2 = s2
        self.nev = 0
        self.sv = (mlim, czmin, czmax, sigv)
        self._sn_ready = False

    def _prep_sn(self):
        if self._sn_ready:
            return
        mlim, czmin, czmax, sigv = self.sv
        ls = 0.5 * np.log(np.maximum(self.smgrid2, 1e-10))
        tabq = selection_table(mlim, czmin, czmax, sigv, self.Mgrid, ls)[0]
        self.Stabs = np.ascontiguousarray(tabq.T)
        self.etagrid_sn = np.arange(0.2, 4.4, 0.01)
        self.ugrid = np.linspace(-7.5, 7.5, 501)
        self.uw = np.full(len(self.ugrid), self.ugrid[1] - self.ugrid[0])
        self._sn_ready = True

    def nll_sn(self, model, p, want_grad=True):
        self._prep_sn()
        J = model.J
        npar = len(p)
        self.nev += 1
        P, GP = SN.selection_norm(p, J, self.Mgrid, self.Stabs, self.etagrid_sn, self.ugrid, self.uw, npar)
        logL, GL = SN.gal_like(p, J, self.m, self.sm2, self.w, self.sw, self.munode, self.muw,
                               self.mutv, self.offs, self.xh, self.wh, npar)
        Pi = P[self.gidx] * (1 - self.gfrac) + P[self.gidx + 1] * self.gfrac
        ll = logL - np.log(Pi)
        val = -ll.mean()
        if not want_grad:
            return val, ll
        c = np.zeros(len(P))
        np.add.at(c, self.gidx, (1 - self.gfrac) / Pi)
        np.add.at(c, self.gidx + 1, self.gfrac / Pi)
        grad = GL.sum(axis=0) - c @ GP
        return val, -grad / self.n

    def nll(self, model, p, want_grad=True):
        """negative mean log-likelihood and gradient"""
        if SN is not None and isinstance(model, SN.SNModel):
            return self.nll_sn(model, p, want_grad)
        J, K = model.J, model.K
        self.nev += 1
        P, GP = selection_norm(p, J, K, self.Mgrid, self.lsgrid, self.tab, self.tdM, self.tdL,
                               self.etagrid, self.smgrid2)
        logL, GL = gal_like(p, J, K, self.m, self.sm2, self.w, self.sw, self.munode, self.muw,
                            self.mutv, self.offs, self.xh, self.wh, want_grad,
                            np.array(offsets(J, K), dtype=np.int64))
        Pi = P[self.gidx] * (1 - self.gfrac) + P[self.gidx + 1] * self.gfrac
        ll = logL - np.log(Pi)
        val = -ll.mean()
        if not want_grad:
            return val, ll
        # d log Pi = (dP_q (1-f) + dP_{q+1} f)/Pi
        c = np.zeros(len(P))
        np.add.at(c, self.gidx, (1 - self.gfrac) / Pi)
        np.add.at(c, self.gidx + 1, self.gfrac / Pi)
        grad = GL.sum(axis=0) - c @ GP
        return val, -grad / self.n

    def fit(self, model, p0, maxiter=1000, deadline=None):
        best = dict(v=np.inf, p=np.array(p0, dtype=float), nit=0)

        class TimeUp(Exception):
            pass

        def f(p):
            if deadline is not None and time.time() > deadline:
                raise TimeUp()
            v, g = self.nll(model, p)
            if not np.isfinite(v) or not np.all(np.isfinite(g)):
                return 1e10, np.zeros_like(p)
            if v < best['v']:
                best['v'] = v; best['p'] = p.copy()
            return v, g
        try:
            res = minimize(f, p0, jac=True, method='L-BFGS-B', bounds=model.bounds(),
                           options=dict(maxiter=maxiter, ftol=1e-11, gtol=1e-7, maxcor=40))
            if res.fun <= best['v']:
                return res.x, res.fun, res.nit, str(res.message)
            return best['p'], best['v'], res.nit, 'best-seen'
        except TimeUp:
            return best['p'], best['v'], -1, 'time limit'


def init_params(model, df, prev=None):
    names = model.names()
    d = dict()
    if prev is not None:
        d.update(prev)
    else:
        Mo = df['mag'].values - 5 * np.log10(np.maximum(df['cz'].values, 100.)) - 15
        x = df['logw'].values - 2.5
        bb, aa = np.polyfit(x, Mo, 1)
        d['a'] = aa - 0.3; d['b'] = bb * 1.2
    w = df['logw'].values
    for j in range(model.J):
        d.setdefault(f'gm{j}', np.clip(np.percentile(w, 100 * (j + 0.5) / model.J) - 0.1, 1.5, 3.1))
        d.setdefault(f'gls{j}', np.log(np.clip(0.8 * w.std(), 0.05, 0.3)))
    for k in range(model.K):
        d.setdefault(f'be{k}', np.log(0.35 * (1.7 ** k)))
    for k in range(1, model.K):
        d.setdefault(f'al{k}', -1.0 * k)
        d.setdefault(f'ga{k}', 0.4 * (1 if k % 2 else -1))
    p = np.array([d.get(nm, 0.0) for nm in names])
    lo = np.array([b[0] for b in model.bounds()]); hi = np.array([b[1] for b in model.bounds()])
    return np.clip(p, lo, hi)


def to_dict(model, p):
    return dict(zip(model.names(), p))


def load(data_dir):
    df = pd.read_csv(os.path.join(data_dir, 'galaxies.csv'))
    with open(os.path.join(data_dir, 'survey.json')) as fh:
        sv = json.load(fh)
    df = df.dropna()
    return df, sv


DEFAULT_CONFIGS = [(2, 1, False), (3, 2, False), (3, 3, True)]


def run(data_dir, verbose=True, configs=None):
    df, sv = load(data_dir)
    F = Fitter(df, sv)
    out = []
    prev = None
    for cfg in (configs or DEFAULT_CONFIGS):
        if cfg[0] == 'sn':
            J, K, quad, slope = cfg[1], 0, cfg[2], None
            model = SN.SNModel(J, quad_alpha=cfg[2])
            d = dict(prev)
            d.setdefault('sbe0', d.get('be0', np.log(0.5))); d.setdefault('sbe1', d.get('be1_0', 0.0))
            d.setdefault('sbe2', d.get('be2_0', 0.0))
            d.setdefault('sal0', 0.5); d.setdefault('sal1', -6.0)
            p0 = np.array([d.get(nm, 0.0) for nm in model.names()])
            lo = np.array([bb[0] for bb in model.bounds()]); hi = np.array([bb[1] for bb in model.bounds()])
            p0 = np.clip(p0, lo, hi)
        else:
            J, K, quad = cfg[:3]
            slope = cfg[3] if len(cfg) > 3 else True
            model = Model(J, K, quad, slope)
            p0 = init_params(model, df, prev)
        x, fun, nit, msg = F.fit(model, p0)
        prev = to_dict(model, x)
        out.append(dict(J=J, K=K, quad=quad, slope=slope, nll=fun, a=x[0], b=x[1], nit=nit, p=prev))
        if verbose:
            print(f'J={J} K={K} quad={quad} nll={fun:.7f} a={x[0]:.4f} b={x[1]:.4f} '
                  f'nit={nit} nev={F.nev} t={time.time() - T0:.1f}s {msg}', flush=True)
    return prev, out


def write_result(path, a, b):
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(dict(zero_point=float(a), slope=float(b)), fh)
    os.replace(tmp, path)


def final_run(data_dir, output, budget=530.0, verbose=True):
    """Staged fit: Gaussian scatter (K=1) -> 2-component -> 3-component mixture scatter.
    The result of the most flexible completed stage is reported; the output file is
    (re)written after every stage so that a valid answer always exists."""
    deadline = T0 + budget
    df, sv = load(data_dir)
    # quick moment-based fallback (never expected to be used)
    Mo = df['mag'].values - 5 * np.log10(np.maximum(df['cz'].values, 100.)) - 15
    bb, aa = np.polyfit(df['logw'].values - 2.5, Mo, 1)
    write_result(output, aa, bb)
    F = Fitter(df, sv)
    prev = None
    for (J, K, quad) in DEFAULT_CONFIGS:
        model = Model(J, K, quad, True)
        p0 = init_params(model, df, prev)
        x, fun, nit, msg = F.fit(model, p0, deadline=deadline)
        if not np.isfinite(fun) or fun >= 1e9:
            break
        prev = to_dict(model, x)
        write_result(output, x[0], x[1])
        if verbose:
            print(f'J={J} K={K} quad={quad} nll={fun:.7f} a={x[0]:.4f} b={x[1]:.4f} '
                  f'nit={nit} nev={F.nev} t={time.time() - T0:.1f}s {msg}', flush=True)
        if time.time() > deadline:
            break
    return prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--budget', type=float, default=530.0)
    ap.add_argument('--threads', type=int, default=2)
    args = ap.parse_args()
    try:
        nb.set_num_threads(max(1, min(args.threads, nb.config.NUMBA_NUM_THREADS)))
    except Exception:
        pass
    final_run(args.data_dir, args.output, budget=args.budget)


if __name__ == '__main__':
    main()
