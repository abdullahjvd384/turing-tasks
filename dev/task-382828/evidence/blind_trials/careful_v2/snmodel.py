"""Skew-normal scatter model:  eps | eta ~ SN with mean 0,
   sd(t)    = exp(be0 + be1 t + be2 t^2)
   alpha(t) = al0 + al1 t + al2 t^2          (t = eta - 2.5)
Line-width function: Gaussian mixture (as in estimate.py).
Parameter vector: [a, b, gm(J), gls(J), gw(J-1), al0, al1, al2, be0, be1, be2]
"""
import math
import numpy as np
import numba as nb

C2PI = math.sqrt(2.0 / math.pi)
INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)


@nb.njit(cache=False)
def log_Phi_and_R(u):
    """log Phi(u) and R = phi(u)/Phi(u)"""
    if u > -8.0:
        P = 0.5 * math.erfc(-u / 1.4142135623730951)
        ph = INV_SQRT2PI * math.exp(-0.5 * u * u)
        return math.log(P), ph / P
    u2 = u * u
    corr = 1.0 - 1.0 / u2 + 3.0 / (u2 * u2) - 15.0 / (u2 * u2 * u2)
    logph = -0.5 * u2 - 0.9189385332046727
    return logph - math.log(-u) + math.log(corr), -u / corr


@nb.njit(cache=False)
def eta_terms(eta, gm, gs, gw, Nj):
    tot = 0.0
    for j in range(gm.shape[0]):
        z = (eta - gm[j]) / gs[j]
        Nj[j] = gw[j] * math.exp(-0.5 * z * z) / (gs[j] * 2.5066282746310002)
        tot += Nj[j]
    return tot


@nb.njit(cache=False)
def g_grad(eta, gm, gs, gw, Nj, gtot, coef, grad, o_gm, o_gs, o_gw):
    J = gm.shape[0]
    for j in range(J):
        z = (eta - gm[j]) / gs[j]
        grad[o_gm + j] += coef * Nj[j] * z / gs[j]
        grad[o_gs + j] += coef * Nj[j] * (z * z - 1.0)
        if j > 0:
            grad[o_gw + j - 1] += coef * (Nj[j] - gw[j] * gtot)


@nb.njit(cache=False)
def unpack(p, J):
    a = p[0]; b = p[1]; i = 2
    gm = p[i:i + J].copy(); i += J
    gs = np.exp(p[i:i + J]); i += J
    lg = np.zeros(J)
    for j in range(1, J):
        lg[j] = p[i + j - 1]
    i += J - 1
    gw = np.exp(lg - lg.max()); gw /= gw.sum()
    al = p[i:i + 3].copy(); i += 3
    be = p[i:i + 3].copy(); i += 3
    return a, b, gm, gs, gw, al, be


@nb.njit(cache=False)
def sn_at(t, al, be):
    """returns sd, alpha, delta, omega, xi and partials:
       dω/dsd, dω/dα, dξ/dsd, dξ/dα"""
    sd = math.exp(be[0] + be[1] * t + be[2] * t * t)
    alpha = al[0] + al[1] * t + al[2] * t * t
    q = math.sqrt(1.0 + alpha * alpha)
    dl = alpha / q
    ddl = 1.0 / (q * q * q)
    k = 1.0 - dl * dl / (math.pi / 2.0)          # 1 - 2δ²/π
    om = sd / math.sqrt(k)
    xi = -C2PI * om * dl
    dom_dsd = om / sd
    dom_ddl = om * (2.0 * dl / math.pi) / k
    dom_dal = dom_ddl * ddl
    dxi_dsd = -C2PI * dl * dom_dsd
    dxi_dal = -C2PI * (dom_dal * dl + om * ddl)
    return sd, alpha, dl, ddl, om, xi, dom_dsd, dom_dal, dxi_dsd, dxi_dal


@nb.njit(parallel=True, cache=False)
def gal_like(p, J, m, sm2, w, sw, munode, muw, mutv, offs, xh, wh, npar):
    a, b, gm, gs, gw, al, be = unpack(p, J)
    o_gm = 2; o_gs = 2 + J; o_gw = 2 + 2 * J; o_al = 1 + 3 * J; o_be = o_al + 3
    n = m.shape[0]
    nh = xh.shape[0]
    logL = np.empty(n)
    G = np.zeros((n, npar))
    for i in nb.prange(n):
        Nj = np.empty(J)
        grad = np.zeros(npar)
        Li = 0.0
        for l in range(nh):
            e = w[i] + sw[i] * xh[l]
            ge = eta_terms(e, gm, gs, gw, Nj)
            if ge < 1e-250:
                continue
            t = e - 2.5
            sd, alpha, dl, ddl, om, xi, dom_dsd, dom_dal, dxi_dsd, dxi_dal = sn_at(t, al, be)
            sub = 0.0
            dx = 0.0; dsd = 0.0; dal = 0.0      # d sub / d (line shift x), d sub/d sd, d sub/d alpha
            for j in range(offs[i], offs[i + 1]):
                V = sm2[i] + mutv[j]
                om2 = math.sqrt(om * om + V)
                dl2 = dl * om / om2
                s1 = math.sqrt(1.0 - dl2 * dl2)
                al2 = dl2 / s1
                x = m[i] - munode[j] - (a + b * t)
                z = (x - xi) / om2
                lP, R = log_Phi_and_R(al2 * z)
                f = 2.0 / om2 * INV_SQRT2PI * math.exp(-0.5 * z * z + lP)
                val = muw[j] * f
                sub += val
                # partials of log f
                dlf_dz = -z + al2 * R
                dlf_dal2 = z * R
                dlf_dom2 = -1.0 / om2 - dlf_dz * z / om2
                dlf_dx = dlf_dz / om2
                dlf_dxi = -dlf_dz / om2
                # chain to (om, dl)
                dom2_dom = om / om2
                ddl2_ddl = om / om2
                ddl2_dom = dl * V / (om2 * om2 * om2)
                dal2_ddl2 = 1.0 / (s1 * s1 * s1)
                dlf_ddl2 = dlf_dal2 * dal2_ddl2
                dlf_dom = dlf_dom2 * dom2_dom + dlf_ddl2 * ddl2_dom
                dlf_ddl_direct = dlf_ddl2 * ddl2_ddl
                # to (sd, alpha)
                dlf_dsd = dlf_dom * dom_dsd + dlf_dxi * dxi_dsd
                dlf_dalpha = dlf_dom * dom_dal + dlf_dxi * dxi_dal + dlf_ddl_direct * ddl
                dx += val * dlf_dx
                dsd += val * dlf_dsd
                dal += val * dlf_dalpha
            c = wh[l] * ge
            Li += c * sub
            # x = m - mu - a - b t  -> dx/da = -1, dx/db = -t
            grad[0] -= c * dx
            grad[1] -= c * dx * t
            g_grad(e, gm, gs, gw, Nj, ge, wh[l] * sub, grad, o_gm, o_gs, o_gw)
            tp = 1.0
            for k in range(3):
                grad[o_al + k] += c * dal * tp
                grad[o_be + k] += c * dsd * sd * tp
                tp *= t
        Li = max(Li, 1e-300)
        logL[i] = math.log(Li)
        for qq in range(npar):
            G[i, qq] = grad[qq] / Li
    return logL, G


@nb.njit(cache=False)
def selection_norm(p, J, Mgrid, Stabs, etagrid, ugrid, uw, npar):
    """P_q = sum_eta g(eta) d_eta  sum_u w_u 2 phi(u) Phi(alpha u) S_q(a + b t + xi + om u)"""
    a, b, gm, gs, gw, al, be = unpack(p, J)
    o_gm = 2; o_gs = 2 + J; o_gw = 2 + 2 * J; o_al = 1 + 3 * J; o_be = o_al + 3
    nq = Stabs.shape[0]
    M0 = Mgrid[0]; dM = Mgrid[1] - Mgrid[0]; nM = Mgrid.shape[0]
    deta = etagrid[1] - etagrid[0]
    P = np.zeros(nq)
    G = np.zeros((nq, npar))
    Nj = np.empty(J)
    nu = ugrid.shape[0]
    wts = np.empty(nu); Rs = np.empty(nu)
    for ig in range(etagrid.shape[0]):
        e = etagrid[ig]
        ge = eta_terms(e, gm, gs, gw, Nj)
        if ge < 1e-250:
            continue
        t = e - 2.5
        sd, alpha, dl, ddl, om, xi, dom_dsd, dom_dal, dxi_dsd, dxi_dal = sn_at(t, al, be)
        base = a + b * t + xi
        for iu in range(nu):
            u = ugrid[iu]
            lP, R = log_Phi_and_R(alpha * u)
            wts[iu] = uw[iu] * 2.0 * INV_SQRT2PI * math.exp(-0.5 * u * u + lP)
            Rs[iu] = R
        for q in range(nq):
            sub = 0.0; dS = 0.0; dsd = 0.0; dal = 0.0
            for iu in range(nu):
                u = ugrid[iu]
                wt = wts[iu]
                Mc = base + om * u
                fx = (Mc - M0) / dM
                if fx < 0.0:
                    fx = 0.0
                if fx > nM - 1.000001:
                    fx = nM - 1.000001
                ix = int(fx); ux = fx - ix
                s0 = Stabs[q, ix]; s1 = Stabs[q, ix + 1]
                Sv = s0 + (s1 - s0) * ux
                Sd = (s1 - s0) / dM
                sub += wt * Sv
                dS += wt * Sd
                dsd += wt * Sd * (dxi_dsd + u * dom_dsd)
                dal += wt * Sd * (dxi_dal + u * dom_dal) + wt * u * Rs[iu] * Sv
            c = ge * deta
            P[q] += c * sub
            G[q, 0] += c * dS
            G[q, 1] += c * dS * t
            g_grad(e, gm, gs, gw, Nj, ge, sub * deta, G[q], o_gm, o_gs, o_gw)
            tp = 1.0
            for k in range(3):
                G[q, o_al + k] += c * dal * tp
                G[q, o_be + k] += c * dsd * sd * tp
                tp *= t
    return P, G


class SNModel:
    def __init__(self, J=3, quad_alpha=False, quad_sd=True):
        self.J = J; self.quad_alpha = quad_alpha; self.quad_sd = quad_sd
        self.K = 0

    def names(self):
        J = self.J
        return (['a', 'b'] + [f'gm{j}' for j in range(J)] + [f'gls{j}' for j in range(J)]
                + [f'gw{j}' for j in range(1, J)] + ['sal0', 'sal1', 'sal2', 'sbe0', 'sbe1', 'sbe2'])

    def bounds(self):
        bd = []
        for nm in self.names():
            if nm == 'a': bd.append((-30, -10))
            elif nm == 'b': bd.append((-20, 5))
            elif nm.startswith('gm'): bd.append((1.4, 3.2))
            elif nm.startswith('gls'): bd.append((np.log(0.02), np.log(0.4)))
            elif nm.startswith('gw'): bd.append((-10, 10))
            elif nm == 'sal0': bd.append((-12, 12))
            elif nm == 'sal1': bd.append((-60, 60))
            elif nm == 'sal2': bd.append((-100, 100) if self.quad_alpha else (0, 0))
            elif nm == 'sbe0': bd.append((np.log(0.05), np.log(3.0)))
            elif nm == 'sbe1': bd.append((-6, 6))
            elif nm == 'sbe2': bd.append((-10, 10) if self.quad_sd else (0, 0))
        return bd
