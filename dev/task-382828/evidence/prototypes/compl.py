"""Prototype reference with catalogue incompleteness near the magnitude limit (for proto_v7).

Completeness on measured mag is a staircase C(m) = sum_j c_j 1[m <= mag_limit - delta_j],
delta_j = 0, 0.05, ..., DMAX, c = softmax(z), so C = 1 brighter than mag_limit - DMAX and any
non-increasing shape closer to the limit. Then
  P(selected | mu, V, eta, component) = sum_j c_j Phi((mag_limit - delta_j - mu - ...) / sqrt(...)),
i.e. the reference's selection table T(L) read at L - delta_j, and each galaxy's likelihood gains
the factor C(mag_i). Modes: "oracle" (C fixed to a given function) and "free" (z fitted).
"""
import math
import sys
from pathlib import Path

import numba as nb
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tasks" / "task-382828" / "solution"))
import estimate as E  # noqa: E402

DSTEP = 0.05
DMAX = 1.2
DELTAS = np.round(np.arange(0.0, DMAX + 1e-9, DSTEP), 4)


@nb.njit(nogil=True, cache=False)
def den_part_c(off, nlom, Lk, L0, hL, Vk, V0, hV, T, deltas, cw, i0, i1, Wacc, gc):
    NL, NV = T.shape
    J = deltas.shape[0]
    ll = 0.0
    tj_ = np.empty(J); j_ = np.empty(J, np.int64)
    for i in range(i0, i1):
        den = 0.0
        tmp = np.zeros(J)
        for k in range(off[i], off[i + 1]):
            fl = (Vk[k] - V0) / hV; l = int(math.floor(fl))
            if l < 0:
                l = 0
            if l > NV - 2:
                l = NV - 2
            tl = fl - l
            om = math.exp(nlom[k])
            for q in range(J):
                fj = (Lk[k] - deltas[q] - L0) / hL; j = int(math.floor(fj))
                if j < 0:
                    j = 0
                if j > NL - 2:
                    j = NL - 2
                tj = fj - j
                v = ((1 - tj) * (1 - tl) * T[j, l] + tj * (1 - tl) * T[j + 1, l]
                     + (1 - tj) * tl * T[j, l + 1] + tj * tl * T[j + 1, l + 1])
                tmp[q] += om * v
                den += om * cw[q] * v
        ll += math.log(den)
        for q in range(J):
            gc[q] += tmp[q] / den
        for k in range(off[i], off[i + 1]):
            fl = (Vk[k] - V0) / hV; l = int(math.floor(fl))
            if l < 0:
                l = 0
            if l > NV - 2:
                l = NV - 2
            tl = fl - l
            for q in range(J):
                fj = (Lk[k] - deltas[q] - L0) / hL; j = int(math.floor(fj))
                if j < 0:
                    j = 0
                if j > NL - 2:
                    j = NL - 2
                tj = fj - j
                c = math.exp(nlom[k]) * cw[q] / den
                Wacc[j, l] += c * (1 - tj) * (1 - tl); Wacc[j + 1, l] += c * tj * (1 - tl)
                Wacc[j, l + 1] += c * (1 - tj) * tl; Wacc[j + 1, l + 1] += c * tj * tl
    return ll


class CEngine(E.Engine):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        hL = self.hL
        self.L0 = self.Lk.min() - DMAX - 2 * hL
        NL = int(math.ceil((self.Lk.max() + 2 * hL - self.L0) / hL)) + 1
        self.Lnodes = self.L0 + hL * np.arange(NL)
        NG = len(self.G); NVn = len(self.Vnodes); C = self.C
        self.T = np.empty((NL, NVn)); self.dTd = np.empty((NL, NVn, C, NG))
        self.dTs2 = np.empty((NL, NVn, C, NG)); self.Phi = np.empty((NL, NVn, C, NG))
        rc = np.linspace(0, NL, len(self.gcuts) + 1).astype(int)
        self.tcuts = list(zip(rc[:-1], rc[1:]))
        self.cw = np.zeros(len(DELTAS)); self.cw[0] = 1.0
        self.gc = np.zeros(len(DELTAS))

    def evaluate(self, a, b, w, dm, sig2):
        C, NG = self.C, len(self.G)
        w = np.ascontiguousarray(w); dm = np.ascontiguousarray(dm); sig2 = np.ascontiguousarray(sig2)
        acc = [(np.zeros((C, NG)), np.zeros((C, NG)), np.zeros((C, NG))) for _ in self.gcuts]
        futs = [self.pool.submit(E.num_part, self.x, self.sx, self.m, self.off, self.nmu, self.nlom, self.nV,
                                 self.G, self.u, w, dm, sig2, a, b, i0, i1, *acc[t])
                for t, (i0, i1) in enumerate(self.gcuts)]
        tf = [self.pool.submit(E.table_part, self.Lnodes, self.Vnodes, self.u, w, dm, sig2, a, b, j0, j1,
                               self.T, self.dTd, self.dTs2, self.Phi) for (j0, j1) in self.tcuts]
        ll_num = sum(f.result() for f in futs)
        for f in tf:
            f.result()
        Ws = [np.zeros_like(self.T) for _ in self.gcuts]
        gcs = [np.zeros(len(DELTAS)) for _ in self.gcuts]
        dfs = [self.pool.submit(den_part_c, self.off, self.nlom, self.Lk, self.L0, self.hL, self.nV, self.V0, self.hV,
                                self.T, DELTAS, self.cw, i0, i1, Ws[t], gcs[t]) for t, (i0, i1) in enumerate(self.gcuts)]
        ll_den = sum(f.result() for f in dfs)
        self.gc = sum(gcs)
        W = sum(Ws)
        gw = sum(a_[0] for a_ in acc) - np.einsum("jl,jlcg->cg", W, self.Phi)
        gd = sum(a_[1] for a_ in acc) - np.einsum("jl,jlcg->cg", W, self.dTd)
        gs2 = sum(a_[2] for a_ in acc) - np.einsum("jl,jlcg->cg", W, self.dTs2)
        ga = gd.sum(); gb = (gd * self.u[None, :]).sum()
        return ll_num - ll_den, ga, gb, gw, gd, gs2


class CModel(E.TFModel):
    """TFModel with the completeness staircase. mode "oracle": cw fixed; "free": softmax logits z
    appended to the parameter vector."""

    def __init__(self, gal, meta, mode="free", cfun=None, frac_knots=E.FRAC_KNOTS, nodes=None):
        self.mode = mode
        orig = E.Engine
        E.Engine = CEngine
        try:
            super().__init__(gal, meta, frac_knots=frac_knots, nodes=nodes)
        finally:
            E.Engine = orig
        d = np.maximum(self.mlim - self.m, 0.0)                     # distance above the limit
        self.jmax = np.minimum(np.floor(d / DSTEP + 1e-9).astype(int), len(DELTAS) - 1)
        self.J = len(DELTAS)
        if mode == "oracle":
            # C on [delta_j, delta_{j+1}) above the limit = cumsum(cw)[j]: take the given function at
            # the interval midpoints, and 1 beyond DMAX
            Ct = np.r_[cfun(-(DELTAS[:-1] + 0.5 * DSTEP)), 1.0]
            self.cw_fixed = np.maximum(np.diff(np.r_[0.0, Ct]), 0.0)
        self.nbase = None

    def _cw(self, z):
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def split_c(self, p):
        if self.mode == "free":
            return p[:-self.J], p[-self.J:]
        if self.mode == "logistic":
            return p[:-2], p[-2:]
        return p, None

    def _cw_logistic(self, z):
        """Staircase weights of C(d) = 1 / (1 + exp((d - m50) / w)), d = mag - mag_limit, and their
        derivatives with respect to (m50, log w)."""
        m50, w = z[0], math.exp(z[1])
        d = -(DELTAS[:-1] + 0.5 * DSTEP)
        C = 1.0 / (1.0 + np.exp((d - m50) / w))
        dC_dm50 = C * (1 - C) / w
        dC_dlw = C * (1 - C) * (d - m50) / w
        Ct = np.r_[C, 1.0]
        cw = np.diff(np.r_[0.0, Ct])
        J = np.stack([np.diff(np.r_[0.0, dC_dm50, 0.0]), np.diff(np.r_[0.0, dC_dlw, 0.0])])
        return cw, J

    def nll_grad(self, p):
        pb, z = self.split_c(p)
        if self.mode == "logistic":
            cw, Jc = self._cw_logistic(z)
        else:
            cw = self._cw(z) if z is not None else self.cw_fixed
        self.eng.cw = np.ascontiguousarray(cw)
        f, g = super().nll_grad(pb)
        Cc = np.cumsum(cw)
        Ci = Cc[self.jmax]
        f -= float(np.log(Ci).sum())
        if z is None:
            return f, g
        # d ll / d cw_j = sum_i 1[j <= jmax_i] / C_i - gc_j
        inv = np.bincount(self.jmax, weights=1.0 / Ci, minlength=self.J)
        dnum = np.cumsum(inv[::-1])[::-1]
        dll = dnum - self.eng.gc
        if self.mode == "logistic":
            return f, np.concatenate([g, -(Jc @ dll)])
        dz = cw * (dll - (dll * cw).sum())
        return f, np.concatenate([g, -dz])

    def start(self, a0, b0, core=None):
        p = super().start(a0, b0, core=core)
        if self.mode == "free":
            z = np.zeros(self.J); z[0] = 3.0
            p = np.concatenate([p, z])
        elif self.mode == "logistic":
            p = np.concatenate([p, [-0.2, math.log(0.1)]])
        return p

    def bounds(self):
        bd = super().bounds()
        if self.mode == "free":
            bd += [(-12.0, 12.0)] * self.J
        elif self.mode == "logistic":
            bd += [(-1.0, 0.6), (math.log(0.02), math.log(0.5))]
        return bd

    def completeness(self, p):
        _, z = self.split_c(p)
        if self.mode == "logistic":
            cw = self._cw_logistic(z)[0]
        else:
            cw = self._cw(z) if z is not None else self.cw_fixed
        return np.cumsum(cw)                                         # C at mag_limit - delta_j


def fit(gal, meta, mode="free", cfun=None):
    a0, b0 = E.quick_start(gal, meta)
    one = CModel(gal, meta, mode=mode, cfun=cfun, frac_knots=None)
    r1 = one.fit(one.start(a0, b0))
    core, zc = one.split_c(r1.x)
    model = CModel(gal, meta, mode=mode, cfun=cfun, nodes=(one.off, one.nmu, one.nlom, one.nvar))
    best = None
    for p0 in E.mixture_starts(model, a0, b0, core):
        if mode in ("free", "logistic"):
            p0 = np.concatenate([p0[:-len(zc)], zc])
        r = model.fit(p0)
        if best is None or r.fun < best.fun:
            best = r
    pb, _ = model.split_c(best.x)
    return float(best.x[0]), float(best.x[1]), E.scatter_quantiles(model, pb), model.completeness(best.x)
