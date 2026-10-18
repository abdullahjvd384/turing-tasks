"""Shared-grid semi-Markov coupled block (extends pjg)."""
import numpy as np
import pjg
from pjg import _logit, _sig, _softmax0, _phase_law


class SMCoupled2(pjg.Coupled):
    """Coupled block on a shared fast grid: level vT[j] (type) + vF[k] (fast value, common support);
    the type sets the fast redraw rate rF[j] and the fast law piF[j]; fast runs are NOT cut by type
    changes; fast runs last at least m intervals (phase-expanded).  size = nT + (KT-1) + (KF-1)."""
    def __init__(self, KT, KF, m):
        super().__init__(KT, KF)
        self.m = m
        self.nvF = KF - 1
        self.size = self.nT + self.nvT + self.nvF
        self.K = KT * KF * m

    def init(self, type_dwell, fast_dwells, ampT=0.6, ampF=0.5):
        tp = [_logit(1 / type_dwell)] + [0.0] * (self.KT - 1)
        for j in range(self.KT):
            tp += [_logit(1 / fast_dwells[j])] + [0.0] * (self.KF - 1)
        vp = list(ampT * np.arange(1, self.KT)) + list(ampF * np.arange(1, self.KF))
        return np.concatenate([tp, vp])

    def values(self, vp):
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = np.concatenate([[0.0], vp[self.nvT:]])
        v = (vT[:, None] + vF[None, :]).ravel()
        return np.repeat(v, self.m)

    def trans(self, tp):
        KT, KF, m = self.KT, self.KF, self.m
        rT, piT, rF, piF = self._parts(tp)
        K = KT * KF * m
        Tt = (1 - rT) * np.eye(KT) + rT * np.outer(np.ones(KT), piT)
        Ff = np.zeros((KT, KF * m, KF * m))
        for j in range(KT):
            for k in range(KF):
                for p in range(m - 1):
                    Ff[j, k * m + p, k * m + p + 1] = 1.0
                Ff[j, k * m + m - 1, k * m + m - 1] = 1 - rF[j]
                for k2 in range(KF):
                    Ff[j, k * m + m - 1, k2 * m] += rF[j] * piF[j, k2]
        T = np.zeros((K, K))
        for j in range(KT):
            for j2 in range(KT):
                T[j * KF * m:(j + 1) * KF * m, j2 * KF * m:(j2 + 1) * KF * m] = Tt[j, j2] * Ff[j2]
        p0 = np.zeros(K)
        for j in range(KT):
            ph = _phase_law(rF[j], m)
            p0[j * KF * m:(j + 1) * KF * m] = piT[j] * (piF[j][:, None] * ph[None, :]).ravel()
        return T, p0

    def bounds(self, min_dwell):
        lo_t = [-13.0] + [-6.0] * (self.KT - 1)
        hi_t = [_logit(1 / 20.0)] + [6.0] * (self.KT - 1)
        for j in range(self.KT):
            lo_t += [-13.0] + [-6.0] * (self.KF - 1)
            hi_t += [_logit(1 / min_dwell)] + [6.0] * (self.KF - 1)
        return (lo_t + [-4.0] * (self.nvT + self.nvF), hi_t + [4.0] * (self.nvT + self.nvF))

    def describe(self, th):
        tp, vp = self.split(th)
        KT, KF = self.KT, self.KF
        rT, piT, rF, piF = self._parts(tp)
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = np.concatenate([[0.0], vp[self.nvT:]])
        out = ["smcoupled2", round(1 / rT, 1), [round(float(p), 2) for p in piT], [round(float(v), 2) for v in vF]]
        for j in range(KT):
            mu = (piF[j] * vF).sum()
            out.append((round(float(vT[j] + mu), 2), round(self.m - 1 + 1 / rF[j], 1), round(float(np.sqrt((piF[j] * (vF - mu) ** 2).sum())), 3)))
        return tuple(out)
