"""SMCoupled3: storm-type regime synchronised with the fast factor.

States (type j, fast value k, phase p).  Phase p < m-1 -> p+1.  At phase m-1 the fast factor holds
w.p. 1 - rF[j]; otherwise a new run starts: with prob 1 - qT[j] the type stays and k' ~ piF[j];
with prob qT[j] the type is redrawn from piT (new type j') and k' ~ piF[j'].  Values vT[j] + vF[j][k]
(type-specific grids, vF[j][0] = 0, vT[0] = 0).  Both factors hold each value >= m intervals."""
import numpy as np
import pjg
from pjg import _logit, _sig, _softmax0, _phase_law


class SMCoupled3:
    def __init__(self, KT, KF, m):
        self.KT, self.KF, self.m = KT, KF, m
        self.K = KT * KF * m
        # transition params: per type: logit rF, logit qT, etaF (KF-1); plus etaT (KT-1)
        self.nT = KT * (2 + KF - 1) + (KT - 1)
        self.nvT = KT - 1
        self.nvF = KT * (KF - 1)
        self.size = self.nT + self.nvT + self.nvF

    def init(self, fast_dwells, type_runs, type_levels, fast_amp=0.45):
        """type_runs: mean number of fast runs per type visit"""
        tp = []
        for j in range(self.KT):
            tp += [_logit(1 / fast_dwells[j]), _logit(1 / type_runs[j])] + [0.0] * (self.KF - 1)
        tp += [0.0] * (self.KT - 1)
        vp = list(type_levels) + list(np.tile(fast_amp * np.arange(1, self.KF), self.KT))
        return np.concatenate([tp, vp])

    def bounds(self, min_dwell=1.5):
        lo, hi = [], []
        for j in range(self.KT):
            lo += [-13.0, -13.0] + [-6.0] * (self.KF - 1)
            hi += [_logit(1 / min_dwell), _logit(0.5)] + [6.0] * (self.KF - 1)
        lo += [-6.0] * (self.KT - 1)
        hi += [6.0] * (self.KT - 1)
        return (lo + [-4.0] * (self.nvT + self.nvF), hi + [4.0] * (self.nvT + self.nvF))

    def split(self, th):
        return th[:self.nT], th[self.nT:]

    def join(self, tp, vp):
        return np.concatenate([tp, vp])

    def values(self, vp):
        KT, KF = self.KT, self.KF
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(KT, KF - 1)
        v = np.empty(KT * KF)
        for j in range(KT):
            v[j * KF] = vT[j]
            v[j * KF + 1:(j + 1) * KF] = vT[j] + vF[j]
        return np.repeat(v, self.m)

    def _parts(self, tp):
        KT, KF = self.KT, self.KF
        rF = np.empty(KT)
        qT = np.empty(KT)
        piF = np.empty((KT, KF))
        pos = 0
        for j in range(KT):
            rF[j] = _sig(tp[pos])
            qT[j] = _sig(tp[pos + 1])
            piF[j] = _softmax0(tp[pos + 2:pos + 1 + KF])
            pos += 1 + KF
        piT = _softmax0(tp[pos:pos + KT - 1])
        return rF, qT, piF, piT

    def trans(self, tp):
        KT, KF, m = self.KT, self.KF, self.m
        rF, qT, piF, piT = self._parts(tp)
        K = KT * KF * m
        T = np.zeros((K, K))
        for j in range(KT):
            for k in range(KF):
                b = (j * KF + k) * m
                for p in range(m - 1):
                    T[b + p, b + p + 1] = 1.0
                last = b + m - 1
                T[last, last] += 1 - rF[j]
                for k2 in range(KF):
                    T[last, (j * KF + k2) * m] += rF[j] * (1 - qT[j]) * piF[j, k2]
                for j2 in range(KT):
                    for k2 in range(KF):
                        T[last, (j2 * KF + k2) * m] += rF[j] * qT[j] * piT[j2] * piF[j2, k2]
        # initial law: stationary type weights ∝ piT[j] * mean visit length (fast runs / qT * dwell)
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wT /= wT.sum()
        p0 = np.zeros(K)
        for j in range(KT):
            ph = _phase_law(rF[j], m)
            p0[j * KF * m:(j + 1) * KF * m] = wT[j] * (piF[j][:, None] * ph[None, :]).ravel()
        return T, p0

    def describe(self, th):
        tp, vp = self.split(th)
        KT, KF, m = self.KT, self.KF, self.m
        rF, qT, piF, piT = self._parts(tp)
        vT = np.concatenate([[0.0], vp[:self.nvT]])
        vF = vp[self.nvT:].reshape(KT, KF - 1)
        wT = np.array([piT[j] / qT[j] * (m - 1 + 1 / rF[j]) for j in range(KT)])
        wT /= wT.sum()
        out = ["smcoupled3", [round(float(w), 2) for w in wT]]
        for j in range(KT):
            vj = np.concatenate([[0.0], vF[j]])
            mu = (piF[j] * vj).sum()
            dwell = m - 1 + 1 / rF[j]
            out.append((round(float(vT[j] + mu), 2), round(dwell, 1), round(float(np.sqrt((piF[j] * (vj - mu) ** 2).sum())), 3),
                        round(dwell / qT[j], 0)))
        return tuple(out)
