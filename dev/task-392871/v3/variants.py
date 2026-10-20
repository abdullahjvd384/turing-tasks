"""Trap variants of the v3 reference (same engine, one modelling mistake each)."""
import numpy as np
try:
    import oracle_core as R              # staged copy of solution/estimate.py (controls)
except ImportError:
    import estimate as R


class VClaims(R.Claims):
    def __init__(self, raw, SN, SO, T, TB, centre, inspection=True, lag_groups=R.N_LAG, pooled=False,
                 starts="both", span=R.SPAN):
        a, b, o, cl = (raw[:, k].astype(np.int64) for k in range(1, 5))
        SNe, SOe = {"both": (SN, SO), "SN": (SN, SN), "SO": (SO, SO), "min": (min(SN, SO),) * 2,
                    "max": (max(SN, SO),) * 2}[starts]
        self.SN, self.SO, self.T, self.TB, self.c = int(SNe), int(SOe), int(T), int(TB), float(centre)
        self.n = len(a)
        net = o == b
        lag = o - b
        G = lag_groups
        if pooled:
            start = np.where(net, self.SN, self.SO)
            p = R.delay_pmf(o, cl, 0, self.T) if False else _pool(o, cl, start, self.T)
            self.pN, self.pO = p, [p] * R.N_LAG
        else:
            self.pN = R.delay_pmf(b[net], cl[net], self.SN, self.T)
            pg = []
            for g in range(G):
                sel = (~net) & (np.minimum(lag, G) == g + 1)
                pg.append(R.delay_pmf(o[sel], cl[sel], self.SO, self.T))
            self.pO = [pg[min(L, G) - 1] for L in range(1, R.N_LAG + 1)]
        self.MM = self.T + R.MAX_STAY + 2
        stays, sid, scnt = np.unique(np.stack([a, b], 1), axis=0, return_inverse=True, return_counts=True)
        sid = sid.ravel()
        self.sa, self.sb, self.scnt = stays[:, 0], stays[:, 1], scnt.astype(float)
        J = R.MAX_STAY
        j = np.arange(J)
        self.smask = j[None, :] <= (self.sb - self.sa)[:, None]
        self.sday = np.where(self.smask, self.sb[:, None] - j[None, :], 0)
        since, until = self.sday - self.sa[:, None], j[None, :] + 0 * self.sday
        self.pos = np.stack([np.where(self.smask, since == k, False) for k in range(R.SPAN)]
                            + [np.where(self.smask, until == k, False) for k in range(R.SPAN)]).astype(float)
        if span < R.SPAN:          # textbook check-in / check-out effect: only the first `span` factors per side free
            self.pos[span:R.SPAN] = 0.0
            self.pos[R.SPAN + span:] = 0.0
        nb = self.TB + 1
        A = np.zeros((nb, J, self.MM + 1))
        for bb in range(nb):
            for jj in range(J):
                if inspection:
                    A[bb, jj, jj] += float(R.window_prob(self.pN, self.SN - bb, self.T - bb))
                else:      # recorded failure day taken literally: network failure on day O = b - jj .. b
                    for Lm in range(0, jj + 1):            # O = b - Lm, m = jj - Lm
                        O = bb - Lm
                        wn = float(R.window_prob(self.pN, self.SN - O, self.T - O))
                        m = jj - Lm
                        A[bb, jj, m] += wn
                        if m - 1 >= 0:
                            A[bb, jj, m - 1] -= wn
            for L in range(1, self.T - bb + 1):
                O = bb + L
                wo = float(R.window_prob(self.pO[min(L, R.N_LAG) - 1], self.SO - O, self.T - O))
                for jj in range(J):
                    m = jj + L
                    A[bb, jj, m] += wo
                    A[bb, jj, m - 1] -= wo
        self.A = A[:, :, :self.MM].reshape(nb * J, self.MM)
        self.J = J
        key = np.stack([sid, o], 1)
        rows, rcnt = np.unique(key, axis=0, return_counts=True)
        self.rs, self.ro, self.rcnt = rows[:, 0], rows[:, 1], rcnt.astype(float)
        rb = self.sb[self.rs]
        rnet = (self.ro == rb) & inspection
        L = self.ro - rb
        m_hi = np.where(rnet[:, None], j[None, :], j[None, :] + L[:, None])
        m_lo = np.where(rnet[:, None], -1, j[None, :] + L[:, None] - 1)
        rmask = self.smask[self.rs]
        self.m_hi = np.where(rmask, np.minimum(m_hi, self.MM - 1), self.MM)
        self.m_lo = np.where(rmask & (m_lo >= 0), np.minimum(m_lo, self.MM - 1), self.MM)
        self.rmask = rmask
        self.x = np.arange(self.MM) + 1.0 - self.c


def _pool(o, cl, start, T, iters=20000):
    """One delay pmf for all claims (origin = recorded failure day), each claim truncated to its own portal."""
    k_obs = cl - o
    lo = np.clip(start - o, 0, R.MAX_DELAY); hi = np.clip(T - o, 0, R.MAX_DELAY)
    ks = np.arange(R.MAX_DELAY + 1)
    (wlo, whi), cnt = np.unique(np.stack([lo, hi]), axis=1, return_counts=True)
    inside = (ks[None, :] >= wlo[:, None]) & (ks[None, :] <= whi[:, None])
    n_k = np.bincount(k_obs, minlength=R.MAX_DELAY + 1).astype(float)
    p = n_k / n_k.sum()
    for _ in range(iters):
        new = n_k / np.maximum((cnt / (inside @ p)) @ inside, 1e-300); new /= new.sum()
        if np.max(np.abs(new - p)) < 1e-13:
            return new
        p = new
    return p


VARIANTS = {
    "ref": {},
    "no_inspection": dict(inspection=False),
    "pooled_delay": dict(pooled=True),
    "owner_one_pmf": dict(lag_groups=1),
    "start_min": dict(starts="min"),
    "start_max": dict(starts="max"),
    "v2like": dict(inspection=False, pooled=True, starts="min"),
    "midday": dict(centre=0.5),           # fluid-service hours ignored: exposure at the middle of the day
    "day_factors": dict(span=1),          # check-in-day and check-out-day factors only
}


def run(data, prefix, name):
    import json
    from pathlib import Path
    data = Path(data)
    st = json.loads((data / f"{prefix}portal.json").read_text())
    raw = np.loadtxt(data / f"{prefix}claims.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    kw = dict(VARIANTS[name])
    centre = kw.pop("centre", None)
    d = VClaims(raw, st["network_portal_start_day"], st["owner_portal_start_day"], st["export_day"],
                st["last_checkout_day"], R.service_centre(data, prefix) if centre is None else centre, **kw)
    med, q95, _, _ = R.fit(d)
    return med, q95
