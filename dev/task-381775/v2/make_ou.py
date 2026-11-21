"""Derive solution/evidence/ou_level.py from solution/estimate.py: a correct alternative with a different model
class for the hidden level factors (a Gaussian AR(1) chain of log L on the grid, i.e. a discretised
log-Ornstein-Uhlenbeck process with mean reversion and innovation variance estimated from the sampled paths, filtered
by a banded forward filter and backward sampler) instead of the reference's Markov jump chain with a free jump law.
Everything else is the reference's code (latent-time sampler, labels, duration histogram, M-step). Run after every
reference change.  usage: python make_ou.py"""
from pathlib import Path

SOL = Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"
s = (SOL / "estimate.py").read_text(encoding="utf-8")

HEAD = ('"""Correct alternative for remediation-audit-cascades with a different model class for the level factors:\n'
        'each factor (C and the type factors D_i) is a Gaussian AR(1) chain of its log value on a 61-point grid per\n'
        '5-min block (a discretised log-Ornstein-Uhlenbeck process: stationary N(0, sigma^2), autocorrelation a per block,\n'
        'transitions restricted to +-BAND grid points), sigma and a re-estimated from the sampled paths each sweep and\n'
        'the paths drawn by a banded forward filter and backward sampler. The reference instead uses a Markov jump\n'
        'chain with a free jump law. The latent action times, the labels, the duration histogram and the M-step are the\n'
        'reference\'s code.\n\nReference description (the level paragraph is replaced as above):\n')

OU = '''
@njit(cache=True, parallel=True)
def ffbs_ou(cnt, expo, Lq, T, pri, u_pick, Lidx, soff, nst):
    """Path of one level factor for every (row, epoch): a Gaussian AR(1) chain of log L on the grid with the banded
    transition T[q, d] (from grid point q to q + d - B), started from the stationary law pri; forward filtering from
    the background counts per 60-s step and the exposure per step, then backward sampling."""
    Qn = Lq.shape[0]
    B = (T.shape[1] - 1) // 2
    logL = np.log(Lq)
    ns = len(nst)
    R = cnt.shape[0]
    nmax = 0
    for s in range(ns):
        nmax = max(nmax, nst[s])
    for job in prange(R * ns):
        i = job // ns; s = job % ns
        al = np.zeros((nmax, Qn))
        pred = np.zeros(Qn)
        w = np.zeros(Qn)
        o = soff[s]; n = nst[s]
        for t in range(n):
            mx = -1e300
            for q in range(Qn):
                v = cnt[i, o + t] * logL[q] - Lq[q] * expo[i, o + t]
                al[t, q] = v
                if v > mx:
                    mx = v
            for q in range(Qn):
                al[t, q] = np.exp(al[t, q] - mx)
        tot = 0.0
        for q in range(Qn):
            al[0, q] *= pri[q]; tot += al[0, q]
        for q in range(Qn):
            al[0, q] /= tot
        for t in range(1, n):
            for q in range(Qn):
                pred[q] = 0.0
            for q in range(Qn):
                wq = al[t - 1, q]
                if wq == 0.0:
                    continue
                for d in range(-B, B + 1):
                    q2 = q + d
                    if q2 >= 0 and q2 < Qn:
                        pred[q2] += wq * T[q, d + B]
            tot = 0.0
            for q in range(Qn):
                tot += al[t, q] * pred[q]
            if tot > 0.0:
                for q in range(Qn):
                    al[t, q] = al[t, q] * pred[q] / tot
            else:                                   # observation and prediction do not overlap (underflow)
                tot = 0.0
                for q in range(Qn):
                    tot += pred[q]
                for q in range(Qn):
                    al[t, q] = pred[q] / tot
        uu = u_pick[i, o + n - 1]; acc = 0.0; cur = Qn - 1
        for q in range(Qn):
            acc += al[n - 1, q]
            if uu <= acc:
                cur = q; break
        Lidx[i, o + n - 1] = cur
        for t in range(n - 2, -1, -1):
            tot = 0.0
            for q in range(Qn):
                d = cur - q
                if d >= -B and d <= B:
                    w[q] = al[t, q] * T[q, d + B]
                else:
                    w[q] = 0.0
                tot += w[q]
            nq = cur
            if tot > 0.0:
                uu = u_pick[i, o + t] * tot; acc = 0.0
                for q in range(Qn):
                    acc += w[q]
                    if w[q] > 0.0 and uu <= acc:
                        nq = q; break
            cur = nq
            Lidx[i, o + t] = cur


class OUFactor:
    """One factor of the level, `rows` paths with one law: a Gaussian AR(1) chain of log L on its own 61-point grid
    over blocks of BS 60-s steps (stationary N(0, sigma^2), autocorrelation a per block, transitions within +-BAND
    grid points); sigma and a are re-estimated from the sampled (recentred) block paths every sweep. The block length
    (5 min) keeps each AR(1) innovation about two grid points wide, so the discretised chain does not freeze."""

    def __init__(self, rows, NS, Lq):
        self.logL = np.linspace(-LOG_RANGE, LOG_RANGE, NQ_OU); self.Lq = np.exp(self.logL)
        self.rows = rows
        self.idx = np.full((rows, NS), NQ_OU // 2, np.int64)
        self.bidx = None
        self.sigma = 0.35; self.a = float(np.exp(-BS * DT / 1800.0)); self.pj = 1.0 - self.a
        self._law()

    def _law(self):
        x = self.logL
        self.prior = np.exp(-0.5 * (x / self.sigma) ** 2); self.prior /= self.prior.sum()
        v = self.sigma ** 2 * (1.0 - self.a ** 2)
        T = np.zeros((len(x), 2 * BAND + 1))
        for q in range(len(x)):
            for d in range(-BAND, BAND + 1):
                if 0 <= q + d < len(x):
                    T[q, d + BAND] = np.exp(-0.5 * (x[q + d] - self.a * x[q]) ** 2 / v)
            T[q] /= T[q].sum()
        self.T = T

    def _blocks(self, soff, nst):
        nb = (nst + BS - 1) // BS
        self.nb = nb.astype(np.int64); self.boff = np.r_[0, np.cumsum(nb)[:-1]].astype(np.int64)
        self.blk = np.concatenate([self.boff[s] + np.arange(nst[s]) // BS for s in range(len(nst))])
        self.NB = int(nb.sum())
        self.bidx = np.full((self.rows, self.NB), NQ_OU // 2, np.int64)
        self.pair = np.ones(self.NB - 1, bool); self.pair[self.boff[1:] - 1] = False   # pairs inside an epoch

    def values(self):
        return self.Lq[self.idx]

    def sample(self, cnt, expo, rng, soff, nst):
        if self.bidx is None:
            self._blocks(soff, nst)
        rows = cnt.shape[0]
        cb = np.zeros((rows, self.NB)); eb = np.zeros((rows, self.NB))
        for i in range(rows):
            cb[i] = np.bincount(self.blk, weights=cnt[i], minlength=self.NB)
            eb[i] = np.bincount(self.blk, weights=expo[i], minlength=self.NB)
        ffbs_ou(cb, eb, self.Lq, self.T, self.prior, rng.uniform(size=(rows, self.NB)), self.bidx, self.boff, self.nb)
        self.idx = self.bidx[:, self.blk]

    def recentre(self):
        """Keep each path row's mean log value at 0 (the daily profile absorbs the constant)."""
        step = self.logL[1] - self.logL[0]
        for i in range(self.rows):
            sh = int(np.rint(self.logL[self.bidx[i]].mean() / step))
            if sh:
                self.bidx[i] = np.clip(self.bidx[i] - sh, 0, NQ_OU - 1)
        self.idx = self.bidx[:, self.blk]

    def refresh_prior(self):
        x = self.logL[self.bidx]
        self.sigma = float(np.clip(np.sqrt((x ** 2).mean()), 0.05, 1.5))
        x0 = x[:, :-1][:, self.pair]; x1 = x[:, 1:][:, self.pair]
        den = (x0 ** 2).sum()
        if den > 0:
            self.a = float(np.clip((x0 * x1).sum() / den, 0.3, 0.999))
        self.pj = (1.0 - self.a) / BS                # per 60-s step (type_dwell / common_dwell = DT / pj)
        self._law()


def fit('''

subs = [('"""Reference estimator for remediation-audit-cascades.\n', HEAD),
        ("NMH = 9\n", "NMH = 9\nNQ_OU = 61               # grid of the AR(1) level factors (step 0.1 in log L)\n"
         "BS = 5                   # AR(1) block: 5 steps of 60 s\n"
         "BAND = 12                # AR(1) transitions reach +-12 grid points (+-1.2 in log L) per block\n"),
        ("\ndef fit(", OU),
        ("typf = JumpFactor(D, NS, Lq)", "typf = OUFactor(D, NS, Lq)"),
        ("comf = JumpFactor(1, NS, Lq) if", "comf = OUFactor(1, NS, Lq) if"),
        ("usage: python3 estimate.py", "usage: python3 ou_level.py")]
for a, b in subs:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
(SOL / "evidence" / "ou_level.py").write_text(s, encoding="utf-8", newline="\n")
print("ou_level.py written")
