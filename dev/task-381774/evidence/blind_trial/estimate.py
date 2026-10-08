#!/usr/bin/env python
"""
Hurst exponent of a fractional-OU log-volatility from ten years of one-minute prices.

Usage: python estimate.py --data-dir <DIR> --output <FILE>

Method
------
1. One-minute log returns per day (overnight moves are dropped: the volatility clock runs
   only in trading hours).  Isolated price jumps are removed with a local bipower threshold
   (never smaller than 7 ticks).
2. Microstructure noise variance (independent noise + cent rounding) per day is modelled as
   omega2_d = a + b / Pbar_d^2 and fitted to the daily first-order return autocovariances.
3. Integrated variance over 30-minute blocks (13 per day) from subsampled q-minute returns
   (averaged over the q offsets; prices strictly inside each block, so block errors are
   independent) minus the noise bias.  Y = log(block IV) with the time-of-day mean removed
   (absorbs the deterministic multiplicative intraday pattern s).
4. Y_n = 2 * (block average of X) + measurement error.  Its spectral density is computed
   exactly: aliased spectrum of the block-averaged stationary fOU process (spectral density
   eta^2 Gamma(2H+1) sin(pi H)/(2 pi) |x|^{1-2H}/(kappa^2+x^2)) plus white noise.
   (H, kappa, eta, noise level) are fitted by binned Whittle likelihood on the differenced
   series; H is read off the profile likelihood.
5. Days whose prices are too coarse relative to the volatility (cent rounding at low
   prices) are not used at the 30-minute level; their contiguous runs enter the same
   likelihood at the daily level (sparse sampling, own noise level, shared H/kappa/eta).
"""
import argparse, json, math, os, sys, time, warnings
import numpy as np
from scipy.optimize import minimize, minimize_scalar
from scipy.ndimage import uniform_filter1d, median_filter

M = 390          # one-minute returns per day
KAPPA_MAX = 3.0  # per trading day; faster mean reversion is not identifiable from 30-min blocks
TICK = 0.01

# ---------------------------------------------------------------- data
def load_prices(data_dir):
    import pandas as pd
    df = pd.read_csv(os.path.join(data_dir, 'prices.csv.gz'))
    df = df.dropna()
    days = np.unique(df['day'].values)
    P = np.full((len(days), M + 1), np.nan)
    di = np.searchsorted(days, df['day'].values)
    mi = df['minute'].values.astype(int)
    ok = (mi >= 0) & (mi <= M)
    P[di[ok], mi[ok]] = df['price'].values[ok]
    idx = np.arange(M + 1)
    for d in np.where(np.isnan(P).any(1))[0]:
        row = P[d]; g = ~np.isnan(row)
        if g.sum() >= 2:
            P[d] = np.interp(idx, idx[g], row[g])
    P = P[~np.isnan(P).any(1)]
    P = np.maximum(P, TICK / 2)
    return P

# ---------------------------------------------------------------- features
def clean_returns(lp, thr=7.0, half=15):
    r = np.diff(lp, axis=1)
    tick2 = (TICK / np.exp(lp[:, :-1])) ** 2   # a jump must exceed thr ticks
    a = np.abs(r)
    bp = np.zeros_like(a)
    bp[:, 1:] = a[:, 1:] * a[:, :-1]
    # local bipower variance from a centred window (robust to isolated jumps)
    loc = uniform_filter1d(bp, 2 * half + 1, axis=1, mode='nearest') * (np.pi / 2)
    dlev = (np.pi / 2) * bp[:, 1:].mean(1, keepdims=True)
    loc = np.maximum(np.maximum(loc, 0.2 * dlev), tick2)
    jump = a > thr * np.sqrt(np.maximum(loc, 1e-300))
    rc = np.where(jump, 0.0, r)
    return rc, jump

def noise_var(r, win=41):
    """smoothed day-by-day noise variance (used only for screening)"""
    g1 = (r[:, 1:] * r[:, :-1]).mean(1)
    om2 = -uniform_filter1d(g1, win, mode='nearest')
    return np.maximum(om2, 0.0)

def block_rv(lpc, om2, k, q):
    """Noise-corrected integrated variance of k blocks per day from q-minute returns,
    averaged over the q sampling offsets.  Each block uses only prices strictly inside
    it (no price shared with the next block), so block errors are independent."""
    D = lpc.shape[0]; m = M // k
    out = np.zeros((D, k))
    for b in range(k):
        start = b * m
        end = start + m - 1 if b < k - 1 else M
        acc = np.zeros(D); wsum = 0.0
        for o in range(q):
            pts = np.arange(start + o, end + 1, q)
            if len(pts) < 2:
                continue
            n = len(pts) - 1
            rv = (np.diff(lpc[:, pts], axis=1) ** 2).sum(1)
            # scale the covered n*q minutes to the block length
            acc += n * ((rv - 2 * om2 * n) * (m / (n * q)))
            wsum += n
        out[:, b] = acc / wsum
    return out

def log_series(rv):
    pos = rv[rv > 0]
    floor = np.quantile(pos, 0.002) if pos.size else 1e-12
    Y = np.log(np.maximum(rv, floor))
    return Y - Y.mean(0)

def segments(good, minlen):
    segs = []; d = 0; D = len(good)
    while d < D:
        if good[d]:
            e = d
            while e < D and good[e]:
                e += 1
            if e - d >= minlen:
                segs.append((d, e))
            d = e
        else:
            d += 1
    return segs

# ---------------------------------------------------------------- spectral model
def Ssum(lam, H, a, K=20):
    kk = np.arange(-K, K + 1)
    th = lam[:, None] + 2 * np.pi * kk[None, :]
    S = (np.abs(th) ** (-1 - 2 * H) / (a * a + th * th)).sum(1)
    tail = 2 * (2 * np.pi) ** (-3 - 2 * H) * (K + 0.5) ** (-2 - 2 * H) / (2 + 2 * H)
    return S + tail

def spec_diff(lam, H, la, lB, ls):
    """spectral density of the differenced block series.
    la = log(kappa*delta), lB = log(eta^2 delta^(2H)), ls = log(noise variance)"""
    CH = math.gamma(2 * H + 1) * math.sin(math.pi * H) / (2 * math.pi)
    s2 = np.sin(lam / 2) ** 2
    f = 16 * math.exp(lB) * CH * s2 * Ssum(lam, H, math.exp(la)) + math.exp(ls) / (2 * np.pi)
    return 4 * s2 * f

def binned_periodogram(Y, k, nfirst=30, ratio=1.035):
    """Y: (days, k) slot-demeaned log-IV of one segment -> binned periodogram of diff(Y)"""
    D = Y.shape[0]
    y = np.diff(Y.ravel())
    N = len(y); y = y - y.mean()
    I = np.abs(np.fft.rfft(y)) ** 2 / (2 * np.pi * N)
    j = np.arange(len(I)); lam = 2 * np.pi * j / N
    keep = (j > 0) & (lam <= np.pi)
    if k > 1:
        # drop frequencies at/next to harmonics of the daily cycle
        ph = (j * k / N) % 1.0
        dist = np.minimum(ph, 1 - ph) * N / k
        keep &= dist > 0.6
    j = j[keep]; lam = lam[keep]; I = I[keep]
    edges = list(range(1, nfirst + 1)); e = nfirst
    jm = j.max() if j.size else 1
    while e < jm:
        e = max(e + 1, int(math.ceil(e * ratio))); edges.append(e)
    edges = np.array(edges + [jm + 1])
    b = np.searchsorted(edges, j, side='right') - 1
    n = np.bincount(b); ok = n > 0
    Ib = np.bincount(b, I)[ok] / n[ok]; lb = np.bincount(b, lam)[ok] / n[ok]
    return lb, Ib, n[ok].astype(float)

class Whittle:
    """Binned Whittle quasi-likelihood, possibly combining several block resolutions
    (levels k blocks/day) that share (H, kappa, eta) but have their own noise level.
    Parameters are in physical units: kappa per day, eta^2 per day^(2H)."""
    def __init__(self, levels):
        # levels: list of (k, [parts]) with parts from binned_periodogram
        self.levels = []
        tot = 0.0
        for k, parts in levels:
            if not parts:
                continue
            lam = np.concatenate([p[0] for p in parts]); I = np.concatenate([p[1] for p in parts])
            n = np.concatenate([p[2] for p in parts])
            self.levels.append([k, lam, I, n]); tot += n.sum()
        self.ntot = tot
        for L in self.levels:
            L.append(L[3] / tot)
            L.append(float(np.sum(L[3] * L[2]) / L[3].sum() * 2 * np.pi))
        self.k0 = max(L[0] for L in self.levels)
        self.cache = {}
        self._keep = None

    def nll(self, H, t):
        lk, le = t[0], t[1]
        out = 0.0
        for j, (k, lam, I, n, W, v) in enumerate(self.levels):
            d = 1.0 / k
            f = spec_diff(lam, H, lk + math.log(d), le + 2 * H * math.log(d), t[2 + j])
            out += float(np.sum(W * (np.log(f) + I / f)))
        return out

    def default_starts(self, H):
        d0 = 1.0 / self.k0
        v0 = self.levels[0][5]
        starts = []
        for c in (1e-4, 3e-3, 0.1, 2.0):
            le0 = math.log(v0 * 0.05) - 2 * H * math.log(d0)
            starts.append(np.array([math.log(c), le0] + [math.log(L[5] * 0.3) for L in self.levels]))
        return starts

    def prof(self, H, starts=None):
        nl = len(self.levels)
        self._keep = self.cache.get(round(H, 6))
        if starts is None:
            starts = self.default_starts(H)
        bnds = [(math.log(1e-7), math.log(KAPPA_MAX)), (-45, 15)] + [(-25, 5)] * nl
        best = None
        for t0 in starts:
            t0 = np.clip(t0, [b[0] for b in bnds], [b[1] for b in bnds])
            r = minimize(lambda t: self.nll(H, t), t0, method='L-BFGS-B', bounds=bnds)
            if best is None or r.fun < best.fun:
                best = r
        self.cache[round(H, 6)] = best
        return best

    def fit(self, verbose=False):
        Hg = np.arange(0.02, 0.985, 0.03)
        vals = []
        prev = None
        for H in Hg:
            st = self.default_starts(H)
            if prev is not None:
                st = [prev] + st[1:3]
            r = self.prof(H, starts=st)
            prev = r.x
            vals.append(r.fun)
        # backward pass with warm starts to repair poor local optima
        for j in range(len(Hg) - 2, -1, -1):
            r = self.prof(Hg[j], starts=[self.cache[round(Hg[j + 1], 6)].x])
            if r.fun < vals[j]:
                vals[j] = r.fun
            else:
                self.cache[round(Hg[j], 6)] = self._keep
        vals = np.array(vals)
        i = int(np.argmin(vals))
        lo = Hg[max(i - 1, 0)]; hi = Hg[min(i + 1, len(Hg) - 1)]
        x_i = self.cache[round(Hg[i], 6)].x
        def f(H):
            return self.prof(H, starts=[x_i]).fun
        rr = minimize_scalar(f, bounds=(max(lo, 0.005), min(hi, 0.995)), method='bounded',
                             options={'xatol': 2e-3})
        H = float(rr.x) if rr.fun <= vals[i] else float(Hg[i])
        best = self.prof(H, starts=[x_i])
        info = dict(H=H, kappa=math.exp(best.x[0]), eta2=math.exp(best.x[1]),
                    nugget=[math.exp(x) for x in best.x[2:]], nll=best.fun * self.ntot,
                    profile=[(float(h), float((v - vals.min()) * self.ntot)) for h, v in zip(Hg, vals)])
        if verbose:
            print(f'  Whittle levels={[L[0] for L in self.levels]}: H={H:.4f} kappa={info["kappa"]:.4g}/day '
                  f'eta2={info["eta2"]:.4g} nugget={np.round(info["nugget"],4)}')
            print('  profile -2dlogL: ' + ' '.join(f'{h:.2f}:{2*v:.1f}' for h, v in info['profile']))
        return H, info

# ---------------------------------------------------------------- driver
def noise_model(rc, P, use):
    """Noise variance per day: omega2_d = a + b * (1/Pbar_d^2) / median(1/Pbar^2)
    (a: independent noise in log price, b: cent rounding / dollar-denominated noise),
    fitted by non-negative weighted least squares to the daily first-order
    autocovariances -mean(r_i r_{i+1})."""
    g1 = (rc[:, 1:] * rc[:, :-1]).mean(1)
    g0 = (rc ** 2).mean(1)
    u = 1.0 / P.mean(1) ** 2
    sel = use if use.sum() >= 250 else np.ones(len(u), bool)
    sel = sel & np.isfinite(g1) & (g0 > 0)
    un = u / np.median(u[sel])
    w = 1.0 / g0[sel] ** 2
    y = -g1[sel]; x = un[sel]
    def wls1(z):
        return max(np.sum(w * z * y) / np.sum(w * z * z), 0.0)
    A = np.array([[np.sum(w), np.sum(w * x)], [np.sum(w * x), np.sum(w * x * x)]])
    rhs = np.array([np.sum(w * y), np.sum(w * x * y)])
    cands = []
    try:
        c2 = np.linalg.solve(A, rhs)
        if c2[0] >= 0 and c2[1] >= 0:
            cands.append(c2)
    except np.linalg.LinAlgError:
        pass
    cands.append(np.array([wls1(np.ones_like(x)), 0.0]))
    cands.append(np.array([0.0, wls1(x)]))
    best = None
    for c in cands:
        r = np.sum(w * (y - c[0] - c[1] * x) ** 2)
        if best is None or r < best[0]:
            best = (r, c)
    coef = best[1]
    om2 = coef[0] + coef[1] * un
    return np.maximum(om2, 0.0), coef

def prepare(P, verbose=False, tau_max=1.0):
    lp = np.log(P)
    rc, jump = clean_returns(lp)
    om2s = noise_var(rc)
    lpc = np.concatenate([lp[:, :1], lp[:, :1] + np.cumsum(rc, axis=1)], axis=1)
    D = P.shape[0]
    # robust daily IV (10-minute subsampled, noise corrected) and day quality
    ivd = block_rv(lpc, om2s, 1, 10)[:, 0]
    ivs = np.maximum(median_filter(ivd, size=21, mode='nearest'), 1e-14)
    pbar = median_filter(P.mean(1), size=21, mode='nearest')
    tau = (TICK / pbar) ** 2 / (ivs / M)     # squared tick relative to 1-min variance
    om2, coef = noise_model(rc, P, tau <= tau_max)
    if verbose:
        print(f'  days={D} jumps removed={int(jump.sum())} noise var: model median={np.median(om2):.3g} '
              f'(a={coef[0]:.3g}, b={coef[1]:.3g}) smoothed median={np.median(om2s):.3g}; '
              f'tau quantiles={np.round(np.quantile(tau,[0,.5,.9,1]),3)}')
    return lpc, om2, tau

def choose_q(lpc, om2, k, good, qs):
    """sampling interval minimising the lag-1 variogram of log block IV (= min noise)"""
    best = None
    for q in qs:
        rv = block_rv(lpc[good], om2[good], k, q)
        Y = log_series(rv).ravel()
        v1 = np.mean(np.diff(Y) ** 2)
        if best is None or v1 < best[0]:
            best = (v1, q)
    return best[1]

def level_parts(lpc, om2, sel, k, qs, minlen, verbose=False):
    """periodogram parts of level k (blocks/day) over contiguous runs of selected days"""
    segs = segments(sel, minlen)
    if not segs:
        return [], None
    use = np.zeros(len(sel), bool)
    for a, b in segs:
        use[a:b] = True
    q = choose_q(lpc, om2, k, use, qs)
    rv = block_rv(lpc, om2, k, q)
    rvg = rv[use]
    pos = rvg[rvg > 0]
    floor = np.quantile(pos, 0.002) if pos.size else 1e-14
    Y = np.log(np.maximum(rv, floor))
    Y = Y - Y[use].mean(0)
    parts = [binned_periodogram(Y[a:b], k) for a, b in segs]
    if verbose:
        print(f'  level k={k}: q={q}, days={int(use.sum())}, segments={segs}, neg frac={np.mean(rvg <= 0):.4f}')
    return parts, q

def estimate_from_prices(P, verbose=False, k=13, tau_max=1.0, minlen=60):
    lpc, om2, tau = prepare(P, verbose=verbose, tau_max=tau_max)
    D = P.shape[0]
    good = tau <= tau_max
    segs = segments(good, minlen)
    fine = np.zeros(D, bool)
    for a, b in segs:
        fine[a:b] = True
    levels = []
    if fine.sum() >= 250:
        parts, _ = level_parts(lpc, om2, fine, k, (1, 2, 3, 4, 6), minlen, verbose)
        levels.append((k, parts))
        coarse = ~fine
    else:
        coarse = np.ones(D, bool)
    if coarse.sum() >= minlen:
        tq = np.median(tau[coarse])
        qs = tuple(sorted(set(int(min(max(round(c * tq), 2), 78)) for c in (2, 4, 8, 16)) | {5, 10}))
        parts, _ = level_parts(lpc, om2, coarse, 1, qs, minlen, verbose)
        if parts:
            levels.append((1, parts))
    W = Whittle(levels)
    return W.fit(verbose=verbose)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-dir', required=True)
    ap.add_argument('--output', required=True)
    ap.add_argument('--verbose', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    H = 0.3
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            P = load_prices(a.data_dir)
            H, _ = estimate_from_prices(P, verbose=a.verbose)
        if not np.isfinite(H):
            H = 0.3
        H = float(np.clip(H, 0.01, 0.99))
    except Exception as e:
        print('estimation failed:', repr(e), file=sys.stderr)
    with open(a.output, 'w') as f:
        json.dump({'hurst': H}, f)
    if a.verbose:
        print(f'H={H:.4f} time={time.time()-t0:.1f}s')

if __name__ == '__main__':
    main()
