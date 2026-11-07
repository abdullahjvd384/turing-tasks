"""Probe: merged start log of K identical compressors.

Each machine: start -> anti-short-cycle timer tau (wall clock) -> excess X ~ Gamma(a, scale) in operational time
int m(s) ds, m = shared exogenous load (regime jumps x diurnal shape) -> next start. Only the merged sorted log is seen.
"""
import numpy as np
from numba import njit
from scipy.special import gammaincc, gammaln

DAY = 86400.0
DT = 10.0


def load_path(rng, days, dwell, lsd, diurnal):
    n = int(days * DAY / DT)
    m = np.empty(n)
    i = 0
    while i < n:
        k = max(1, int(rng.exponential(dwell) / DT))
        m[i:i + k] = np.exp(lsd * rng.normal() - 0.5 * lsd * lsd)
        i += k
    t = (np.arange(n) + 0.5) * DT
    m *= 1 + diurnal * np.sin(2 * np.pi * t / DAY)
    return m


def start_rate(m, duty):
    """Thermostat hysteresis: start rate proportional to x (1 - x) at duty x = duty * m, below 50 % duty."""
    x = duty * m
    if x.max() >= 0.5:
        m = np.minimum(m, 0.4999 / duty)
        x = duty * m
    return m * (1 - x) / (1 - duty)


def simulate(spec, seed):
    rng = np.random.default_rng(seed)
    m = load_path(rng, spec["days"], spec["dwell"], spec["lsd"], spec["diurnal"])
    if spec.get("duty"):
        m = start_rate(m, spec["duty"])
    O = np.r_[0.0, np.cumsum(m) * DT]
    T = np.arange(len(O)) * DT
    out = []
    for j in range(spec["K"]):
        t = -rng.uniform(0, 3600.0)
        ts = []
        while True:
            tw = t + spec["tau"]
            o0 = np.interp(max(tw, 0.0), T, O)
            x = rng.gamma(spec["a"], spec["scale"])
            o1 = o0 + x
            if o1 >= O[-1]:
                break
            t = float(np.interp(o1, O, T))
            if t < max(tw, 0.0):
                t = max(tw, 0.0)
            ts.append(t)
        out.append(np.asarray(ts))
    lab = np.concatenate([np.full(len(v), j) for j, v in enumerate(out)])
    all_t = np.concatenate(out)
    o = np.argsort(all_t)
    return dict(t=np.round(all_t[o]), lab=lab[o], m=m, T=spec["days"] * DAY)


def tables(a, scale, nage=6000):
    """log survival and hazard of the excess on an operational-age grid."""
    amax = max(a * scale * 8, 1.0)
    grid = np.linspace(0, amax, nage)
    lS = np.log(np.maximum(gammaincc(a, grid / scale), 1e-300))
    with np.errstate(divide="ignore", invalid="ignore"):
        lf = (a - 1) * np.log(np.maximum(grid, 1e-12) / scale) - grid / scale - gammaln(a) - np.log(scale)
    hz = np.exp(lf - lS)
    hz[0] = hz[1]
    hz = np.minimum(hz, np.nanmax(hz[: nage // 2]) * 2)
    return lS, hz, amax / (nage - 1)


@njit(cache=False)
def pf_loglik(ts, T_end, K, tau, lS, hz, da, dwell, lsd, P, seed):
    """Bootstrap particle filter: state = load level, per machine timer end and operational age."""
    np.random.seed(seed)
    nage = len(lS)
    ages = np.zeros((P, K))
    ready = np.zeros((P, K))   # wall-clock time the timer ends
    logm = np.zeros(P)
    for p in range(P):
        logm[p] = lsd * np.random.normal() - 0.5 * lsd * lsd
        for j in range(K):
            ages[p, j] = np.random.random() * da * nage * 0.2
            ready[p, j] = -np.random.random() * tau
    w = np.zeros(P)
    ll = 0.0
    t_prev = 0.0
    N = len(ts)
    idx = np.zeros(P, np.int64)
    new_ages = np.zeros((P, K)); new_ready = np.zeros((P, K)); new_logm = np.zeros(P)
    pj = np.zeros(1)
    swit = 1.0 / dwell
    for e in range(N):
        t = ts[e]
        for p in range(P):
            lw = 0.0
            tc = t_prev
            lm = logm[p]
            # regime changes between events
            while True:
                gap = np.random.exponential(1.0 / swit)
                t2 = min(tc + gap, t)
                mv = np.exp(lm)
                for j in range(K):
                    st = max(tc, ready[p, j])
                    if t2 > st:
                        a0 = ages[p, j]
                        a1 = a0 + mv * (t2 - st)
                        i0 = min(int(a0 / da), nage - 1); i1 = min(int(a1 / da), nage - 1)
                        lw += lS[i1] - lS[i0]
                        ages[p, j] = a1
                tc = t2
                if tc >= t:
                    break
                lm = lsd * np.random.normal() - 0.5 * lsd * lsd
            logm[p] = lm
            mv = np.exp(lm)
            tot = 0.0
            for j in range(K):
                if ready[p, j] <= t:
                    tot += hz[min(int(ages[p, j] / da), nage - 1)]
            if tot <= 0.0:
                w[p] = -1e300
                continue
            lw += np.log(mv * tot)
            w[p] = lw
            # choose firing machine
            u = np.random.random() * tot
            c = 0.0
            ch = -1
            for j in range(K):
                if ready[p, j] <= t:
                    c += hz[min(int(ages[p, j] / da), nage - 1)]
                    ch = j
                    if c >= u:
                        break
            ages[p, ch] = 0.0
            ready[p, ch] = t + tau
        mx = w.max()
        if mx < -1e200:
            return -1e18
        s = 0.0
        for p in range(P):
            w[p] = np.exp(w[p] - mx) if w[p] > -1e200 else 0.0
            s += w[p]
        ll += mx + np.log(s / P)
        # systematic resampling
        u0 = np.random.random() / P
        cum = 0.0
        q = 0
        for p in range(P):
            cum += w[p] / s
            while q < P and u0 + q / P <= cum:
                idx[q] = p
                q += 1
        while q < P:
            idx[q] = P - 1
            q += 1
        for p in range(P):
            i = idx[p]
            new_logm[p] = logm[i]
            for j in range(K):
                new_ages[p, j] = ages[i, j]; new_ready[p, j] = ready[i, j]
        ages, new_ages = new_ages, ages
        ready, new_ready = new_ready, ready
        logm, new_logm = new_logm, logm
        t_prev = t
    return ll


def observe(d, spec, seed):
    """Meter: each start is detected with probability det; spurious starts of other equipment at rate nu."""
    rng = np.random.default_rng(seed + 7919)
    t = d["t"]
    keep = rng.uniform(size=len(t)) < spec["det"]
    ns = rng.poisson(spec["nu"] * d["T"])
    sp = np.round(rng.uniform(0, d["T"], ns))
    obs = np.sort(np.r_[t[keep], sp])
    return obs


@njit(cache=False)
def pf_meter(ts, T_end, K, tau, lS, hz, da, dwell, lsd, det, nu, P, seed, D):
    np.random.seed(seed)
    nD = len(D); Ds = 86400.0 / nD
    nage = len(lS)
    ages = np.zeros((P, K)); ready = np.zeros((P, K)); logm = np.zeros(P)
    for p in range(P):
        logm[p] = lsd * np.random.normal() - 0.5 * lsd * lsd
        for j in range(K):
            ages[p, j] = np.random.random() * da * nage * 0.2
            ready[p, j] = -np.random.random() * tau
    w = np.zeros(P); ll = 0.0; t_prev = 0.0
    idx = np.zeros(P, np.int64)
    new_ages = np.zeros((P, K)); new_ready = np.zeros((P, K)); new_logm = np.zeros(P)
    for e in range(len(ts)):
        t = ts[e]
        for p in range(P):
            lw = -nu * (t - t_prev)
            tc = t_prev; lm = logm[p]
            while True:
                t2 = min(tc + np.random.exponential(dwell), t)
                mv = np.exp(lm) * D[int(tc / Ds) % nD]
                for j in range(K):
                    st = max(tc, ready[p, j])
                    # competing risks: recorded starts at hazard det*hz, unrecorded at (1-det)*hz; an unrecorded
                    # start is drawn exactly by inverting its survival, and only the age actually lived is charged
                    while t2 > st:
                        a0 = ages[p, j]; a1 = a0 + mv * (t2 - st)
                        l0 = lS[min(int(a0 / da), nage - 1)]; l1 = lS[min(int(a1 / da), nage - 1)]
                        target = l0 + np.log(np.random.random()) / (1.0 - det)
                        if target <= l1:          # no unrecorded start in this step
                            lw += det * (l1 - l0)
                            ages[p, j] = a1
                            break
                        lo = min(int(a0 / da), nage - 1); hi = min(int(a1 / da), nage - 1)
                        while hi - lo > 1:        # lS decreases with age
                            mid = (lo + hi) // 2
                            if lS[mid] > target:
                                lo = mid
                            else:
                                hi = mid
                        astar = max(hi * da, a0)
                        lw += det * (lS[hi] - l0)
                        fire = st + (astar - a0) / mv
                        ready[p, j] = fire + tau
                        ages[p, j] = 0.0
                        st = ready[p, j]
                tc = t2
                if tc >= t:
                    break
                lm = lsd * np.random.normal() - 0.5 * lsd * lsd
            logm[p] = lm
            mv = np.exp(lm) * D[int(t / Ds) % nD]
            tot = 0.0
            for j in range(K):
                if ready[p, j] <= t:
                    tot += hz[min(int(ages[p, j] / da), nage - 1)]
            mach = mv * det * tot
            lam = nu + mach
            lw += np.log(lam)
            w[p] = lw
            if np.random.random() * lam < mach:
                u = np.random.random() * tot; c = 0.0; ch = -1
                for j in range(K):
                    if ready[p, j] <= t:
                        c += hz[min(int(ages[p, j] / da), nage - 1)]; ch = j
                        if c >= u:
                            break
                ages[p, ch] = 0.0; ready[p, ch] = t + tau
        mx = w.max(); s = 0.0
        for p in range(P):
            w[p] = np.exp(w[p] - mx); s += w[p]
        ll += mx + np.log(s / P)
        u0 = np.random.random() / P; cum = 0.0; q = 0
        for p in range(P):
            cum += w[p] / s
            while q < P and u0 + q / P <= cum:
                idx[q] = p; q += 1
        while q < P:
            idx[q] = P - 1; q += 1
        for p in range(P):
            i = idx[p]; new_logm[p] = logm[i]
            for j in range(K):
                new_ages[p, j] = ages[i, j]; new_ready[p, j] = ready[i, j]
        ages, new_ages = new_ages, ages
        ready, new_ready = new_ready, ready
        logm, new_logm = new_logm, logm
        t_prev = t
    return ll
