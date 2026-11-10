"""Text plots of the synthetic call records (task 393445), for the README (the upload holds no images).

1. Calls per clock hour, summed over the 30 days, per species (the daylight profile of the spontaneous calls).
2. The latency signature of the crux, read from the calls alone: for every call, the number of calls (any species)
   in the next 60 s and the lag to the first call later than 0.5 s. Calls that are followed by many calls are, on
   average, more salient, and with beta > 0 their followers come sooner. The same statistic on a Poisson process with
   the record's hourly rates (no replies) is shown for comparison.

usage: python synthetic_plots.py DATA_DIR [DATA_DIR ...]      (stdlib + numpy)
"""
import sys
from pathlib import Path

import numpy as np


def load(d):
    rows = Path(d, "calls.csv").read_text().splitlines()[1:]
    t = np.array([float(r.split(",")[0]) for r in rows])
    sp = np.array([int(r.split(",")[1]) for r in rows])
    return t, sp


def bar(x, scale, width=50, ch="#"):
    n = int(round(x / scale * width))
    return ch * min(n, width)


def hourly(t, sp):
    h = ((t % 86400) // 3600).astype(int)
    cnt = np.array([np.bincount(h[sp == i], minlength=24) for i in range(3)])
    top = cnt.sum(0).max()
    out = ["hour | species 0  1  2 (calls in 30 days)"]
    for k in range(24):
        out.append(f"{k:02d}h  | {cnt[0, k]:5d} {cnt[1, k]:5d} {cnt[2, k]:5d} |{bar(cnt[:, k].sum(), top)}")
    return out


def follow_stats(t):
    """For each call: number of calls in (t, t + 60] and lag to the first call after t + 0.5 s."""
    hi = np.searchsorted(t, t + 60.0, side="right")
    idx = np.arange(len(t))
    nfol = hi - idx - 1
    first = np.searchsorted(t, t + 0.5, side="right")
    ok = first < len(t)
    lag = np.full(len(t), np.nan)
    lag[ok] = t[first[ok]] - t[ok]
    return nfol, lag


def poisson_like(t, rng):
    """Poisson process with the record's hourly-of-day rates (no clustering)."""
    h = ((t % 86400) // 3600).astype(int)
    rate = np.bincount(h, minlength=24) / (30 * 3600.0)
    out = []
    for day in range(30):
        for k in range(24):
            n = rng.poisson(rate[k] * 3600.0)
            out.append(day * 86400 + k * 3600 + np.sort(rng.uniform(0, 3600, n)))
    return np.sort(np.concatenate(out))


def latency_signature(t):
    nfol, lag = follow_stats(t)
    out = []
    for lo, hi_, lab in ((1, 1, "1"), (2, 2, "2"), (3, 4, "3-4"), (5, 10 ** 9, ">=5")):
        m = (nfol >= lo) & (nfol <= hi_) & np.isfinite(lag)
        med = float(np.median(lag[m])) if m.any() else float("nan")
        out.append((lab, int(m.sum()), med))
    return out


def main(dirs):
    rng = np.random.default_rng(1)
    for d in dirs:
        t, sp = load(d)
        print(f"== {Path(d).name}: {len(t)} calls")
        print("\n".join(hourly(t, sp)))
        print()
        print("calls in the next 60 s | n calls | median lag to the first call after 0.5 s (observed / Poisson)")
        obs = latency_signature(t)
        poi = latency_signature(poisson_like(t, rng))
        for (lab, n, med), (_, _, pm) in zip(obs, poi):
            print(f"  {lab:>4s}                  | {n:6d}  | {med:6.2f} s |{bar(med, 30.0, 40)}")
            print(f"  {'':>4s}                  |         | {pm:6.2f} s |{bar(pm, 30.0, 40, '.')}")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
