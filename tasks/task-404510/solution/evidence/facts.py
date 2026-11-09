"""Facts behind every stated range of #404510's instruction, per specification (the generator's parameters), plus
measured sizes of the generator's idealisations on realisations (seed offset given on the command line).

usage: python facts.py <generate_data.py dir> [seed_offset ...]
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(sys.argv[1]))
import generate_data as g  # noqa: E402

OFFS = [int(x) for x in sys.argv[2:]] or [0]


def shape_acf(lev, u):
    """Normalised autocorrelation of the level at lag u (Poisson transients with independent amplitudes)."""
    f = lev["form"]
    if f == "pulses":
        return math.exp(-u / lev["theta"])
    if f == "episodes":
        # E[(D - u)+] / E[D] for D ~ gamma(3, D/3)
        k, sc = 3.0, lev["D"] / 3.0
        x = np.linspace(0, lev["D"] * 12, 200001)
        dens = x ** (k - 1) * np.exp(-x / sc) / (math.gamma(k) * sc ** k)
        return float(np.trapz(np.maximum(x - u, 0) * dens, x) / lev["D"])
    W = lev["W"]
    x = np.linspace(0, W, 20001)
    s = 0.5 * (1 - np.cos(2 * np.pi * x / W))
    s2 = 0.5 * (1 - np.cos(2 * np.pi * np.minimum(x + u, W) / W)) * (x + u <= W)
    return float(np.trapz(s * s2, x) / np.trapz(s * s, x))


def level_cv(lev):
    r, b0 = lev["r"], lev["b0"]
    f = lev["form"]
    if f == "pulses":
        return math.sqrt((1 - b0) ** 2 / (r * lev["theta"]))          # E[A^2] = 2 a^2, int s^2 = theta / 2
    sa = lev["sa"]
    if f == "episodes":
        L = lev["D"]
        return math.sqrt((1 - b0) ** 2 * math.exp(sa * sa) / (r * L))
    W = lev["W"]
    return math.sqrt((1 - b0) ** 2 * math.exp(sa * sa) * 1.5 / (r * W))


def stated_ok(spec):
    lev = spec["level"]
    worst = min(shape_acf(lev, u) - (1 - u / g.TAU_MIN) for u in np.linspace(0.01, g.TAU_MIN, 400))
    return worst


def main():
    print("TAU_MIN %.0f days; horizon %.0f days; M %.1f-%.1f" % (g.TAU_MIN, g.TT, g.M0, g.M0 + g.MMAX))
    print("%-10s %-10s %6s %6s %6s %5s %5s %6s %6s %8s %8s %8s %8s %8s %9s" % (
        "set", "level", "corr-m", "cv", "b", "alpha", "n", "c(min)", "p", "delta", "kappa", "M6win(h)", "M7win(d)",
        "trunc%", "GRcap%"))
    for name, s in g.SPECS.items():
        lev = s["level"]
        beta = s["b"] * math.log(10)
        w6 = 10 ** ((4 - s["delta"]) / s["kappa"]) * 24
        w7 = 10 ** ((5 - s["delta"]) / s["kappa"])
        trunc = (1 + g.TT / s["c"]) ** (1 - s["p"]) * 100
        # mean productivity untruncated (M <= 7 removed) relative to truncated
        d = beta - s["alpha"]
        cap = (1.0 / (1 - math.exp(-d * g.MMAX)) * (1 - math.exp(-beta * g.MMAX)) - 1) * 100 if d > 0 else float("inf")
        print("%-10s %-10s %6.3f %6.3f %6.2f %5.2f %5.2f %6.1f %6.2f %8.2f %8.2f %8.1f %8.1f %8.1f %9.1f" % (
            name.split("/")[1], lev["form"], stated_ok(s), level_cv(lev), s["b"], s["alpha"], s["n"],
            s["c"] * 1440, s["p"], s["delta"], s["kappa"], w6, w7, trunc, cap))
    print("corr-m = min over u of corr(u) - (1 - u/TAU_MIN) (must be >= 0); cv = sd/mean of L (must be <= 0.9);")
    print("trunc% = Omori mass beyond the horizon (untruncated law); GRcap% = rise of E[exp(alpha m)] without the M 7 cap")
    for off in OFFS:
        print("\nrealisations, seed offset %d" % off)
        print("%-10s %7s %7s %7s %8s %9s %10s %9s" % ("set", "events", "catalog", "missed", "trig", "miss_all", "outside%",
                                                     "pre-start"))
        for name, s in g.SPECS.items():
            t, m, par, rec = g.simulate(s, s["seed"] + 1000 * off)
            # (a) masking by every earlier event (recorded or not)
            rec_all = mask_all(t, m, s["delta"], s["kappa"])
            # (b) missed events that are not in the cascade of the event that masks them
            outside = outside_share(t, m, par, rec, s["delta"], s["kappa"])
            # (c) events that would be triggered inside the record by a stationary pre-record history: approx.
            #     triggered rate times the expected share of offspring mass beyond the record start
            pre = prestart_deficit(s)
            print("%-10s %7d %7d %7d %8.4f %9d %10.1f %9.0f" % (
                name.split("/")[1], t.size, rec.sum(), (~rec).sum(), np.mean(par >= 0), (~rec_all).sum(), outside, pre))
    print("miss_all: missed count if every earlier event (recorded or not) masks; outside%: share of missed events")
    print("outside the cascade of their masking event; pre-start: expected events of the record that a stationary")
    print("pre-record history would have triggered (absent by the stated 'no event before start')")


def mask_all(t, m, delta, kappa):
    rec = np.ones(t.size, bool)
    act = []
    for k in range(t.size):
        h = -1.0
        keep = []
        for (tl, ml, dl) in act:
            d = t[k] - tl
            if d > dl:
                continue
            keep.append((tl, ml, dl))
            hl = ml if d <= 0 else min(ml, ml - delta - kappa * math.log10(d))
            h = max(h, hl)
        act = keep
        if m[k] < h:
            rec[k] = False
        act.append((t[k], m[k], 10 ** ((m[k] - delta) / kappa)))
    return rec


def outside_share(t, m, par, rec, delta, kappa):
    idx = np.where(rec)[0]
    tR, mR = t[idx], m[idx]
    miss = np.where(~rec)[0]
    out = 0
    for i in miss:
        j = np.searchsorted(tR, t[i]) - 1
        best, bj = -1.0, -1
        while j >= 0 and t[i] - tR[j] < 200:
            d = t[i] - tR[j]
            hl = mR[j] if d <= 0 else min(mR[j], mR[j] - delta - kappa * math.log10(d))
            if hl > best:
                best, bj = hl, idx[j]
            j -= 1
        a = i
        inside = False
        while par[a] >= 0:
            a = par[a]
            if a == bj:
                inside = True
                break
        out += not inside
    return 100.0 * out / max(miss.size, 1)


def prestart_deficit(s):
    beta = s["b"] * math.log(10)
    rate = g.N_TARGET / g.T_END                          # events per day (stationary, approx.)
    c, p = s["c"], s["p"]
    z = 1 - (1 + g.TT / c) ** (1 - p)
    # expected offspring, inside [0, T], of the events in [-TT, 0): rate * n * int_0^TT (1 - G(s)) ds
    x = np.linspace(0, g.TT, 200001)
    G = (1 - (1 + x / c) ** (1 - p)) / z
    return rate * s["n"] * float(np.trapz(1 - G, x)) / (1 - s["n"])


if __name__ == "__main__":
    main()
