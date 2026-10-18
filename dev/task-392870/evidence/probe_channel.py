"""Probe for the v2 hardening of #392870: ticket delays that depend on the reporting channel.

A device whose malware activates on or before its disconnect day is flagged by the venue's network
monitoring (channel S); one that activates after leaving is reported by its owner (channel O). The two
channels have their own delay pmfs on 0..14 days. Correct export probability of an infection at time e
for a device with disconnect day b:
    sum_o [F(o + 1 - e) - F(o - e)] P_{c(o)}(K <= T - o),   c(o) = S if o <= b else O
(the channel of every HYPOTHETICAL activation day, not the device's observed one).

Variants of the reference (same fit, only the export probability changes):
  channel  the formula above (per-channel reverse-hazard pmfs)
  pooled   one pmf from all devices (the v1 reference)
  own      each device's own observed channel pmf for every hypothetical activation day
  acttrunc no ticket rule at all (activation <= T)

usage: python probe_channel.py <spec> <soc_pmf> <owner_pmf> [seed] [variants]
"""
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "provenance"))
import generate_data as GD  # noqa: E402


def load_ref(path=ROOT / "tasks/task-392870/solution/estimate.py"):
    spec = importlib.util.spec_from_file_location("ref_probe", path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def simulate(spec, seed, pS, pO):
    """GD.simulate with channel-dependent ticket delays (same random stream otherwise)."""
    pS = np.asarray(pS, float) / np.sum(pS)
    pO = np.asarray(pO, float) / np.sum(pO)
    orig = GD.simulate
    rng_choice = np.random.Generator.choice

    # re-implement the delay draw: patch by wrapping simulate's final step
    s = dict(spec)
    s["delay_probs"] = [1.0] + [0.0] * GD.MAX_DELAY        # draw K = 0, then add channel delays
    s["T"] = spec["T"] + GD.MAX_DELAY                     # keep everything up to T + 14, cut below
    s["n"] = int(spec["n"] * 2.0)
    a, b, act, _ = orig(s, seed)
    rng = np.random.default_rng(seed + 77)
    k = np.where(act <= b, rng.choice(15, size=len(act), p=pS), rng.choice(15, size=len(act), p=pO))
    tick = act + k
    keep = tick <= spec["T"]
    sel = np.flatnonzero(keep)                           # orig() sorts by activation: subsample at random
    sel = np.sort(rng.permutation(sel)[:spec["n"]])
    a, b, act, tick = a[sel], b[sel], act[sel], tick[sel]
    return a, b, act, tick


def cdf_rows(p):
    c = np.cumsum(p)
    return lambda m: c[np.minimum(m, len(c) - 1)]


def channel_pmfs(R, act, tick, T, b):
    on = act <= b
    return R.delay_pmf(act[on], tick[on], T), R.delay_pmf(act[~on], tick[~on], T)


def run(R, a, b, act, tick, T, TB, variant):
    if variant == "orig":
        return R.fit(R.TicketList(a, b, act, T, R.delay_pmf(act, tick, T)), TB)
    if variant == "acttrunc":
        d = R.TicketList(a, b, act, T, np.array([1.0]))
        d.key = np.zeros(len(d.cnt), int)
        d.C = None
    else:
        d = R.TicketList(a, b, act, T, R.delay_pmf(act, tick, T))
        # rows of TicketList are unique (a, b, o); recover them
        rows = np.unique(np.stack([a, b, act], axis=1), axis=0)
        o_r, b_r = rows[:, 2], rows[:, 1]
        o = np.arange(T + 1)
        if variant == "pooled":
            cP = cdf_rows(R.delay_pmf(act, tick, T))
            C = cP(T - o)[None, :]
            key = np.zeros(len(rows), int)
        else:
            pS, pO = channel_pmfs(R, act, tick, T, b)
            cS, cO = cdf_rows(pS), cdf_rows(pO)
            if variant == "own":
                C = np.stack([cS(T - o), cO(T - o)])
                key = (o_r > b_r).astype(int)
            elif variant == "channel":
                bb = np.arange(TB + 1)[:, None]
                C = np.where(o[None, :] <= bb, cS(T - o)[None, :], cO(T - o)[None, :])
                key = b_r
            else:
                raise ValueError(variant)
        d.C, d.key = C, key
    M, G = R.M, d.G
    o = np.arange(T + 1)[:, None]
    g = np.arange(G)[None, :]
    iA = M * (o + 1) - 1 - g
    iB = M * o - 1 - g
    iA = np.where(iA >= 0, iA, G)
    iB = np.where(iB >= 0, iB, G)
    if d.C is not None:
        cell_key = np.where(d.mask, d.key[:, None] * G + d.g, 0)

    def neg_loglik(dd, h, Fv, theta, pos):
        Fe = np.append(Fv, 0.0)
        kap = np.exp(np.tensordot(theta, pos, axes=1)) if len(theta) else 1.0
        hc = np.where(dd.mask, h[dd.g], 0.0) * kap
        fO = np.where(dd.mask, Fe[dd.jA] - Fe[dd.jB], 0.0)
        if dd.C is None:
            FT = np.where(dd.mask, Fe[dd.jT], 0.0)
        else:
            Q = dd.C @ (Fe[iA] - Fe[iB])                       # (keys, G) export probability
            FT = np.where(dd.mask, Q.ravel()[cell_key], 0.0)
        num = np.maximum(np.sum(hc * fO, axis=1), 1e-300)
        den = np.maximum(np.sum(hc * FT, axis=1), 1e-300)
        nll = np.sum(dd.cnt * (np.log(den) - np.log(num)))
        wn, wd = (dd.cnt / num)[:, None], (dd.cnt / den)[:, None]
        dhc = wd * FT - wn * fO
        dh = np.bincount(dd.g.ravel(), weights=(dhc * kap).ravel(), minlength=G)
        dth = np.tensordot(pos, dhc * hc, axes=([1, 2], [0, 1])) if len(theta) else np.zeros(0)
        qn, qd = (wn * hc).ravel(), (wd * hc)
        dF = (-np.bincount(dd.jA.ravel(), weights=qn, minlength=G + 1)
              + np.bincount(dd.jB.ravel(), weights=qn, minlength=G + 1))
        if dd.C is None:
            dF += np.bincount(dd.jT.ravel(), weights=qd.ravel(), minlength=G + 1)
        else:
            dQ = np.bincount(cell_key[dd.mask], weights=qd[dd.mask], minlength=dd.C.shape[0] * G)
            dD = dd.C.T @ dQ.reshape(dd.C.shape[0], G)
            dF += (np.bincount(iA.ravel(), weights=dD.ravel(), minlength=G + 1)
                   - np.bincount(iB.ravel(), weights=dD.ravel(), minlength=G + 1))
        return nll, dh, dF[:G], dth

    R.neg_loglik = neg_loglik
    return R.fit(d, TB)


SHAPES = {k: getattr(GD, k) for k in ("FAST", "SLOW", "WEEKLY", "FLAT10", "LATE", "MIXED")}
SHAPES["VLATE"] = [0.02] * 4 + [np.exp(-0.5 * ((k - 10) / 2.0) ** 2) for k in range(4, 15)]   # owners: mode 10 d
SHAPES["OLATE"] = [0.03] * 3 + [np.exp(-0.5 * ((k - 8) / 2.5) ** 2) for k in range(3, 15)]   # owners: mode 8 d

if __name__ == "__main__":
    name, s_name, o_name = sys.argv[1:4]
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 777
    variants = sys.argv[5].split(",") if len(sys.argv) > 5 else ["channel", "pooled", "own", "acttrunc"]
    spec = GD.SPECS[name]
    a, b, act, tick = simulate(spec, seed, SHAPES[s_name], SHAPES[o_name])
    tr = GD.truth(spec)
    on = np.mean(act <= b)
    print(f"{name} S={s_name} O={o_name} n={len(act)} share_S={on:.2f} truth {tr}", flush=True)
    for v in variants:
        R = load_ref()
        t0 = time.time()
        med, q = run(R, a, b, act, tick, spec["T"], spec["TB"], v)
        print(f"  {v:9s} {med - tr['median']:+.3f} / {q - tr['q95']:+.3f}  ({time.time() - t0:.0f}s, BIC {R.selected})",
              flush=True)
