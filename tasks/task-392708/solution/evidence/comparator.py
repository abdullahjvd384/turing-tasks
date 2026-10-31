"""Structurally independent comparator for storage-selected-cascades (control `independent`; README, Verification).

The activity level is modelled as a FINITE-STATE Markov-modulated Poisson process: 12 free level values and a FREE
12 x 12 transition matrix per 60-s step per species, estimated by Baum-Welch (weak Dirichlet prior on every row) from
the exogenous calls of the completed record, with the stated persistence bound imposed (probability of leaving a
state within one step at most 60 / 1200); one level path drawn from its posterior each sweep drives the labels and
the imputation of the overwritten segments. This is a different model class and numerics from the reference,
whose level lives on a fixed 41-point log grid with a parametric keep-or-redraw transition (forward filtering /
backward sampling). baum_welch is #393534's comparator's (the author's own task), copied unchanged. The
constrained Metropolis-Hastings augmentation of the overwritten segments, the label sweep and the M-steps are the
reference's (solution/estimate.py, read and patched below), so the comparison isolates the level model; nomh_variant.py
is the alternative for the treatment of the overwritten segments. 300 sweeps, seed 1 (the reference uses seed 0).

usage: python comparator.py --data-dir DIR --output FILE.json
"""
import argparse
import json
import os
import types
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from numba import njit

KS = 12
LEAVE_MAX = 60.0 / 1200.0     # one 60-s step of the stated correlation bound
HERE = Path(__file__).resolve().parent


@njit(cache=False)
def baum_welch(cnt, expo, Lk, P, pi0, u):
    """One Baum-Welch pass for one species: counts cnt[t] ~ Poisson(L_state * expo[t]).
    Returns one level path drawn from the posterior (backward sampling with uniforms u), new Lk, P, pi0
    and the log-likelihood."""
    T = cnt.shape[0]; K = Lk.shape[0]
    al = np.zeros((T, K)); be = np.zeros((T, K)); em = np.zeros((T, K)); sc = np.zeros(T)
    for t in range(T):
        mx = -1e300
        for k in range(K):
            v = cnt[t] * np.log(Lk[k]) - Lk[k] * expo[t]
            em[t, k] = v
            if v > mx:
                mx = v
        for k in range(K):
            em[t, k] = np.exp(em[t, k] - mx)
        sc[t] = mx
    ll = 0.0
    tot = 0.0
    for k in range(K):
        al[0, k] = pi0[k] * em[0, k]; tot += al[0, k]
    for k in range(K):
        al[0, k] /= tot
    ll += np.log(tot) + sc[0]
    for t in range(1, T):
        tot = 0.0
        for k in range(K):
            v = 0.0
            for j in range(K):
                v += al[t - 1, j] * P[j, k]
            al[t, k] = v * em[t, k]; tot += al[t, k]
        for k in range(K):
            al[t, k] /= tot
        ll += np.log(tot) + sc[t]
    for k in range(K):
        be[T - 1, k] = 1.0
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for j in range(K):
            v = 0.0
            for k in range(K):
                v += P[j, k] * em[t + 1, k] * be[t + 1, k]
            be[t, j] = v; tot += v
        for j in range(K):
            be[t, j] /= tot
        z = 0.0
        for j in range(K):
            for k in range(K):
                z += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k]
        for j in range(K):
            for k in range(K):
                xi[j, k] += al[t, j] * P[j, k] * em[t + 1, k] * be[t + 1, k] / z
    num = np.zeros(K); den = np.zeros(K); g0 = np.zeros(K)
    for t in range(T):
        tot = 0.0
        for k in range(K):
            tot += al[t, k] * be[t, k]
        for k in range(K):
            g = al[t, k] * be[t, k] / tot
            num[k] += g * cnt[t]; den[k] += g * expo[t]
            if t == 0:
                g0[k] = g
    # backward sampling of one path from the filtered probabilities
    EL = np.zeros(T)
    acc = 0.0; cur = K - 1
    for k in range(K):
        acc += al[T - 1, k]
        if u[T - 1] <= acc:
            cur = k; break
    EL[T - 1] = Lk[cur]
    w = np.zeros(K)
    for t in range(T - 2, -1, -1):
        tot = 0.0
        for k in range(K):
            w[k] = al[t, k] * P[k, cur]; tot += w[k]
        x = u[t] * tot; acc = 0.0; nk = K - 1
        for k in range(K):
            acc += w[k]
            if x <= acc:
                nk = k; break
        cur = nk
        EL[t] = Lk[cur]
    Lnew = np.empty(K)
    for k in range(K):
        Lnew[k] = (num[k] + 0.05) / (den[k] + 0.05 / Lk[k])
    Pn = np.empty((K, K))
    for j in range(K):
        s = 0.0
        for k in range(K):
            Pn[j, k] = xi[j, k] + 0.1
            s += Pn[j, k]
        for k in range(K):
            Pn[j, k] /= s
        # the stated bound corr(L(t), L(t + u)) >= 1 - u / 1200 caps the probability of leaving a state
        # within one step at DT / 1200 (a chain that leaves faster decorrelates faster than the bound)
        off = 1.0 - Pn[j, j]
        if off > LEAVE_MAX:
            for k in range(K):
                if k != j:
                    Pn[j, k] *= LEAVE_MAX / off
            Pn[j, j] = 1.0 - LEAVE_MAX
    return EL, Lnew, Pn, g0 * 0.9 + 0.1 / K, ll




def mmpp_step(MM, c, step, isbg, phi, sbin, nsteps, Lflat, rng):
    """Baum-Welch update and one sampled path per species; the path is written into Lflat (index i * nsteps + t)."""
    for i in range(3):
        cnt = np.bincount(step[isbg & (c == i)], minlength=nsteps).astype(float)
        expo = phi[i, sbin] * 60.0
        EL, MM["L"][i], MM["P"][i], MM["pi0"][i], _ = baum_welch(cnt, expo, MM["L"][i], MM["P"][i], MM["pi0"][i],
                                                                  rng.uniform(size=nsteps))
        Lflat[i * nsteps:(i + 1) * nsteps] = EL
    return 0.0, 1e-6, 1.0


def build():
    src = (HERE.parent / "estimate.py").read_text(encoding="utf-8")
    rep = [
        ("    Lidx = np.full((D, nsteps), Q // 2, np.int64)\n",
         "    Lidx = np.full((D, nsteps), Q // 2, np.int64)\n"
         "    Lq = np.ones(D * nsteps); Lidx = (np.arange(D)[:, None] * nsteps + np.arange(nsteps)[None, :]).astype(np.int64)\n"
         "    MM = dict(L=[np.exp(np.linspace(-1.5, 1.5, KS)) for _ in range(D)],\n"
         "              P=[np.full((KS, KS), 0.02 / (KS - 1)) + np.eye(KS) * (0.98 - 0.02 / (KS - 1)) for _ in range(D)],\n"
         "              pi0=[np.full(KS, 1.0 / KS) for _ in range(D)])\n"),
        ("        jumps, ss2, ndraw = ffbs(c, step, lab == 0, phi, sbin, obs_ff, nsteps, Lq, pri, p,\n",
         "        jumps, ss2, ndraw = mmpp_step(MM, c, step, lab == 0, phi, sbin, nsteps, Lq, rng)\n"
         "        _unused = (c, step, lab == 0, phi, sbin, obs_ff, nsteps, Lq, pri, p,\n"),
        ("def fit(data_dir, sweeps=SWEEPS, seed=0, a0=0.1):", "def fit(data_dir, sweeps=SWEEPS, seed=1, a0=0.1):"),
    ]
    for a, b in rep:
        assert src.count(a) == 1, a
        src = src.replace(a, b)
    mod = types.ModuleType("comparator_core")
    mod.__dict__.update(KS=KS, mmpp_step=mmpp_step)
    exec(compile(src, "comparator_core", "exec"), mod.__dict__)
    return mod


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    with open(a.output, "w") as fh:
        json.dump(build().estimate(a.data_dir), fh, indent=1)
