"""Latent-infection stochastic EM for the unflagged travel design (independent of the Whittle estimator): the v0
prototype `proto2/streamA/ref_sem.py` (every detected case may be an importation or an offspring; undetected
infections imputed by block Metropolis-Hastings; concave M-step) with the importation background mu_i V(t) L(t):
V the published travel volume, L a hidden level on a log grid (HMM mixing a local AR(1) step and a jump to a fresh
value; no form assumed) driven by the imputed importations with per-day expectation proportional to V.

usage: python sem_v.py --data-dir D --output F [--iters 200 --avg 100 --rho0 0.5 --seed 0]
"""
import argparse
import json
import os
import sys
import time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np
import pandas as pd

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "proto2", "streamA"))
import ref_sem as S  # noqa: E402


def forward_v(counts, mv, P, w):
    lev = np.exp(S.LOGG)
    mm = mv[:, None] * lev[None, :]
    logem = counts[:, None] * np.log(mm) - mm
    nd = len(counts)
    alpha = np.zeros((nd, S.QG))
    ll = 0.0
    a = w.copy()
    for d in range(nd):
        if d > 0:
            a = alpha[d - 1] @ P
        e = logem[d] - logem[d].max()
        a = a * np.exp(e)
        s = a.sum()
        ll += np.log(s) + logem[d].max()
        alpha[d] = a / s
    return ll, alpha


def fit_level_v(counts, mv):
    best = None
    for pj in (0.005, 0.03, 0.1, 0.25):          # jump rates per day: regimes lasting months down to days
        for phi in (0.6, 0.9, 0.99):
            for sig in (0.05, 0.15, 0.35):
                P, w = S.trans_matrix(pj, phi, sig, 0.0, 0.7)
                ll, _ = forward_v(counts, mv, P, w)
                if best is None or ll > best[0]:
                    best = (ll, P, w, (pj, phi, sig))
    return best


def ffbs_v(counts, mv, P, w, rng):
    _, alpha = forward_v(counts, mv, P, w)
    nd = len(counts)
    z = np.zeros(nd, np.int64)
    p = alpha[-1]
    z[-1] = rng.choice(S.QG, p=p / p.sum())
    for d in range(nd - 2, -1, -1):
        p = alpha[d] * P[:, z[d + 1]]
        z[d] = rng.choice(S.QG, p=p / p.sum())
    return np.exp(S.LOGG[z])


def run(td, cd, V, T, pi0, pi1, iters=200, avg=100, seed=0, rho0=0.5, pre=20, log=None):
    K, BW, CAP = S.K, S.BW, S.CAP
    rng = np.random.default_rng(seed)
    np.random.seed(seed)
    pt = pi1 + (1 - pi1) * pi0
    Dm = np.array([[1 - pi0, 1 - pt], [pi0, pt]])
    nbk = int(np.ceil(T / BW))
    nd = int(np.ceil(T))
    V = V[:nd] / V[:nd].mean()
    dstart = np.searchsorted(td, np.arange(nbk + 1) * BW).astype(np.int64)
    dstart[-1] = len(td)
    lt = np.zeros((nbk, CAP))
    lc = np.zeros((nbk, CAP), np.int64)
    ln = np.zeros(nbk, np.int64)
    lam_d = np.zeros(len(td))
    lam_l = np.zeros((nbk, CAP))
    A0, _ = S.naive_start(td, cd, T, pi0)
    A = A0 * rho0 / max(abs(np.linalg.eigvals(A0)))
    rate = np.array([(cd == i).sum() for i in range(K)]) / T
    mu = np.maximum(rate / pi0 * (1 - rho0), 1e-3)
    L = np.ones(nd)
    Ld = V * L
    N = np.zeros((K, K))
    E = np.zeros(K)
    imm = np.zeros((K, nd))
    acc_A = np.zeros((K, K))
    nacc = 0
    lvl = None
    t0 = time.time()
    S.recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for _ in range(pre):
        S.sweep_latent(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
    for it in range(iters):
        S.recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        acc = S.sweep_latent(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        ntot = len(td) + int(ln.sum())
        Fe = np.zeros((ntot, K))
        bgw = np.zeros(ntot)
        cc = np.zeros(ntot, np.int64)
        Ex = np.zeros(K)
        ne = S.features(T, td, cd, dstart, lt, lc, ln, Dm, Ld, pi0, Fe, bgw, cc, Ex)
        A = A.copy()
        mu = mu.copy()
        S.mstep(ne, Fe, bgw, cc, Ex, Ld.sum(), A, mu, S.MSTEP_INNER)
        S.recompute(td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l)
        S.branch_counts(T, td, cd, dstart, lt, lc, ln, A, Dm, mu, Ld, pi0, lam_d, lam_l, N, E, imm)
        cnt = imm.sum(0)
        mv = V * cnt.sum() / max(Ld.sum(), 1e-9)
        if it % 10 == 0 or lvl is None:
            lvl = fit_level_v(cnt, mv)
        L = ffbs_v(cnt, mv, lvl[1], lvl[2], rng)
        mu = mu * L.mean()
        L = L / L.mean()
        Ld = V * L
        rho = max(abs(np.linalg.eigvals(A)))
        if it >= iters - avg:
            acc_A += A
            nacc += 1
        if log and (it % 20 == 0 or it == iters - 1):
            print(f"  it {it:4d} rho {rho:.4f} latent {ln.sum()} acc {acc}/{nbk} lvl {lvl[3]} {time.time() - t0:.0f}s",
                  file=log, flush=True)
    Ahat = acc_A / nacc
    return float(max(abs(np.linalg.eigvals(Ahat))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--avg", type=int, default=100)
    ap.add_argument("--rho0", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    c = pd.read_csv(f"{a.data_dir}/cases.csv")
    V = pd.read_csv(f"{a.data_dir}/travel.csv")["volume"].to_numpy(float)
    s = json.load(open(f"{a.data_dir}/surveillance.json"))
    o = np.argsort(c.onset.to_numpy(float), kind="stable")
    td = c.onset.to_numpy(float)[o]
    cd = c.age_group.to_numpy(np.int64)[o]
    rho = run(td, cd, V, float(s["days"]), float(s["pi_symptom"]), float(s["pi_trace"]), a.iters, a.avg, a.seed, a.rho0,
              log=sys.stderr)
    json.dump({"reproduction_number": rho}, open(a.output, "w"))


if __name__ == "__main__":
    main()
