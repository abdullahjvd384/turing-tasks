"""Science controls: each is the reference pipeline (solution/estimate.py) with one construction replaced by the
familiar alternative. Same output contract as the deliverable.

usage: python science_controls.py <method> --data-dir <DIR> --output <FILE>
  cumulant4        textbook overcomplete ICA: fourth-order cumulant tensor (15 x 15 flattening), rank by the same
                   projected test against block noise, rank-one extraction, refinement (FOOBI-type)
  cumulant34       the careful moment method: third-order slices C3(e_k) and fourth-order slices C4(e_k, e_l)
                   stacked (block-noise weighted), same rank test / extraction / refinement
  chf_origin_90    characteristic-function Hessians restricted to the small-argument region |phi| >= 0.90
                   (where the CHF reduces to its low-order cumulants), single stage
  chf_origin_75    the same with |phi| >= 0.75
  single_stage     the reference without its second-stage design (lines orthogonal to four estimated columns)
  fixed_threshold  the reference with r = number of singular values above 5% of the largest (no noise calibration)
"""
import os
import sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import estimate as E  # noqa: E402


def _flat4(Y, sym):
    """svec-flattened fourth-order cumulant of the (centred) rows of Y."""
    T = len(Y)
    m2 = Y.T @ Y / T
    XX = sym.vec(Y[:, :, None] * Y[:, None, :])
    M = XX.T @ XX / T
    v = sym.vec(m2)
    # E[svec(xx') svec(xx')'] minus the Gaussian part (three pairings of the second moments)
    d = sym.d
    G = (np.einsum("ij,kl->ijkl", m2, m2) + np.einsum("ik,jl->ijkl", m2, m2) + np.einsum("il,jk->ijkl", m2, m2))
    iu = sym.iu
    Gf = G[iu[0], iu[1]][:, iu[0], iu[1]] * sym.w[:, None] * sym.w[None, :]
    return M - Gf


def _slices34(Y, sym):
    """Rows: svec of C3(e_k) = sum_i kappa3_i a_ik a_i a_i' (5 slices) and of C4(e_k, e_l) (15 slices)."""
    T, d = Y.shape
    XX = sym.vec(Y[:, :, None] * Y[:, None, :])
    m2 = Y.T @ Y / T
    rows = []
    for k in range(d):
        rows.append((XX * Y[:, [k]]).mean(0))                     # third cumulant slice (mean zero)
    F4 = _flat4(Y, sym)
    for k, l in zip(*np.triu_indices(d)):
        e = np.zeros((d, d)); e[k, l] = e[l, k] = 1.0
        c = sym.vec(e) / np.linalg.norm(sym.vec(e))
        rows.append(F4 @ c)
    return np.array(rows)


def _moment_method(X, stat, g):
    Xc = X - X.mean(0)
    sym = E.Sym(X.shape[1])
    M = stat(Xc, sym)
    blocks = np.array_split(np.arange(len(Xc)), E.N_BLOCKS)
    Bs = np.array([stat(Xc[b] - Xc[b].mean(0), sym) for b in blocks])
    B = len(blocks)
    w = 1.0 / np.sqrt(np.mean((Bs - Bs.mean(0)) ** 2, axis=0) / B + 1e-30)   # entrywise noise weights
    Mw = M * w
    noise = [np.tensordot(g.choice([-1.0, 1.0], B), Bs - Bs.mean(0), 1) / B * w for _ in range(E.N_REPS)]
    r, ratios, Vt = E.rank_test(Mw, noise, E.RANK_RATIO)
    r = int(min(max(r, E.R_MIN), E.R_MAX))
    obj, cand = E.rank_one_points(Vt[:r].T, sym, g)
    return E.refine(Mw, E.distinct(obj, cand, r), sym)


def m_cumulant4(X, g):
    return _moment_method(X, _flat4, g)


def m_cumulant34(X, g):
    return _moment_method(X, _slices34, g)


def _chf_region(X, g, lo):
    Xc = X - X.mean(0)
    sym = E.Sym(X.shape[1])
    U = E.choose_points(Xc, E.N_POINTS, g, lo=lo, hi=0.98)
    M, noise = E.stage(Xc, U, sym, g)
    A, _ = E.extract(M, noise, sym, g)
    return A


def m_chf_origin_90(X, g):
    return _chf_region(X, g, 0.90)


def m_chf_origin_75(X, g):
    return _chf_region(X, g, 0.75)


def m_single_stage(X, g):
    return E.identify(X, two_stage=False)


def m_fixed_threshold(X, g):
    old = E.rank_test

    def fixed(M, noise, ratio):
        _, s, Vt = np.linalg.svd(M, full_matrices=False)
        return int(np.sum(s > 0.05 * s[0])), list(s / s[0]), Vt

    E.rank_test = fixed
    try:
        return E.identify(X)
    finally:
        E.rank_test = old


METHODS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("m_")}


def main():
    method = sys.argv[1]
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args(sys.argv[2:])
    X = np.load(os.path.join(a.data_dir, "snapshots.npy")).astype(np.float64)
    A = METHODS[method](X, np.random.default_rng(E.SEED))
    A = A / np.linalg.norm(A, axis=0)
    with open(a.output, "w") as fh:
        json.dump({"num_sources": int(A.shape[1]),
                   "mixing_columns": [[float(v) for v in A[:, i]] for i in range(A.shape[1])]}, fh)


if __name__ == "__main__":
    main()
