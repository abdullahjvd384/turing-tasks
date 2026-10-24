"""Two-path diffusion of the extension (prototype for v2).

States: common cells (x outside the branch interval (xl, xr)) and, for each cell centre inside it, one cell on
each of two paths. Potentials: G0 on common cells, G1 / G2 on path cells (continuous with G0 at xl, xr);
diffusivity D(x) on every edge. Reversible finite-volume chain, stationary law prop. to exp(-U), U = G - f x / kT.
"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

KT = 4.11


def build_graph(lo, hi, h, xl, xr):
    """Cells of width h on [lo, hi]; returns state x positions (sorted), path label (0 common, 1, 2), and edges
    (i, j, x_interface) with i < j in x."""
    n = int(round((hi - lo) / h))
    xc = lo + h * (np.arange(n) + 0.5)
    states, lab = [], []
    idx = {}
    for k, x in enumerate(xc):
        if xl < x < xr:
            for m in (1, 2):
                idx[(k, m)] = len(states); states.append(x); lab.append(m)
        else:
            idx[(k, 0)] = len(states); states.append(x); lab.append(0)
    edges = []
    for k in range(n - 1):
        a_br = xl < xc[k] < xr
        b_br = xl < xc[k + 1] < xr
        xi = 0.5 * (xc[k] + xc[k + 1])
        if not a_br and not b_br:
            edges.append((idx[(k, 0)], idx[(k + 1, 0)], xi))
        elif not a_br and b_br:
            for m in (1, 2):
                edges.append((idx[(k, 0)], idx[(k + 1, m)], xi))
        elif a_br and not b_br:
            for m in (1, 2):
                edges.append((idx[(k, m)], idx[(k + 1, 0)], xi))
        else:
            for m in (1, 2):
                edges.append((idx[(k, m)], idx[(k + 1, m)], xi))
    e = np.array(edges)
    return np.array(states), np.array(lab), e[:, 0].astype(int), e[:, 1].astype(int), e[:, 2], h


def potentials(xs, lab, G0, G1, G2, force):
    U = np.where(lab == 0, G0(xs), np.where(lab == 1, G1(xs), G2(xs)))
    return U - force * xs / KT


def generator_sparse(U, ei, ej, xe, logD, h):
    a = np.exp(logD(xe)) / h ** 2
    dU = U[ej] - U[ei]
    up = a * np.exp(-dU / 2); dn = a * np.exp(dU / 2)
    n = len(U)
    Q = sp.coo_matrix((np.concatenate([up, dn]), (np.concatenate([ei, ej]), np.concatenate([ej, ei]))), shape=(n, n)).tocsr()
    Q = Q - sp.diags(np.asarray(Q.sum(1)).ravel())
    return Q.tocsc()


def mfpt_pair(Q, ia, ib):
    """MFPT from state ia to state ib and from ib to ia (exact linear solves)."""
    n = Q.shape[0]
    out = []
    for s, t in ((ia, ib), (ib, ia)):
        keep = np.array([i for i in range(n) if i != t])
        A = Q[keep][:, keep]
        T = spl.spsolve(A.tocsc(), -np.ones(len(keep)))
        out.append(float(T[np.searchsorted(keep, s)]))
    return tuple(out)


def times(G0, G1, G2, logD, force, a, b, xl, xr, lo=-12.0, hi=40.0, h=0.0325):
    xs, lab, ei, ej, xe, h = build_graph(lo, hi, h, xl, xr)
    U = potentials(xs, lab, G0, G1, G2, force)
    Q = generator_sparse(U, ei, ej, xe, logD, h)
    ia = int(np.argmin(np.where(lab == 0, abs(xs - a), 1e9)))
    ib = int(np.argmin(np.where(lab == 0, abs(xs - b), 1e9)))
    return mfpt_pair(Q, ia, ib)
