"""Reference estimator (probe version): penalised pseudo-likelihood with a latent habitat field.

log lambda(u | x) = eta(cell(u)) + theta * S_R(u),  S_R(u) = sum_k (1 - (d_k/R)^2)^2 over recorded trees within R,
lambda = 0 within h of a tree. eta lives on a 5-m grid with an intrinsic first-order GMRF penalty kappa/2 eta'Q eta.
kappa is chosen by 4-fold cross-validated pseudo-likelihood on a 20-m checkerboard of held-out blocks (held-out cells
are predicted from the field outside them); R by the penalised profile pseudo-likelihood; border correction: only
cells whose square lies >= RMAX from the plot edge and from every unsurveyed block enter the fit. The competition
share uses the fitted field over the whole surveyed area (prior interpolation in the border cells).
"""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

RMAX = 10.0
CELL = 5.0
DQ = 1.0


def in_rects(px, py, rects, pad=0.0):
    m = np.zeros(len(px), bool)
    for x0, y0, x1, y1 in rects:
        m |= (px >= x0 - pad) & (px < x1 + pad) & (py >= y0 - pad) & (py < y1 + pad)
    return m


def in_discs(px, py, discs):
    m = np.zeros(len(px), bool)
    for cx, cy, r in discs:
        m |= (px - cx) ** 2 + (py - cy) ** 2 < r * r
    return m


class Data:
    def __init__(self, x, y, W, H, rocks, uns):
        self.x, self.y, self.W, self.H = x, y, W, H
        gx, gy = np.meshgrid(np.arange(DQ / 2, W, DQ), np.arange(DQ / 2, H, DQ), indexing="ij")
        ux, uy = gx.ravel(), gy.ravel()
        keep = ~in_discs(ux, uy, rocks) & ~in_rects(ux, uy, uns)
        self.ux, self.uy = ux[keep], uy[keep]
        P = np.c_[x, y]
        tP = cKDTree(P)
        sp = tP.sparse_distance_matrix(cKDTree(np.c_[self.ux, self.uy]), RMAX, output_type="coo_matrix")
        dd = tP.sparse_distance_matrix(tP, RMAX, output_type="coo_matrix")
        m = dd.row != dd.col
        self.hhat = float(dd.data[m].min())
        self.pu = (sp.col, sp.data)
        self.pd = (dd.row[m], dd.data[m])
        self.ncx, self.ncy = int(np.ceil(W / CELL)), int(np.ceil(H / CELL))
        self.nC = self.ncx * self.ncy
        cid = lambda px, py: (np.minimum((px / CELL).astype(int), self.ncx - 1) * self.ncy
                              + np.minimum((py / CELL).astype(int), self.ncy - 1))
        self.cu, self.cd = cid(self.ux, self.uy), cid(x, y)
        cx, cy = np.meshgrid((np.arange(self.ncx) + 0.5) * CELL, (np.arange(self.ncy) + 0.5) * CELL, indexing="ij")
        cx, cy = cx.ravel(), cy.ravel()
        pad = RMAX + CELL / np.sqrt(2)
        self.cellB = (cx >= pad) & (cx < W - pad) & (cy >= pad) & (cy < H - pad) & ~in_rects(cx, cy, uns, pad)
        hc = np.zeros(len(self.ux), bool)
        hc[sp.col[sp.data < self.hhat]] = True
        self.Bd = self.cellB[self.cd]
        self.Bu = self.cellB[self.cu] & ~hc
        self.n_c = np.bincount(self.cd[self.Bd], minlength=self.nC).astype(float)
        idx = np.arange(self.nC).reshape(self.ncx, self.ncy)
        a = np.r_[idx[:-1, :].ravel(), idx[:, :-1].ravel()]
        b = np.r_[idx[1:, :].ravel(), idx[:, 1:].ravel()]
        A = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(self.nC, self.nC))
        A = A + A.T
        self.Q = (sparse.diags(np.asarray(A.sum(1)).ravel()) - A).tocsc()
        ix, iy = np.divmod(np.arange(self.nC), self.ncy)
        self.fold = ((ix * int(CELL) // 20) % 2) * 2 + ((iy * int(CELL) // 20) % 2)
        self._R = None

    def setR(self, R):
        if self._R == R:
            return
        w = lambda d: (d < R).astype(float)
        ci, dc = self.pu
        Su = np.bincount(ci, weights=w(dc), minlength=len(self.ux))
        ri, dr = self.pd
        Sd = np.bincount(ri, weights=w(dr), minlength=len(self.x))
        self.su = Su[self.Bu]
        self.cub = self.cu[self.Bu]
        self.Sd_c = np.bincount(self.cd[self.Bd], weights=Sd[self.Bd], minlength=self.nC)
        self._R = R

    def E(self, th):
        return np.bincount(self.cub, weights=DQ * DQ * np.exp(th * self.su), minlength=self.nC)


def mode(D, n_c, E_c, kappa, eta):
    I = sparse.identity(D.nC, format="csc")
    for _ in range(60):
        mu = np.exp(eta) * E_c
        g = n_c - mu - kappa * (D.Q @ eta)
        step = splu((sparse.diags(mu) + kappa * D.Q + 1e-8 * I).tocsc()).solve(g)
        eta = np.clip(eta + np.clip(step, -2, 2), -30, 30)
        if np.abs(step).max() < 1e-6:
            break
    return eta


def pen_fit(D, kappa, mask, eta0, th0=-1.0):
    st = dict(eta=eta0.copy())
    n_c = D.n_c * mask

    def f(th):
        E_c = D.E(th) * mask
        eta = mode(D, n_c, E_c, kappa, st["eta"])
        st["eta"] = eta
        ll = (n_c * eta - np.exp(eta) * E_c).sum() + th * (D.Sd_c * mask).sum()
        return -(ll - 0.5 * kappa * eta @ (D.Q @ eta))
    r = minimize_scalar(f, bounds=(-4, 0.5), method="bounded", options=dict(xatol=1e-3))
    f(r.x)
    return r.x, st["eta"], -r.fun


def cv_score(D, lk, eta0):
    kappa = np.exp(lk)
    cv = 0.0
    for f in range(4):
        m = (D.fold != f).astype(float)
        th, eta, _ = pen_fit(D, kappa, m, eta0)
        h = 1 - m
        cv += (D.n_c * h * eta - np.exp(eta) * D.E(th) * h).sum() + th * (D.Sd_c * h).sum()
    return cv


def choose_lk(D, eta0, grid=np.arange(-0.5, 3.01, 0.5)):
    sc = np.array([cv_score(D, lk, eta0) for lk in grid])
    k = int(np.argmax(sc))
    if 0 < k < len(grid) - 1:
        a, b, c = sc[k - 1], sc[k], sc[k + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den < 0 else 0.0
        return float(grid[k] + np.clip(off, -0.5, 0.5) * (grid[1] - grid[0])), sc
    return float(grid[k]), sc


def estimate(x, y, W, H, rocks, uns, R0=6.5, rgrid=np.arange(4.0, 9.01, 0.25), iters=2):
    D = Data(x, y, W, H, rocks, uns)
    eta0 = np.full(D.nC, np.log(D.Bd.sum() / D.Bu.sum()))
    R = R0
    one = np.ones(D.nC)
    for _ in range(iters):
        D.setR(R)
        lk, _ = choose_lk(D, eta0)
        prof = []
        for Rc in rgrid:
            D.setR(Rc)
            th, eta, val = pen_fit(D, np.exp(lk), one, eta0)
            prof.append(val)
        R_new = float(rgrid[int(np.argmax(prof))])
        if R_new == R:
            break
        R = R_new
    D.setR(R)
    th, eta, _ = pen_fit(D, np.exp(lk), one, eta0)
    Lam = (DQ * DQ * np.exp(eta[D.cu])).sum()
    V = habitat_var(D, eta, th, np.exp(lk))
    return dict(theta=float(th), R=R, q=float(1 - len(x) / Lam), logkappa=lk, hhat=D.hhat, V=V,
                V_plugin=float(np.cov(eta[D.cu], aweights=None)))


def habitat_var(D, eta, th, kappa):
    """Area-weighted variance of the log habitat over the surveyed area: plug-in spread of the posterior mode plus the
    mean posterior variance minus the posterior variance of the area mean (law of total variance, Laplace)."""
    import scipy.linalg as sl
    E_c = D.E(th)
    mu = np.exp(eta) * E_c
    Hs = (sparse.diags(mu) + kappa * D.Q).toarray() + 1e-8 * np.eye(D.nC)
    C = sl.inv(Hs, overwrite_a=True, check_finite=False)
    a = np.bincount(D.cu, minlength=D.nC).astype(float)
    w = a / a.sum()
    m = (w * eta).sum()
    spread = (w * (eta - m) ** 2).sum()
    pv = (w * np.diag(C)).sum() - w @ C @ w
    return float(spread + pv)
