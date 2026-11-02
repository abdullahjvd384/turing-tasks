"""Probe estimators for the competition task (pseudo-likelihood family)."""
import numpy as np
from scipy import sparse
from scipy.optimize import minimize_scalar
from scipy.sparse.linalg import splu
from scipy.spatial import cKDTree

RMAX = 10.0
RGRID = np.arange(4.0, 9.01, 0.25)


def w_of(d, R):
    return (d < R).astype(float)


def in_rects(px, py, rects, pad=0.0):
    m = np.zeros(len(px), bool)
    for x0, y0, x1, y1 in rects:
        m |= (px >= x0 - pad) & (px < x1 + pad) & (py >= y0 - pad) & (py < y1 + pad)
    return m


def in_discs(px, py, discs, pad=0.0):
    m = np.zeros(len(px), bool)
    for cx, cy, r in discs:
        m |= (px - cx) ** 2 + (py - cy) ** 2 < (r + pad) ** 2
    return m


def prep(x, y, W, H, rocks, uns, dq=1.0, cell=5.0, rmax=RMAX):
    gx, gy = np.meshgrid(np.arange(dq / 2, W, dq), np.arange(dq / 2, H, dq), indexing="ij")
    ux, uy = gx.ravel(), gy.ravel()
    keep = ~in_discs(ux, uy, rocks) & ~in_rects(ux, uy, uns)
    ux, uy = ux[keep], uy[keep]

    def interior(px, py):
        return ((px >= rmax) & (px < W - rmax) & (py >= rmax) & (py < H - rmax) & ~in_rects(px, py, uns, rmax))

    P = np.c_[x, y]
    tree = cKDTree(P)
    U = np.c_[ux, uy]
    sp = tree.sparse_distance_matrix(cKDTree(U), rmax, output_type="coo_matrix")  # rows data, cols dummy
    dd = tree.sparse_distance_matrix(tree, rmax, output_type="coo_matrix")
    m = dd.row != dd.col
    hhat = dd.data[m].min()
    ncx, ncy = int(np.ceil(W / cell)), int(np.ceil(H / cell))
    cu = (np.minimum((ux / cell).astype(int), ncx - 1) * ncy + np.minimum((uy / cell).astype(int), ncy - 1))
    cd = (np.minimum((x / cell).astype(int), ncx - 1) * ncy + np.minimum((y / cell).astype(int), ncy - 1))
    hc = np.zeros(len(ux), bool)
    hc[sp.col[sp.data < hhat]] = True
    # border correction at the cell level: a 5-m cell is used only if its whole square lies >= rmax from the plot
    # edge and from every unsurveyed rectangle (so data and dummy points of a used cell are treated alike)
    cxs, cys = np.meshgrid((np.arange(ncx) + 0.5) * cell, (np.arange(ncy) + 0.5) * cell, indexing="ij")
    cxs, cys = cxs.ravel(), cys.ravel()
    pad = rmax + cell / np.sqrt(2)
    cellB = ((cxs >= pad) & (cxs < W - pad) & (cys >= pad) & (cys < H - pad) & ~in_rects(cxs, cys, uns, pad))
    return dict(x=x, y=y, ux=ux, uy=uy, wq=dq * dq, Bd=cellB[cd], Bu=cellB[cu] & ~hc,
                su=(sp.col, sp.data), sd=(dd.row[m], dd.data[m]), hhat=hhat, cu=cu, cd=cd, ncx=ncx, ncy=ncy,
                W=W, H=H, cell=cell)


def S_vals(P, R):
    ci, dc = P["su"]
    Su = np.bincount(ci, weights=w_of(dc, R), minlength=len(P["ux"]))
    ri, dr = P["sd"]
    Sd = np.bincount(ri, weights=w_of(dr, R), minlength=len(P["x"]))
    return Sd, Su


# ---------------------------------------------------------------- fixed offset / fixed blocks (closed form profile)
def fit_blocks(P, block, offset_u=None, offset_d=None):
    """Free log-intensity per block of `block` m (block=None: one constant), optional offsets. Profile over theta, R."""
    W, H = P["W"], P["H"]
    if block is None:
        bu = np.zeros(len(P["ux"]), int); bd = np.zeros(len(P["x"]), int)
    else:
        nby = int(np.ceil(H / block))
        bu = (P["ux"] // block).astype(int) * nby + (P["uy"] // block).astype(int)
        bd = (P["x"] // block).astype(int) * nby + (P["y"] // block).astype(int)
    ou = np.zeros(len(P["ux"])) if offset_u is None else offset_u
    od = np.zeros(len(P["x"])) if offset_d is None else offset_d
    Bd, Bu = P["Bd"], P["Bu"]
    nb = max(bu.max(), bd.max()) + 1
    n_b = np.bincount(bd[Bd], minlength=nb)
    best = None
    for R in RGRID:
        Sd, Su = S_vals(P, R)

        def negpl(th):
            E = np.bincount(bu[Bu], weights=P["wq"] * np.exp(ou[Bu] + th * Su[Bu]), minlength=nb)
            ok = n_b > 0
            return -(th * Sd[Bd].sum() - (n_b[ok] * np.log(E[ok] / n_b[ok])).sum())
        r = minimize_scalar(negpl, bounds=(-4, 0.5), method="bounded")
        if best is None or -r.fun > best[0]:
            best = (-r.fun, R, r.x)
    _, R, th = best
    Sd, Su = S_vals(P, R)
    E = np.bincount(bu[Bu], weights=P["wq"] * np.exp(ou[Bu] + th * Su[Bu]), minlength=nb)
    lev = np.where(E > 0, n_b / np.maximum(E, 1e-300), np.nan)
    glob = n_b.sum() / E.sum()
    lu = np.where(np.isfinite(lev[bu]) & (lev[bu] > 0), lev[bu], glob)
    Lam = (P["wq"] * lu * np.exp(ou)).sum()
    return dict(R=R, theta=th, q=1 - len(P["x"]) / Lam)


def kde_offset(P, bw):
    """log Gaussian-kernel intensity of the recorded trees on a 1-m raster, edge-corrected by the kernel mass of the
    surveyed area (mask convolved with the same kernel)."""
    from scipy.ndimage import gaussian_filter
    W, H = P["W"], P["H"]
    nx, ny = int(np.ceil(W)), int(np.ceil(H))
    cnt = np.zeros((nx, ny)); msk = np.zeros((nx, ny))
    np.add.at(cnt, (np.minimum(P["x"].astype(int), nx - 1), np.minimum(P["y"].astype(int), ny - 1)), 1.0)
    np.add.at(msk, (np.minimum(P["ux"].astype(int), nx - 1), np.minimum(P["uy"].astype(int), ny - 1)), P["wq"])
    k = gaussian_filter(cnt, bw, mode="constant"); m = gaussian_filter(msk, bw, mode="constant")
    lam = np.log(np.maximum(k / np.maximum(m, 1e-9), 1e-9))
    f = lambda px, py: lam[np.minimum(px.astype(int), nx - 1), np.minimum(py.astype(int), ny - 1)]
    return f(P["ux"], P["uy"]), f(P["x"], P["y"])


# ---------------------------------------------------------------- GMRF latent field (Laplace), kappa estimated
def grid_Q(ncx, ncy):
    n = ncx * ncy
    idx = np.arange(n).reshape(ncx, ncy)
    a = np.r_[idx[:-1, :].ravel(), idx[:, :-1].ravel()]
    b = np.r_[idx[1:, :].ravel(), idx[:, 1:].ravel()]
    A = sparse.coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n))
    A = A + A.T
    D = sparse.diags(np.asarray(A.sum(1)).ravel())
    return (D - A).tocsc()


def laplace(n_c, E_c, Q, kappa, eta0):
    eta = eta0.copy()
    nn = len(n_c)
    I = sparse.identity(nn, format="csc")
    for _ in range(50):
        mu = np.exp(eta) * E_c
        g = n_c - mu - kappa * (Q @ eta)
        Hs = (sparse.diags(mu) + kappa * Q + 1e-8 * I).tocsc()
        step = splu(Hs).solve(g)
        step = np.clip(step, -2.0, 2.0)
        eta = np.clip(eta + step, -30, 30)
        if np.abs(step).max() < 1e-7:
            break
    mu = np.exp(eta) * E_c
    Hs = (sparse.diags(mu) + kappa * Q + 1e-8 * I).tocsc()
    lu = splu(Hs)
    logdet = np.log(np.abs(lu.U.diagonal())).sum() + np.log(np.abs(lu.L.diagonal())).sum()
    ll = (n_c * eta - mu).sum() - 0.5 * kappa * eta @ (Q @ eta)
    marg = ll + 0.5 * (nn - 1) * np.log(kappa) - 0.5 * logdet
    return eta, marg


def fit_gmrf(P, rgrid=None):
    """Laplace-approximate marginal pseudo-likelihood: eta integrated out under an intrinsic GMRF prior with
    precision kappa; (theta, log kappa) maximised for each R; R chosen by the same criterion."""
    from scipy.optimize import minimize
    rgrid = np.arange(4.0, 9.01, 0.5) if rgrid is None else rgrid
    nC = P["ncx"] * P["ncy"]
    Q = grid_Q(P["ncx"], P["ncy"])
    Bd, Bu = P["Bd"], P["Bu"]
    n_c = np.bincount(P["cd"][Bd], minlength=nC).astype(float)
    eta0 = np.full(nC, np.log(Bd.sum() / (Bu.sum() * P["wq"])))
    state = dict(eta=eta0)
    results = []
    x0 = np.array([-1.0, 2.0])
    for R in rgrid:
        Sd, Su = S_vals(P, R)
        sSd = Sd[Bd].sum(); cu = P["cu"][Bu]; su = Su[Bu]

        def negM(v):
            th, lk = v
            if not (-4 < th < 0.5 and -4 < lk < 10):
                return 1e12
            E_c = np.bincount(cu, weights=P["wq"] * np.exp(th * su), minlength=nC)
            eta, mg = laplace(n_c, E_c, Q, np.exp(lk), state["eta"])
            if not np.isfinite(mg):
                return 1e12
            state["eta"] = eta
            return -(mg + th * sSd)
        r = minimize(negM, x0, method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-3, maxiter=200))
        x0 = r.x
        th, lk = r.x
        E_c = np.bincount(cu, weights=P["wq"] * np.exp(th * su), minlength=nC)
        eta, mg = laplace(n_c, E_c, Q, np.exp(lk), state["eta"])
        results.append((-r.fun, R, th, lk, eta.copy()))
    crit = np.array([r[0] for r in results])
    k = int(np.argmax(crit))
    # parabolic refinement of R between grid points
    _, R, th, lk, eta = results[k]
    Lam = (P["wq"] * np.exp(eta[P["cu"]])).sum()
    return dict(R=R, theta=th, q=1 - len(P["x"]) / Lam, logkappa=lk, crit=crit.tolist())
