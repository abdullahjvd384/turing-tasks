"""Joint (preferential-sampling) model.

Latent field: SPDE/GMRF lattice approximation of a Matern(nu=1) field (operator (kappa^2 - Laplacian)
applied twice, Neumann boundary, on a padded square lattice), marginal variance normalised exactly.
Data: Gaussian measurements at bilinear-interpolated field values + inhomogeneous Poisson process of
sample locations with log-intensity alpha + beta*S + gamma*d (log-Gaussian Cox process).
Inference: Laplace approximation of the marginal likelihood over (sigma, phi, tau, beta), with
(mu, alpha, gamma) integrated as latent fixed effects (vague Gaussian prior); banded Cholesky.
"""
import json
import time
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.linalg import cholesky_banded, cho_solve_banded
from scipy.optimize import minimize
from scipy.special import ndtr, k1
from scipy.linalg.lapack import dtbtrs

SITE = 10.0


# ----------------------------------------------------------------------------- data
def load(data_dir):
    s = pd.read_csv(f"{data_dir}/samples.csv")
    r = pd.read_csv(f"{data_dir}/roads.csv")
    with open(f"{data_dir}/site.json") as f:
        t = float(json.load(f)["log_action_level"])
    X = s[["x_km", "y_km"]].to_numpy(float)
    y = s["log_conc"].to_numpy(float)
    segs = []
    for _, g in r.sort_values(["road_id", "vertex"]).groupby("road_id"):
        P = g[["x_km", "y_km"]].to_numpy(float)
        for k in range(len(P) - 1):
            segs.append((P[k], P[k + 1]))
    return X, y, segs, t


def road_dist(P, segs):
    P = np.asarray(P, float)
    d = np.full(len(P), np.inf)
    for a, b in segs:
        ab = b - a
        L2 = ab @ ab
        u = np.clip(((P - a) @ ab) / L2, 0.0, 1.0) if L2 > 0 else np.zeros(len(P))
        q = a + u[:, None] * ab
        d = np.minimum(d, np.hypot(P[:, 0] - q[:, 0], P[:, 1] - q[:, 1]))
    return d


def to_band(M, bw):
    """symmetric sparse -> upper banded storage (bw+1, n) for cholesky_banded(lower=False)."""
    M = sp.coo_matrix(M)
    n = M.shape[0]
    keep = M.col >= M.row
    ab = np.zeros((bw + 1, n))
    np.add.at(ab, (bw + M.row[keep] - M.col[keep], M.col[keep]), M.data[keep])
    return ab


def band_matvec(ab, x):
    """y = M x for symmetric M stored as upper band."""
    bw = ab.shape[0] - 1
    y = ab[bw] * x
    for k in range(1, bw + 1):
        row = ab[bw - k, k:]  # M[j-k, j] for j >= k
        if not row.any():
            continue
        y[:-k] += row * x[k:]
        y[k:] += row * x[:-k]
    return y


# ----------------------------------------------------------------------------- lattice
class Lattice:
    def __init__(self, h=0.2, margin=2.5):
        self.h = h
        k0 = int(round(margin / h))
        self.k0 = k0
        self.nin = int(round(SITE / h))  # site spans node indices k0 .. k0+nin
        N = self.nin + 2 * k0 + 1
        self.N = N
        self.n = N * N
        self.bw = 2 * N
        self.coords = -k0 * h + h * np.arange(N)
        e = np.ones(N)
        L1 = sp.diags([-e[:-1], 2 * e, -e[:-1]], [-1, 0, 1]).tolil()
        L1[0, 0] = 1
        L1[N - 1, N - 1] = 1
        L1 = L1.tocsc()
        I = sp.identity(N, format="csc")
        L = (sp.kron(L1, I) + sp.kron(I, L1)).tocsc()  # node index = ix*N + iy
        LL = (L @ L).tocsr()
        self.L, self.LL = L.tocsr(), LL
        bL = to_band(L, self.bw)
        bLL = to_band(LL, self.bw)
        self.rows = np.where(np.abs(bL).sum(1) + np.abs(bLL).sum(1) > 0)[0]  # nonzero band rows
        self.bL, self.bLL = bL[self.rows], bLL[self.rows]
        self.drow = int(np.where(self.rows == self.bw)[0][0])
        s1 = 4 * np.sin(np.pi * np.arange(N) / (2 * N)) ** 2
        self.eigL = (s1[:, None] + s1[None, :]).ravel()
        w1 = np.zeros(N)
        w1[k0:k0 + self.nin + 1] = h
        w1[k0] = w1[k0 + self.nin] = h / 2
        self.area = np.outer(w1, w1).ravel()
        self.insite = self.area > 0
        m = 256
        om = (np.arange(m) + 0.5) * np.pi / m
        self._ss = (np.sin(om / 2) ** 2)[:, None] + (np.sin(om / 2) ** 2)[None, :]
        P = np.stack(np.meshgrid(self.coords, self.coords, indexing="ij"), -1).reshape(-1, 2)
        self.P = P

    def interp(self, P):
        h, N = self.h, self.N
        gx = (P[:, 0] - self.coords[0]) / h
        gy = (P[:, 1] - self.coords[0]) / h
        ix = np.clip(np.floor(gx).astype(int), 0, N - 2)
        iy = np.clip(np.floor(gy).astype(int), 0, N - 2)
        fx = gx - ix
        fy = gy - iy
        rows = np.repeat(np.arange(len(P)), 4)
        cols = np.stack([ix * N + iy, (ix + 1) * N + iy, ix * N + iy + 1, (ix + 1) * N + iy + 1], 1).ravel()
        vals = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1).ravel()
        return sp.csr_matrix((vals, (rows, cols)), shape=(len(P), self.n))

    def var_ratio(self, kappa):
        h = self.h
        q = (kappa ** 2 + 4.0 / h ** 2 * self._ss) ** 2
        return 4 * np.pi * kappa ** 2 / h ** 2 * np.mean(1.0 / q)

    def Qband(self, sigma2, phi):
        kappa = 1.0 / phi
        h = self.h
        c = self.var_ratio(kappa)
        scale = h ** 2 * c / (4 * np.pi * kappa ** 2 * sigma2)
        cL, cLL = scale * 2 * kappa ** 2 / h ** 2, scale / h ** 4
        Qr = cL * self.bL + cLL * self.bLL  # nonzero band rows only
        Qr[self.drow] += scale * kappa ** 4
        logdet = self.n * np.log(scale) + 2 * np.sum(np.log(kappa ** 2 + self.eigL / h ** 2))
        return (Qr, scale * kappa ** 4, cL, cLL), logdet

    def Qmv(self, Qp, x):
        _, c0, cL, cLL = Qp
        return c0 * x + cL * (self.L @ x) + cLL * (self.LL @ x)


# ----------------------------------------------------------------------------- model
def matern_rho(r, phi):
    r = np.asarray(r, float) / phi
    return np.where(r > 0, r * k1(np.maximum(r, 1e-300)), 1.0)


class Model:
    PRIOR_PREC = 1e-4

    def __init__(self, X, y, segs, lat, subgrid=True):
        self.X, self.y, self.lat = X, y, lat
        self.ny = len(y)
        self.A = lat.interp(X).tocsr()
        self.At = self.A.T.tocsr()
        self.At1 = np.asarray(self.A.sum(0)).ravel()
        self.di = road_dist(X, segs)
        self.dn = road_dist(np.clip(lat.P, 0, SITE), segs)
        self.a = lat.area
        self.x = None
        self.ybar = y.mean()
        self.b0 = np.array([self.ybar, 0.0, 0.0])
        self.sdi = self.di.sum()
        self.subgrid = subgrid
        # position of each sample inside its lattice cell (for the sub-lattice residual variance)
        h = lat.h
        gx = (X[:, 0] - lat.coords[0]) / h
        gy = (X[:, 1] - lat.coords[0]) / h
        fx, fy = gx - np.floor(gx), gy - np.floor(gy)
        self._w4 = np.stack([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy], 1)
        nodes = np.array([[0, 0], [1, 0], [0, 1], [1, 1]], float) * h
        P = np.stack([fx, fy], 1) * h
        self._dxn = np.linalg.norm(P[:, None, :] - nodes[None], axis=2)
        self._dnn = np.linalg.norm(nodes[:, None] - nodes[None], axis=2)
        self.theta = None
        self.deadline = None
        self.phi_min = 1.25 * lat.h  # the lattice cannot represent shorter ranges
        self.sigma_max = 3.0 * max(np.std(y), 0.2)  # plausibility bound (excludes degenerate LGCP fits)

    # -- theta-dependent quantities
    def set_theta(self, theta):
        theta = np.asarray(theta, float)
        if self.theta is not None and np.array_equal(theta, self.theta):
            return
        lsig, lphi, ltau, beta = theta
        sigma2, phi, tau2 = np.exp(2 * lsig), np.exp(lphi), np.exp(2 * ltau)
        self.Qp, self.logdetQ = self.lat.Qband(sigma2, phi)
        self.beta, self.tau2 = beta, tau2
        if self.subgrid:
            # variance of S(x) minus the bilinear interpolation of S at the 4 cell corners (Matern)
            w4 = self._w4
            cxn = matern_rho(self._dxn, phi)
            cnn = matern_rho(self._dnn, phi)
            v = sigma2 * (1 - 2 * np.sum(w4 * cxn, 1) + np.einsum("ij,jk,ik->i", w4, cnn, w4))
            v = np.maximum(v, 0.0)
        else:
            v = np.zeros(self.ny)
        # samples sit preferentially where the sub-lattice residual delta is high:
        # delta | point ~ N(beta v, v)  =>  Y - mu - AS ~ N(beta v, tau2 + v), extra loglik beta^2 v / 2
        self.v = v
        self.shift = beta * v
        self.sinv = 1.0 / (tau2 + v)
        self.extra = 0.5 * beta ** 2 * v.sum()
        self.logdet_meas = np.sum(np.log(tau2 + v))
        self.bAtDA = to_band(self.At @ sp.diags(self.sinv) @ self.A, self.lat.bw)
        self.AtD1 = self.At @ self.sinv
        self.sumD = self.sinv.sum()
        self.theta = theta.copy()

    def _fx(self, S, b):
        mu, al, ga = b
        beta = self.beta
        r = self.y - mu - self.A @ S - self.shift
        eta = al + beta * S + ga * self.dn
        w = self.a * np.exp(np.minimum(eta, 300.0))
        f = 0.5 * S @ self.lat.Qmv(self.Qp, S) + 0.5 * np.sum(self.PRIOR_PREC * (b - self.b0) ** 2) \
            + 0.5 * r @ (r * self.sinv) - (self.ny * al + beta * (self.At1 @ S) + ga * self.sdi) + w.sum()
        return f, r, w

    def _grad(self, S, b, r, w):
        beta = self.beta
        rs = r * self.sinv
        gS = self.lat.Qmv(self.Qp, S) - self.At @ rs - beta * self.At1 + beta * w
        gb = self.PRIOR_PREC * (b - self.b0) + np.array([-rs.sum(), -self.ny + w.sum(),
                                                          -self.sdi + w @ self.dn])
        return gS, gb

    def _hess(self, w):
        bw = self.lat.bw
        beta = self.beta
        Hb = self.bAtDA.copy()
        Hb[self.lat.rows] += self.Qp[0]
        Hb[bw] += beta ** 2 * w
        c = cholesky_banded(Hb, lower=False, check_finite=False)
        HSb = np.stack([self.AtD1, beta * w, beta * w * self.dn], 1)
        Hbb = np.diag([self.sumD, w.sum(), w @ self.dn ** 2]) + self.PRIOR_PREC * np.eye(3)
        Hbb[1, 2] = Hbb[2, 1] = w @ self.dn
        U = cho_solve_banded((c, False), HSb, check_finite=False)
        C = Hbb - HSb.T @ U
        return c, HSb, U, C

    def laplace(self, theta, tol=1e-8, maxit=80, keep=False):
        self.set_theta(theta)
        n = self.lat.n
        if self.x is None:
            S = np.zeros(n)
            b = np.array([self.ybar, np.log(self.ny / 100.0), 0.0])
        else:
            S, b = self.x[0].copy(), self.x[1].copy()
        f, r, w = self._fx(S, b)
        for it in range(maxit):
            gS, gb = self._grad(S, b, r, w)
            c, HSb, U, C = self._hess(w)
            v = cho_solve_banded((c, False), gS, check_finite=False)
            db = np.linalg.solve(C, -(gb - HSb.T @ v))
            dS = -v - U @ db
            dec = -(gS @ dS + gb @ db)
            if dec < tol:
                break
            step = 1.0
            while True:
                S1, b1 = S + step * dS, b + step * db
                f1, r1, w1 = self._fx(S1, b1)
                if f1 <= f - 0.25 * step * dec or step < 1e-8:
                    break
                step *= 0.5
            S, b, f, r, w = S1, b1, f1, r1, w1
        logdetH = 2 * np.sum(np.log(c[-1])) + np.linalg.slogdet(C)[1]
        self.x = (S, b)
        ll = -f + self.extra - 0.5 * self.logdet_meas + 0.5 * self.logdetQ - 0.5 * logdetH
        self.last_iters = it
        if keep:
            self.post = dict(S=S, b=b, c=c, U=U, C=C, HSb=HSb, w=w, theta=np.array(theta))
        return ll

    def fit(self, theta0, maxiter=300, verbose=False, step=(0.15, 0.2, 0.15, 0.3)):
        self.nev = 0
        best = [None, -np.inf]

        def obj(th):
            self.nev += 1
            if not (-3.0 < th[0] < np.log(self.sigma_max) and np.log(self.phi_min) < th[1] < np.log(10.0)
                    and np.log(0.01) < th[2] < 1.5 and -3.0 < th[3] < 6.0
                    and abs(th[3]) * np.exp(th[0]) < 4.0):
                return 1e10
            if self.deadline is not None and time.time() > self.deadline:
                raise TimeoutError
            try:
                ll = self.laplace(th)
            except Exception:  # noqa
                self.x = None
                return 1e10
            if not np.isfinite(ll):
                self.x = None
                return 1e10
            if ll > best[1]:
                best[:] = [np.array(th), ll]
            if verbose:
                print(self.nev, np.round(th, 4), round(ll, 4), self.last_iters, flush=True)
            return -ll

        th0 = np.asarray(theta0, float)
        simplex = [th0] + [th0 + d for d in np.diag(step)]
        try:
            minimize(obj, th0, method="Nelder-Mead",
                     options=dict(initial_simplex=np.array(simplex), maxiter=maxiter, maxfev=maxiter,
                                  xatol=3e-3, fatol=1e-3))
        except TimeoutError:
            pass
        return best[0], best[1]

    def summarize(self, theta, t, var=True):
        """Laplace (posterior mode / Gaussian) summaries."""
        self.laplace(theta, keep=True)
        p = self.post
        S, b = p["S"], p["b"]
        lat = self.lat
        a = lat.area
        site_mean = b[0] + a @ S / 100.0
        idx = np.where(lat.insite)[0]
        m = b[0] + S[idx]
        out = dict(site_mean=float(site_mean), plugin_exceed=float(a[idx] @ (m > t) / 100.0),
                   mu=float(b[0]), alpha=float(b[1]), gamma=float(b[2]),
                   sigma=float(np.exp(theta[0])), phi=float(np.exp(theta[1])),
                   tau=float(np.exp(theta[2])), beta=float(theta[3]))
        if var:
            c, U, C = p["c"], p["U"], p["C"]
            Ci = np.linalg.inv(C)
            UCi = U @ Ci
            n = lat.n
            vv = np.empty(len(idx))
            B = 600
            for k in range(0, len(idx), B):
                cols = idx[k:k + B]
                E = np.zeros((n, len(cols)))
                E[cols, np.arange(len(cols))] = 1.0
                Z = cho_solve_banded((c, False), E, check_finite=False)
                vv[k:k + B] = Z[cols, np.arange(len(cols))] + np.einsum("ij,ij->i", UCi[cols], U[cols]) \
                    - 2 * UCi[cols, 0] + Ci[0, 0]
            sd = np.sqrt(np.maximum(vv, 1e-12))
            out["exceed_frac"] = float(a[idx] @ ndtr((m - t) / sd) / 100.0)
        return out


# ----------------------------------------------------------------------------- HMC
def hmc_posterior(model, theta, t, n_warm=100, n_samp=250, n_leap=10, seed=0, verbose=False,
                  deadline=None, x_init=None):
    """Hamiltonian Monte Carlo on the exact latent posterior p(S, mu, alpha, gamma | data, theta),
    whitened by the Laplace Hessian at the mode (x = x* + R^{-1} z with H = R^T R)."""
    rng = np.random.default_rng(seed)
    model.laplace(theta, keep=True)
    p = model.post
    lat = model.lat
    S0, b0 = p["S"], p["b"]
    c, C, HSb = p["c"], p["C"], p["HSb"]
    n = lat.n
    W = dtbtrs(c, HSb, uplo="U", trans="T")[0]  # c^{-T} H_Sb
    Rc = np.linalg.cholesky(C).T  # C = Rc^T Rc

    def to_x(z):
        xb = np.linalg.solve(Rc, z[n:])
        xs = dtbtrs(c, (z[:n] - W @ xb)[:, None], uplo="U", trans="N")[0][:, 0]
        return S0 + xs, b0 + xb

    def U_and_grad(z):
        S, b = to_x(z)
        f, r, w = model._fx(S, b)
        gS, gb = model._grad(S, b, r, w)
        uS = dtbtrs(c, gS[:, None], uplo="U", trans="T")[0][:, 0]
        ub = np.linalg.solve(Rc.T, gb - W.T @ uS)
        return f, np.concatenate([uS, ub]), S, b

    idx = np.where(lat.insite)[0]
    a = lat.area[idx] / 100.0
    z = rng.standard_normal(n + 3)
    if x_init is not None:  # start from a given (S, b): z = R (x - x*)
        dS, db = x_init[0] - S0, x_init[1] - b0
        cb = np.zeros(n)
        for k in range(c.shape[0]):  # upper band matvec c @ dS
            off = c.shape[0] - 1 - k
            cb[:n - off] += c[k, off:] * dS[off:]
        z = np.concatenate([cb + W @ db, Rc @ db])
    Uz, gz, S, b = U_and_grad(z)
    eps = 0.3
    acc_hist, means, fracs = [], [], []
    Fsum = None
    for it in range(n_warm + n_samp):
        if deadline is not None and time.time() > deadline and len(means) >= 30:
            break
        mom = rng.standard_normal(n + 3)
        H0 = Uz + 0.5 * mom @ mom
        z1, g1, m1 = z.copy(), gz.copy(), mom.copy()
        L = max(2, int(n_leap * rng.uniform(0.8, 1.2)))
        e = eps * rng.uniform(0.9, 1.1)
        m1 -= 0.5 * e * g1
        for k in range(L):
            z1 += e * m1
            U1, g1, S1, b1 = U_and_grad(z1)
            if k < L - 1:
                m1 -= e * g1
        m1 -= 0.5 * e * g1
        H1 = U1 + 0.5 * m1 @ m1
        acc = float(np.exp(min(0.0, H0 - H1))) if np.isfinite(H1) else 0.0
        if rng.uniform() < acc:
            z, Uz, gz, S, b = z1, U1, g1, S1, b1
        if it < n_warm:
            eps *= np.exp(0.05 * (acc - 0.75))
        acc_hist.append(acc)
        if it >= n_warm:
            F = b[0] + S[idx]
            means.append(a @ F)
            fracs.append(a @ (F > t))
            Fsum = F if Fsum is None else Fsum + F
    model.hmc_mean_field = Fsum / max(len(means), 1)
    means, fracs = np.array(means), np.array(fracs)
    out = dict(site_mean=float(means.mean()), exceed_frac=float(fracs.mean()),
               sd_mean=float(means.std()), sd_ex=float(fracs.std()), eps=float(eps),
               acc=float(np.mean(acc_hist[n_warm:])), n=len(means))
    if verbose:
        print("hmc", out)
    return out
