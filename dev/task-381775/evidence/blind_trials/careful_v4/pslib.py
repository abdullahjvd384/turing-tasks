"""Joint model for preferentially sampled geostatistical data.

Continuous model
    F(x) = mu + S(x),  S ~ Matern(nu = 1; sigma^2, phi)
    sample locations | S ~ Poisson process, intensity exp(alpha + beta S + gamma d)
    Y_i = F(x_i) + N(0, tau^2)

Lattice version used here
  * S lives on an n x n lattice of spacing h (the site is the central M x M
    block of cells, nodes at cell centres; the lattice is extended beyond the
    site).  Prior precision Q = c L^2 with L = kappa^2 + (D1 + D2 + b D1 D2)/h^2
    (kappa = 1/phi, D the 1-d second-difference operator with free ends).  This
    is the SPDE representation of the Matern field with smoothness 1; b = 1/2
    makes the lattice covariances agree with the exact Matern covariance to a
    few 1e-3 for kappa*h up to about 0.3.
  * Between nodes the field is the bilinear interpolant plus an independent
    interpolation error e with variance v(x) (computed from the exact Matern
    covariance).  e is integrated out analytically: a measurement has variance
    tau^2 + v_i and mean mu + (A S)_i + beta v_i (samples sit preferentially on
    the high side of the interpolant), the intensity gets exp(beta^2 v / 2).
  * The integral of the intensity is a tensor Simpson rule on the half-step
    mesh (nodes, edge mid points, cell centres) of the interpolated field.

Hyperparameters theta = (log kappa, log sigma, log tau, beta); mu, alpha and
gamma are part of the latent Gaussian vector with flat priors.
"""
import numpy as np
import scipy.sparse as sp
import scipy.linalg as sla
from scipy.linalg import blas
from scipy.fft import idctn
from scipy.special import k1

SITE = 10.0
GAMMA_PREC = 0.01  # prior precision of gamma (sd 10 per km): numerically stabilising only


def matern1(r):
    """Matern correlation with smoothness 1 at scaled distance r = h / phi."""
    r = np.asarray(r, float)
    out = np.ones_like(r)
    nz = r > 1e-10
    out[nz] = r[nz] * k1(r[nz])
    return out


# ----------------------------------------------------------------------------
# geometry
# ----------------------------------------------------------------------------
def road_distance(px, py, roads):
    """Distance from points to the nearest road segment.

    roads: list of (xs, ys) arrays, one per polyline (vertices in order)."""
    px = np.asarray(px, float)
    py = np.asarray(py, float)
    d2 = np.full(px.shape, np.inf)
    for xs, ys in roads:
        if len(xs) == 1:
            d2 = np.minimum(d2, (px - xs[0]) ** 2 + (py - ys[0]) ** 2)
            continue
        for k in range(len(xs) - 1):
            ax, ay, bx, by = xs[k], ys[k], xs[k + 1], ys[k + 1]
            dx, dy = bx - ax, by - ay
            L2 = dx * dx + dy * dy
            if L2 <= 0:
                t = np.zeros_like(px)
            else:
                t = np.clip(((px - ax) * dx + (py - ay) * dy) / L2, 0.0, 1.0)
            d2 = np.minimum(d2, (px - (ax + t * dx)) ** 2 + (py - (ay + t * dy)) ** 2)
    d = np.sqrt(d2)
    d[~np.isfinite(d)] = 0.0  # no road at all: the covariate drops out
    return d


def _d_ax(X, axis):
    """1-d second-difference operator (graph Laplacian of a path) along axis."""
    X = np.moveaxis(X, axis, 0)
    out = np.zeros_like(X)
    d = X[:-1] - X[1:]
    out[:-1] += d
    out[1:] -= d
    return np.moveaxis(out, 0, axis)


# ----------------------------------------------------------------------------
# lattice
# ----------------------------------------------------------------------------
class Lattice:
    def __init__(self, M, ext, b=0.5):
        self.M = int(M)
        self.e = int(ext)
        self.b = float(b)
        self.h = SITE / self.M
        self.n = self.M + 2 * self.e
        self.N = self.n * self.n
        n, N, h = self.n, self.N, self.h
        self.axis = (np.arange(n) - self.e + 0.5) * h
        D = sp.diags([-np.ones(n - 1), np.r_[1.0, 2.0 * np.ones(n - 2), 1.0], -np.ones(n - 1)],
                     [-1, 0, 1], format="csr")
        I = sp.identity(n, format="csr")
        P = ((sp.kron(D, I) + sp.kron(I, D) + self.b * sp.kron(D, D)) / h ** 2).tocsr()
        P2 = (P @ P).tocsr()
        self.bw = 2 * n + 2
        cand = [0, 1, 2, n - 2, n - 1, n, n + 1, n + 2, 2 * n - 2, 2 * n - 1, 2 * n, 2 * n + 1, 2 * n + 2]
        self.offsets = cand
        self.P_b = {k: np.asarray(P.diagonal(-k)).copy() for k in cand}
        self.P2_b = {k: np.asarray(P2.diagonal(-k)).copy() for k in cand}
        l1 = 2.0 - 2.0 * np.cos(np.pi * np.arange(n) / n)
        self.lam = (l1[:, None] + l1[None, :] + self.b * l1[:, None] * l1[None, :]) / h ** 2
        idx = np.arange(N).reshape(n, n)
        self.site_idx = idx[self.e:self.e + self.M, self.e:self.e + self.M].ravel()
        ax = self.axis[self.e:self.e + self.M]
        gx, gy = np.meshgrid(ax, ax, indexing="ij")
        self.site_x = gx.ravel()
        self.site_y = gy.ravel()

    def apply_P(self, S):
        X = S.reshape(self.n, self.n)
        a = _d_ax(X, 1)
        out = _d_ax(X, 0) + a
        if self.b != 0.0:
            out = out + self.b * _d_ax(a, 0)
        return out.reshape(S.shape) / self.h ** 2

    def sample_prior(self, rng, kappa, sigma):
        """exact draw from the lattice prior N(0, Q^-1)."""
        c = self.h ** 2 / (4.0 * np.pi * kappa ** 2 * sigma ** 2)
        z = rng.standard_normal((self.n, self.n))
        return idctn(z / (np.sqrt(c) * (kappa ** 2 + self.lam)), type=2, norm="ortho").ravel()


class Interp:
    """bilinear interpolation of lattice nodes at arbitrary points."""

    def __init__(self, lat, x, y, mode="bilinear"):
        n, h, e = lat.n, lat.h, lat.e
        self.lat = lat
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        self.npts = len(x)
        if mode == "nearest":
            i0 = np.clip(np.floor(x / h).astype(np.int64), 0, lat.M - 1) + e
            j0 = np.clip(np.floor(y / h).astype(np.int64), 0, lat.M - 1) + e
            wx = np.zeros(len(x))
            wy = np.zeros(len(x))
        else:
            fx = np.clip(x / h - 0.5 + e, 0.0, n - 1.000001)
            fy = np.clip(y / h - 0.5 + e, 0.0, n - 1.000001)
            i0 = np.floor(fx).astype(np.int64)
            j0 = np.floor(fy).astype(np.int64)
            wx = fx - i0
            wy = fy - j0
            # snap round-off so that points on nodes / mid points are exact
            wx[np.abs(wx) < 1e-9] = 0.0
            wy[np.abs(wy) < 1e-9] = 0.0
        self.wx, self.wy = wx, wy
        self.k = i0 * n + j0
        self.a00 = (1 - wx) * (1 - wy)
        self.a10 = wx * (1 - wy)
        self.a01 = (1 - wx) * wy
        self.a11 = wx * wy
        k = self.k
        # nodes with zero weight may fall outside the lattice only if e == 0; guard
        k10 = np.minimum(k + n, lat.N - 1)
        k01 = np.minimum(k + 1, lat.N - 1)
        k11 = np.minimum(k + n + 1, lat.N - 1)
        self.k10, self.k01, self.k11 = k10, k01, k11
        rows = np.repeat(np.arange(self.npts), 4)
        cols = np.stack([k, k10, k01, k11], 1).ravel()
        vals = np.stack([self.a00, self.a10, self.a01, self.a11], 1).ravel()
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(self.npts, lat.N))
        self.At = self.A.T.tocsr()

    def band_add(self, ab, vec):
        """add A^T diag(vec) A to the lower banded matrix ab."""
        n, N = self.lat.n, self.lat.N
        k, k10, k01, k11 = self.k, self.k10, self.k01, self.k11
        a00, a10, a01, a11 = self.a00, self.a10, self.a01, self.a11
        bc = np.bincount
        ab[0] += (bc(k, a00 * a00 * vec, N) + bc(k10, a10 * a10 * vec, N)
                  + bc(k01, a01 * a01 * vec, N) + bc(k11, a11 * a11 * vec, N))
        ab[1] += bc(k, a00 * a01 * vec, N) + bc(k10, a10 * a11 * vec, N)
        ab[n] += bc(k, a00 * a10 * vec, N) + bc(k01, a01 * a11 * vec, N)
        ab[n + 1] += bc(k, a00 * a11 * vec, N)
        ab[n - 1] += bc(k01, a01 * a10 * vec, N)

    def vtilde(self, kh):
        """variance of the bilinear interpolation error in units of sigma^2 for
        the exact Matern(1) correlation, kappa*h = kh."""
        wx, wy = self.wx, self.wy
        a00, a10, a01, a11 = self.a00, self.a10, self.a01, self.a11
        r00 = matern1(kh * np.hypot(wx, wy))
        r10 = matern1(kh * np.hypot(1 - wx, wy))
        r01 = matern1(kh * np.hypot(wx, 1 - wy))
        r11 = matern1(kh * np.hypot(1 - wx, 1 - wy))
        rh = float(matern1(np.array([kh]))[0])
        rd = float(matern1(np.array([kh * np.sqrt(2.0)]))[0])
        v = (1.0 - 2.0 * (a00 * r00 + a10 * r10 + a01 * r01 + a11 * r11)
             + a00 ** 2 + a10 ** 2 + a01 ** 2 + a11 ** 2
             + 2.0 * rh * (a00 * a10 + a01 * a11 + a00 * a01 + a10 * a11)
             + 2.0 * rd * (a00 * a11 + a10 * a01))
        return np.maximum(v, 0.0)


# ----------------------------------------------------------------------------
# model
# ----------------------------------------------------------------------------
class Model:
    def __init__(self, lat, x, y, z, roads, prior=None, mode="bilinear", correct=True):
        self.lat = lat
        self.x = np.asarray(x, float)
        self.yc = np.asarray(y, float)
        self.z = np.asarray(z, float)
        self.nobs = len(self.z)
        self.mode = mode
        self.correct = bool(correct) and mode == "bilinear"
        self.obs = Interp(lat, self.x, self.yc, mode)
        self.A, self.At = self.obs.A, self.obs.At
        self.cnt = np.asarray(self.At @ np.ones(self.nobs)).ravel()
        self.d_obs = road_distance(self.x, self.yc, roads)
        M, h = lat.M, lat.h
        if mode == "nearest":
            # field and intensity constant on each cell: every sample takes the
            # road distance of its cell centre
            cx = (np.clip(np.floor(self.x / h), 0, M - 1) + 0.5) * h
            cy = (np.clip(np.floor(self.yc / h), 0, M - 1) + 0.5) * h
            self.d_obs = road_distance(cx, cy, roads)
        self.dsum = self.d_obs.sum()
        if mode == "nearest" or not self.correct:
            # node quadrature (mid-point rule on the cells)
            qx, qy = lat.site_x, lat.site_y
            self.qw = np.full(M * M, h * h)
        else:
            # tensor Simpson rule on the half-step mesh
            m1 = np.arange(2 * M + 1)
            p1 = m1 * h / 2.0
            w1 = np.where(m1 % 2 == 1, h / 3.0, 2.0 * h / 3.0)
            w1[0] = w1[-1] = h / 4.0
            w1[1] = w1[-2] = 5.0 * h / 12.0
            gx, gy = np.meshgrid(p1, p1, indexing="ij")
            wx, wy = np.meshgrid(w1, w1, indexing="ij")
            qx, qy = gx.ravel(), gy.ravel()
            self.qw = (wx * wy).ravel()
        self.quad = Interp(lat, qx, qy, mode)
        self.qd = road_distance(qx, qy, roads)
        self.qlogw = np.log(self.qw)
        self.prior = prior
        self.u = None  # warm start
        self.nfact = 0
        self._vkey = None

    # -- pieces -------------------------------------------------------------
    @staticmethod
    def unpack(theta):
        return np.exp(theta[0]), np.exp(theta[1]), np.exp(theta[2]), theta[3]

    def qscale(self, kappa, sigma):
        return self.lat.h ** 2 / (4.0 * np.pi * kappa ** 2 * sigma ** 2)

    def apply_L(self, S, kappa):
        return kappa ** 2 * S + self.lat.apply_P(S)

    def logdetQ(self, kappa, sigma):
        return self.lat.N * np.log(self.qscale(kappa, sigma)) + 2.0 * np.log(kappa ** 2 + self.lat.lam).sum()

    def init_u(self):
        S = np.zeros(self.lat.N)
        return [S, float(self.z.mean()), float(np.log(self.nobs / SITE ** 2)), 0.0]

    def variances(self, theta):
        """interpolation-error variances at the samples and quadrature points."""
        key = (float(theta[0]), float(theta[1]))
        if self._vkey != key:
            kappa, sigma = np.exp(theta[0]), np.exp(theta[1])
            if self.correct:
                kh = kappa * self.lat.h
                self._vobs = sigma ** 2 * self.obs.vtilde(kh)
                self._vq = sigma ** 2 * self.quad.vtilde(kh)
            else:
                self._vobs = np.zeros(self.nobs)
                self._vq = np.zeros(self.quad.npts)
            self._vkey = key
        return self._vobs, self._vq

    def loglik_parts(self, theta, S, mu, al, ga):
        """joint log density of data and latent, without the theta-only terms."""
        kappa, sigma, tau, beta = self.unpack(theta)
        vo, vq = self.variances(theta)
        AS = self.A @ S
        prec = 1.0 / (tau ** 2 + vo)
        r = self.z - mu - AS - beta * vo
        eta = al + beta * (self.quad.A @ S) + ga * self.qd + (0.5 * beta ** 2) * vq + self.qlogw
        m = np.exp(np.minimum(eta, 60.0))
        LS = self.apply_L(S, kappa)
        c = self.qscale(kappa, sigma)
        val = (-0.5 * (prec * r) @ r + self.nobs * al + beta * AS.sum() + ga * self.dsum
               - m.sum() - 0.5 * c * (LS @ LS) - 0.5 * GAMMA_PREC * ga * ga)
        return val, r, m, LS, c, prec

    def theta_terms(self, theta):
        """theta-only terms of the joint log density."""
        kappa, sigma, tau, beta = self.unpack(theta)
        vo, vq = self.variances(theta)
        return (-0.5 * np.log(tau ** 2 + vo).sum() + 0.5 * beta ** 2 * vo.sum()
                + 0.5 * self.logdetQ(kappa, sigma))

    def grad(self, theta, S, mu, al, ga):
        """value and gradient of the joint log density wrt (S, mu, alpha, gamma)."""
        kappa, sigma, tau, beta = self.unpack(theta)
        val, r, m, LS, c, prec = self.loglik_parts(theta, S, mu, al, ga)
        pr = prec * r
        gS = (np.asarray(self.At @ pr).ravel() + beta * self.cnt
              - beta * np.asarray(self.quad.At @ m).ravel() - c * self.apply_L(LS, kappa))
        gb = np.array([pr.sum(), self.nobs - m.sum(), self.dsum - m @ self.qd - GAMMA_PREC * ga])
        return val, gS, gb, m, prec

    def factor(self, theta, m, prec):
        kappa, sigma, tau, beta = self.unpack(theta)
        lat = self.lat
        N = lat.N
        c = self.qscale(kappa, sigma)
        # Fortran order: LAPACK factorises in place, BLAS solves without copies
        ab = np.zeros((lat.bw + 1, N), order="F")
        c1 = 2.0 * c * kappa ** 2
        for k in lat.offsets:
            ab[k, :N - k] = c1 * lat.P_b[k] + c * lat.P2_b[k]
        ab[0] += c * kappa ** 4
        self.obs.band_add(ab, prec)
        self.quad.band_add(ab, beta ** 2 * m)
        cb = sla.cholesky_banded(ab, lower=True, overwrite_ab=True, check_finite=False)
        self.nfact += 1
        return cb

    def newton(self, theta, u0=None, tol=1e-9, maxit=80):
        """posterior mode of u = (S, mu, alpha, gamma) for fixed theta.
        returns dict with mode, factorisation and Laplace log marginal."""
        theta = np.asarray(theta, float)
        kappa, sigma, tau, beta = self.unpack(theta)
        lat = self.lat
        N = lat.N
        if u0 is None:
            u0 = self.u if self.u is not None else self.init_u()
        S, mu, al, ga = u0[0].copy(), u0[1], u0[2], u0[3]
        val, gS, gb, m, prec = self.grad(theta, S, mu, al, ga)
        if not np.isfinite(val):
            S, mu, al, ga = self.init_u()
            val, gS, gb, m, prec = self.grad(theta, S, mu, al, ga)
        dq = self.qd
        qAt = self.quad.At
        Atp = np.asarray(self.At @ prec).ravel()
        ok = False
        cb = W = sol = None
        for it in range(maxit):
            cb = W = sol = None  # release the previous factor before building the next
            cb = self.factor(theta, m, prec)
            B = np.empty((N, 3))
            B[:, 0] = Atp
            B[:, 1] = beta * np.asarray(qAt @ m).ravel()
            B[:, 2] = beta * np.asarray(qAt @ (m * dq)).ravel()
            D = np.array([[prec.sum(), 0.0, 0.0],
                          [0.0, m.sum(), m @ dq],
                          [0.0, m @ dq, m @ (dq * dq) + GAMMA_PREC]])
            sol = sla.cho_solve_banded((cb, True), np.column_stack([gS, B]), check_finite=False)
            W = sol[:, 1:]
            Sch = D - B.T @ W
            db = np.linalg.solve(Sch, gb - B.T @ sol[:, 0])
            dS = sol[:, 0] - W @ db
            dec = gS @ dS + gb @ db
            if dec < tol:
                ok = True
                break
            step = 1.0
            while True:
                S1 = S + step * dS
                mu1, al1, ga1 = mu + step * db[0], al + step * db[1], ga + step * db[2]
                val1, gS1, gb1, m1, prec = self.grad(theta, S1, mu1, al1, ga1)
                if np.isfinite(val1) and val1 >= val + 1e-4 * step * dec:
                    break
                step *= 0.5
                if step < 1e-10:
                    break
            if step < 1e-10:
                break
            S, mu, al, ga, val, gS, gb, m = S1, mu1, al1, ga1, val1, gS1, gb1, m1
        logdetH = 2.0 * np.log(cb[0]).sum() + np.linalg.slogdet(Sch)[1]
        lml = val + self.theta_terms(theta) - 0.5 * logdetH
        if self.prior is not None:
            lml += self.prior(theta)
        return dict(S=S, mu=mu, al=al, ga=ga, cb=cb, W=W, Sch=Sch, lml=lml, val=val, m=m,
                    converged=ok, iters=it, theta=theta.copy())

    def neg_lml(self, theta, keep=True, tol=1e-7):
        theta = np.asarray(theta, float)
        if (abs(theta[0]) > 6 or abs(theta[1]) > 6 or abs(theta[2]) > 8 or abs(theta[3]) > 12):
            return 1e12
        try:
            res = self.newton(theta, tol=tol)
        except (sla.LinAlgError, np.linalg.LinAlgError, FloatingPointError, ValueError):
            return 1e12
        if not np.isfinite(res["lml"]):
            return 1e12
        if keep:
            self.u = [res["S"], res["mu"], res["al"], res["ga"]]
        return -res["lml"]


# ----------------------------------------------------------------------------
# whitened coordinates around the Laplace approximation and split HMC
# ----------------------------------------------------------------------------
class Whitened:
    """u = mode + J zeta with J J^T = H^-1; zeta ~ N(0, I) under the Laplace
    approximation.  delta(zeta) = log target - log reference."""

    def __init__(self, mod, res):
        self.mod = mod
        self.res = res
        self.theta = res["theta"]
        self.Lb = np.linalg.cholesky(res["Sch"])
        self.cb = res["cb"]
        self.W = res["W"]
        self.bw = mod.lat.bw
        self.N = mod.lat.N
        self.base = res["val"]

    def to_u(self, zeta):
        zS, zb = zeta[:self.N], zeta[self.N:]
        b = sla.solve_triangular(self.Lb.T, zb, lower=False, check_finite=False)
        v = blas.dtbsv(self.bw, self.cb, zS, lower=1, trans=1)
        r = self.res
        return r["S"] + v - self.W @ b, r["mu"] + b[0], r["al"] + b[1], r["ga"] + b[2]

    def delta(self, zeta):
        S, mu, al, ga = self.to_u(zeta)
        val = self.mod.loglik_parts(self.theta, S, mu, al, ga)[0]
        return val - self.base + 0.5 * (zeta @ zeta), (S, mu, al, ga)

    def delta_grad(self, zeta):
        S, mu, al, ga = self.to_u(zeta)
        val, gS, gb, _, _ = self.mod.grad(self.theta, S, mu, al, ga)
        gzS = blas.dtbsv(self.bw, self.cb, gS, lower=1, trans=0)
        gzb = sla.solve_triangular(self.Lb, gb - self.W.T @ gS, lower=True, check_finite=False)
        g = np.concatenate([gzS, gzb]) + zeta
        return val - self.base + 0.5 * (zeta @ zeta), g, (S, mu, al, ga)


def split_hmc(wh, nsamp, rng, eps=0.6, warm=30, target=0.8, thin=1, zeta0=None, callback=None,
              adapt=True):
    """HMC for the density N(zeta; 0, I) exp(delta(zeta)) with exact Gaussian
    flow (rotation) and kicks from grad delta."""
    D = wh.N + 3
    zeta = rng.standard_normal(D) if zeta0 is None else zeta0.copy()
    d, g, u = wh.delta_grad(zeta)
    acc_hist = []
    ngrad = 1
    out = []
    log_eps = np.log(eps)
    for it in range(warm + nsamp * thin):
        eps_it = min(np.exp(log_eps), 1.2) * rng.uniform(0.85, 1.15)
        total = rng.uniform(0.35, 0.65) * np.pi
        L = max(1, int(np.ceil(total / eps_it)))
        e = total / L
        p = rng.standard_normal(D)
        z1, p1, g1, d1, u1 = zeta, p, g, d, u
        ce, se = np.cos(e), np.sin(e)
        ok = True
        for l in range(L):
            p1 = p1 + 0.5 * e * g1
            z1, p1 = ce * z1 + se * p1, -se * z1 + ce * p1
            d1, g1, u1 = wh.delta_grad(z1)
            ngrad += 1
            if not np.isfinite(d1):
                ok = False
                break
            p1 = p1 + 0.5 * e * g1
        if ok:
            h1 = 0.5 * (z1 @ z1) + 0.5 * (p1 @ p1) - d1
            h0 = 0.5 * (zeta @ zeta) + 0.5 * (p @ p) - d
            a = float(np.exp(min(0.0, h0 - h1)))
        else:
            a = 0.0
        if rng.uniform() < a:
            zeta, g, d, u = z1, g1, d1, u1
        acc_hist.append(a)
        if adapt and it < warm:
            log_eps += (a - target) * 0.5 / np.sqrt(it + 1.0)
        if it >= warm and (it - warm) % thin == 0:
            out.append((zeta.copy(), d))
            if callback is not None:
                callback(zeta, d, u)
    return out, np.array(acc_hist), ngrad, float(np.exp(log_eps))
