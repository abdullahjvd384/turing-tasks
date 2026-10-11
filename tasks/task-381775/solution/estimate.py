"""Reference estimator: site-average log-concentration and exceeded area under preferential sampling.

Model (stated in the task):
  field          F(x) = mu + S(x), S zero-mean stationary Gaussian, Matern covariance, smoothness 1:
                 C(h) = sig2 (h / phi) K_1(h / phi)
  locations      inhomogeneous Poisson process, log-intensity alpha + beta S(x) + gamma d(x),
                 d = distance to the nearest road
  values         Y_i = F(x_i) + N(0, tau^2)
  targets        site_mean   = average of F over the site
                 exceed_frac = fraction of the site area where F > t (t = the site's action level)

Method. The locations carry information about the field (few samples = low contamination), so locations
and values are modelled jointly (Diggle, Menezes & Su 2010). The field is rough relative to the site
(correlation ranges of a few hundred metres), so it is represented on a fine grid (spacing 0.1 km, plus
a 1.25 km buffer beyond the site to keep boundary effects out): ~15,000 latent values. Dense covariance
algebra is impossible at that size within the time limit; the Matern(1) field in 2-D is exactly the
solution of the SPDE (kappa^2 - Laplacian) S = W / tau_s (Lindgren, Rue & Lindstrom 2011), whose
discretisation has a SPARSE precision matrix Q = c K'K, K = kappa^2 I + L (L the 5-point Laplacian,
Neumann boundary), kappa = 1/phi; c is set so that the marginal variance in the site equals sig2, and
log det K is exact from the separable eigenvalues of the Neumann Laplacian.

  * values: Y_i = mu + off + (A s)_i + eps, A = bilinear interpolation of the grid to the sample point;
  * point process: log-intensity alpha + beta s_j + gamma d_j at the grid nodes inside the site, the
    intensity integral by node quadrature, and alpha + beta (A s)_i + gamma d(x_i) at the samples;
  * latent w = (s, mu, alpha, gamma), Gaussian prior on s, flat priors on the fixed effects; Newton's
    method for the posterior mode (concave: Poisson and Gaussian terms), sparse LU of the s-block with a
    Schur complement for the fixed effects; Laplace approximation of the marginal likelihood, maximised
    over (log sig2, log phi, log tau, beta) by L-BFGS-B.

Two corrections matter:
  * size bias: within the area a grid node represents, a sample sits preferentially where S is locally
    high (intensity ~ exp(beta S)), so its field value exceeds the node interpolation by about
    beta * Var(S(x) | nodes); this conditional variance is computed exactly from the Matern covariance
    and added to the mean of every value (off);
  * posterior expectations, not the mode: in sparsely sampled (low) areas the posterior of S has a long
    lower tail, so the mode overstates the field there. Both targets use the third-order (skewness)
    corrected mean  delta = -1/2 H^-1 sum_j lambda_j Var(eta_j) l_j  (eta_j the log-intensity at node j,
    l_j its gradient in w; the Poisson term is the only non-quadratic one), with the marginal variances
    from 120 perturbation draws x = H^-1 g, g ~ N(0, H) (fixed seed: deterministic output), and
    exceed_frac = sum_j w_j Phi((F_j - t) / sd_j) over the grid nodes in the site.

usage: python3 estimate.py --data-dir DIR --output FILE.json
"""
import os

# The run gets 2 CPUs. Pin the BLAS thread count explicitly: an unpinned BLAS sizes its pool from the
# host's core count, and an oversubscribed pool makes linear algebra orders of magnitude slower.
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")

import argparse
import csv
import json
import time

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.optimize import minimize
from scipy.special import kv, ndtr

SITE = 10.0      # the site is [0, SITE] x [0, SITE] km
H = 0.1          # grid spacing (km)
BUFFER = 1.25    # grid extends this far beyond the site (km)
NDRAW = 120      # perturbation draws for the posterior variances
SEED = 20261011
FIT_BUDGET = 360.0   # seconds for the hyperparameter search; the best point so far is used after that
BOUNDS = [(np.log(0.05), np.log(7.0)), (np.log(0.15), np.log(3.0)), (np.log(0.02), 0.0), (-3.0, 4.0)]


def matern1(h, sig2, phi):
    h = np.asarray(h, float)
    out = np.full(h.shape, sig2)
    pos = h > 0
    r = h[pos] / phi
    out[pos] = sig2 * r * kv(1.0, r)
    return out


def load(data_dir):
    xs, ys, vals = [], [], []
    with open(os.path.join(data_dir, "samples.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            xs.append(float(row["x_km"]))
            ys.append(float(row["y_km"]))
            vals.append(float(row["log_conc"]))
    roads = {}
    with open(os.path.join(data_dir, "roads.csv"), newline="") as fh:
        for row in csv.DictReader(fh):
            roads.setdefault(row["road_id"], []).append((int(row["vertex"]), float(row["x_km"]), float(row["y_km"])))
    polylines = [np.array([(x, y) for _, x, y in sorted(v)]) for v in roads.values()]
    with open(os.path.join(data_dir, "site.json")) as fh:
        level = float(json.load(fh)["log_action_level"])
    return np.array(xs), np.array(ys), np.array(vals), polylines, level


def road_distance(P, roads):
    best = np.full(P.shape[0], np.inf)
    for R in roads:
        for a, b in zip(R[:-1], R[1:]):
            ab = b - a
            t = np.clip(((P - a) @ ab) / (ab @ ab), 0.0, 1.0)
            q = a + t[:, None] * ab
            best = np.minimum(best, np.hypot(*(P - q).T))
    return best


def subgrid_var_fraction(phi, h, nsub=5):
    """mean over points x in a grid cell of Var(S(x) | S at the 4 x 4 surrounding nodes) / sig2."""
    nodes = np.array([(i * h, j * h) for i in range(-1, 3) for j in range(-1, 3)])
    Dn = np.sqrt(((nodes[:, None, :] - nodes[None, :, :]) ** 2).sum(-1))
    Ci = np.linalg.inv(matern1(Dn, 1.0, phi) + 1e-10 * np.eye(len(nodes)))
    tot = 0.0
    for a in (np.arange(nsub) + 0.5) / nsub:
        for b in (np.arange(nsub) + 0.5) / nsub:
            c = matern1(np.hypot(nodes[:, 0] - a * h, nodes[:, 1] - b * h), 1.0, phi)
            tot += 1.0 - c @ Ci @ c
    return tot / nsub ** 2


class SPDEModel:
    def __init__(self, x, y, v, roads, h=H, buf=BUFFER):
        self.h = h
        lo = -buf
        n1 = int(round((SITE + 2 * buf) / h)) + 1
        g = lo + h * np.arange(n1)
        N = n1 * n1
        self.n1, self.g, self.N = n1, g, N
        T = sp.diags([np.r_[1.0, 2.0 * np.ones(n1 - 2), 1.0], -np.ones(n1 - 1), -np.ones(n1 - 1)], [0, -1, 1])
        I1 = sp.identity(n1)
        self.L = ((sp.kron(T, I1) + sp.kron(I1, T)) / h ** 2).tocsc()
        self.eigT = 2.0 - 2.0 * np.cos(np.pi * np.arange(n1) / n1)        # Neumann eigenvalues of T
        fx, fy = (x - lo) / h, (y - lo) / h
        ix, iy = np.clip(fx.astype(int), 0, n1 - 2), np.clip(fy.astype(int), 0, n1 - 2)
        tx, ty = fx - ix, fy - iy
        rows = np.repeat(np.arange(x.size), 4)
        cols = np.c_[ix * n1 + iy, (ix + 1) * n1 + iy, ix * n1 + iy + 1, (ix + 1) * n1 + iy + 1].ravel()
        vals = np.c_[(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty].ravel()
        self.A = sp.csr_matrix((vals, (rows, cols)), shape=(x.size, N))
        self.AtA = (self.A.T @ self.A).tocsc()
        self.At1 = np.asarray(self.A.sum(0)).ravel()
        self.v, self.n = v, v.size
        wx = np.where((g >= -1e-9) & (g <= SITE + 1e-9), h, 0.0)          # trapezoid weights in the site
        wx[np.isclose(g, 0.0)] = h / 2
        wx[np.isclose(g, SITE)] = h / 2
        self.qw = np.outer(wx, wx).ravel()
        self.inside = self.qw > 0
        P = np.c_[np.repeat(g, n1), np.tile(g, n1)]
        self.has_g = bool(roads)
        self.d = road_distance(P, roads) if roads else np.zeros(N)
        self.dpts_sum = road_distance(np.c_[x, y], roads).sum() if roads else 0.0
        mid = int(np.argmin(np.abs(g - SITE / 2)))
        self.centre = mid * n1 + mid
        self.s = np.zeros(N)
        self.fe = np.array([v.mean(), np.log(x.size / SITE ** 2), 0.0])
        self.fe0 = self.fe.copy()
        self.off = 0.0
        self._qcache, self._vsub = {}, {}

    # ------------------------------------------------------------------ prior and likelihood
    def prior(self, s2, phi):
        if phi not in self._qcache:
            k2 = 1.0 / phi ** 2
            K = (k2 * sp.identity(self.N) + self.L).tocsc()
            KtK = (K.T @ K).tocsc()
            e = np.zeros(self.N)
            e[self.centre] = 1.0
            var1 = spla.spsolve(KtK, e)[self.centre]           # marginal variance in the site for c = 1
            lam = (self.eigT[:, None] + self.eigT[None, :]) / self.h ** 2
            self._qcache = {phi: (K, KtK, var1, np.log(k2 + lam).sum())}
        K, KtK, var1, logdetK = self._qcache[phi]
        c = var1 / s2
        return c * KtK, self.N * np.log(c) + 2.0 * logdetK, K, c

    def set_offset(self, s2, phi, beta):
        if phi not in self._vsub:
            self._vsub = {phi: subgrid_var_fraction(phi, self.h)}
        self.off = beta * s2 * self._vsub[phi]

    def _full(self, fe):
        return fe if self.has_g else np.r_[fe[:2], 0.0]

    def _f(self, s, fe, Q, beta, tau):
        mu, al, ga = fe
        e = self.qw * np.exp(np.minimum(al + beta * s + ga * self.d, 50.0))
        As = self.A @ s
        r = self.v - mu - self.off - As
        pp = al * self.n + beta * As.sum() + ga * self.dpts_sum - e[self.inside].sum()
        return -0.5 * s @ (Q @ s) + pp - 0.5 * (r @ r) / tau ** 2 - self.n * np.log(tau), e, r

    def _blocks(self, e, beta, tau, Q):
        Hss = (Q + sp.diags(beta ** 2 * e) + self.AtA / tau ** 2).tocsc()
        B = np.c_[self.At1 / tau ** 2, beta * e, beta * e * self.d]
        C = np.array([[self.n / tau ** 2, 0.0, 0.0],
                      [0.0, e.sum(), (e * self.d).sum()],
                      [0.0, (e * self.d).sum(), (e * self.d ** 2).sum()]])
        if not self.has_g:
            B, C = B[:, :2], C[:2, :2]
        return Hss, B, C

    # ------------------------------------------------------------------ mode and Laplace approximation
    def mode(self, th, iters=50):
        s2, phi, tau, beta = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
        Q, logdetQ, _, _ = self.prior(s2, phi)
        self.set_offset(s2, phi, beta)
        nfe = 2 + self.has_g
        s, fe = self.s.copy(), self.fe.copy()
        if not self.has_g:
            fe[2] = 0.0
        f, e, r = self._f(s, fe, Q, beta, tau)
        if not np.isfinite(f):
            s, fe = np.zeros(self.N), self.fe0.copy()
            f, e, r = self._f(s, fe, Q, beta, tau)
        for _ in range(iters):
            gs = -(Q @ s) + beta * self.At1 - beta * e + self.A.T @ r / tau ** 2
            gfe = np.array([r.sum() / tau ** 2, self.n - e.sum(), self.dpts_sum - (e * self.d).sum()])[:nfe]
            Hss, B, C = self._blocks(e, beta, tau, Q)
            lu = spla.splu(Hss)
            HiB, Hig = lu.solve(B), lu.solve(gs)
            Sc = C - B.T @ HiB + 1e-8 * np.eye(nfe)
            dfe = np.linalg.solve(Sc, gfe - B.T @ Hig)
            ds = Hig - HiB @ dfe
            dfe_full = self._full(np.r_[dfe, 0.0][:3] if nfe == 2 else dfe)
            t = 1.0
            while t > 1e-8:
                s_n, fe_n = s + t * ds, fe + t * dfe_full
                fn, en, rn = self._f(s_n, fe_n, Q, beta, tau)
                if fn >= f - 1e-10:
                    break
                t *= 0.5
            s, fe, f, e, r = s_n, fe_n, fn, en, rn
            if max(np.max(np.abs(t * ds)), np.max(np.abs(t * dfe))) < 1e-7:
                break
        Hss, B, C = self._blocks(e, beta, tau, Q)
        lu = spla.splu(Hss)
        Sc = C - B.T @ lu.solve(B) + 1e-8 * np.eye(nfe)
        sign, logdetSc = np.linalg.slogdet(Sc)
        val = f + 0.5 * logdetQ - 0.5 * (np.log(np.abs(lu.U.diagonal())).sum() + logdetSc)
        if sign <= 0 or not np.isfinite(val) or not np.all(np.isfinite(s)) or abs(fe[0] - self.v.mean()) > 10:
            raise FloatingPointError("degenerate mode")       # the warm start is left untouched
        self.s, self.fe, self._lu, self._B, self._Sc, self._e = s, fe, lu, B, Sc, e
        return val

    # ------------------------------------------------------------------ corrected posterior expectations
    def targets(self, th, level):
        s2, phi, tau, beta = np.exp(th[0]), np.exp(th[1]), np.exp(th[2]), th[3]
        _, _, K, c = self.prior(s2, phi)
        lu, B, Sc, e = self._lu, self._B, self._Sc, self._e
        nfe = 2 + self.has_g
        e_in = np.where(self.inside, e, 0.0)
        rng = np.random.default_rng(SEED)

        def Hinv(ps, pf):
            Hip = lu.solve(ps)
            dfe = np.linalg.solve(Sc, pf - B.T @ Hip)
            return Hip - lu.solve(B @ dfe), dfe
        X = np.zeros((NDRAW, self.N))
        XB = np.zeros((NDRAW, nfe))
        sq_e = np.sqrt(e_in)
        for k in range(NDRAW):                     # g ~ N(0, H) from its additive parts; x = H^-1 g
            z1 = rng.normal(size=self.N)
            z2 = rng.normal(size=self.N) * sq_e
            z3 = rng.normal(size=self.n) / tau
            ps = np.sqrt(c) * (K.T @ z1) + beta * z2 + self.A.T @ z3
            pf = np.array([z3.sum(), z2.sum(), (z2 * self.d).sum()])[:nfe]
            X[k], XB[k] = Hinv(ps, pf)
        var_F = ((X + XB[:, :1]) ** 2).mean(0)
        deta = beta * X + XB[:, 1:2] + (XB[:, 2:3] * self.d[None, :] if self.has_g else 0.0)
        lv = e_in * (deta ** 2).mean(0)
        gf = np.array([0.0, lv.sum(), (lv * self.d).sum()])[:nfe]
        ds, dfe = Hinv(-0.5 * beta * lv, -0.5 * gf)
        F = (self.fe[0] + dfe[0] + self.s + ds)[self.inside]
        sd = np.sqrt(np.maximum(var_F[self.inside], 1e-12))
        w = self.qw[self.inside] / self.qw[self.inside].sum()
        return float(w @ F), float(w @ ndtr((F - level) / sd))


class _Budget(Exception):
    pass


def estimate(x, y, v, roads, level):
    J = SPDEModel(x, y, v, roads)
    t0 = time.time()
    best = {"val": np.inf, "th": None}

    def obj(th):
        if time.time() - t0 > FIT_BUDGET and best["th"] is not None:
            raise _Budget
        try:
            val = -J.mode(th)
        except (np.linalg.LinAlgError, RuntimeError, ValueError, FloatingPointError):
            return 1e12
        if val < best["val"]:
            best.update(val=val, th=np.array(th, float))
        return val
    lo = np.array([b[0] for b in BOUNDS])
    hi = np.array([b[1] for b in BOUNDS])
    th0 = np.clip(np.array([np.log(0.8 * v.var() + 1e-3), np.log(0.6), np.log(0.25 * v.std() + 1e-3), 0.5]), lo, hi)
    try:
        minimize(obj, th0, method="L-BFGS-B", bounds=BOUNDS, options={"maxiter": 200, "eps": 1e-4, "ftol": 1e-7})
    except _Budget:
        pass
    J.s, J.fe = np.zeros(J.N), J.fe0.copy()
    J.mode(best["th"])
    return J.targets(best["th"], level)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    mean, frac = estimate(*load(a.data_dir))
    with open(a.output, "w") as fh:
        json.dump({"site_mean": round(mean, 6), "exceed_frac": round(frac, 6)}, fh)


if __name__ == "__main__":
    main()
