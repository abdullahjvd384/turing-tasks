"""Mixture dynamic-discrete-choice MLE with exact gradients (tyre replacement).

States x = 0..X-1 (x = X-1 forces replacement). Parameters: beta (bounded), sigma, monotone piecewise-linear
keep cost c (c(0) = 0), replacement costs on a fixed grid R_k with free weights (or one free R: homogeneous).
"""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, expit


class Model:
    def __init__(self, X, F, Rgrid=None, knots=None, beta=None, blo=0.90, bhi=0.995, anticip="announced",
                 init="stationary", homog=False, cform="free", nfree=0):
        self.X, self.F = X, F
        self.B = np.tile(F[0], (X, 1))                     # replacement transition rows
        nfree = 1 if homog else nfree
        self.nfree = nfree
        self.homog = nfree > 0
        self.Rgrid = None if self.homog else np.asarray(Rgrid, float)
        self.K = nfree if self.homog else len(self.Rgrid)
        self.beta_fixed = beta
        self.blo, self.bhi = blo, bhi
        self.anticip, self.init, self.cform = anticip, init, cform
        if cform == "free":
            knots = np.asarray(knots if knots is not None else np.arange(0, X - 1, 2).tolist() + [X - 2])
            self.knots = knots
            J = len(knots) - 1
            M = np.zeros((X, J))                               # c(x) = sum_j M[x, j] * slope_j
            for x in range(X):
                for j in range(J):
                    M[x, j] = np.clip(min(x, X - 2) - knots[j], 0, knots[j + 1] - knots[j])
            self.M = M
            self.J = J
        else:                                                  # quadratic: c = a x + b x^2
            xs = np.minimum(np.arange(X), X - 2).astype(float)
            self.M = np.stack([xs, xs ** 2], 1)
            self.J = 2
        nb = 0 if beta is not None else 1
        self.ib = slice(0, nb)
        self.isig = nb
        self.ic = slice(nb + 1, nb + 1 + self.J)
        self.nstruct = nb + 1 + self.J
        self.ntheta = self.nstruct + (2 * nfree - 1 if self.homog else self.K - 1)

    # ---------------- parameters ----------------
    def unpack(self, th):
        if self.beta_fixed is None:
            s = expit(th[0])
            beta = self.blo + (self.bhi - self.blo) * s
            dbeta = (self.bhi - self.blo) * s * (1 - s)
        else:
            beta, dbeta = self.beta_fixed, 0.0
        sig = np.exp(th[self.isig])
        slopes = np.exp(th[self.ic])
        c = self.M @ slopes
        if self.homog:
            R = np.exp(th[self.nstruct:self.nstruct + self.nfree])
            a = np.concatenate([[0.0], th[self.nstruct + self.nfree:]])
            w = np.exp(a - logsumexp(a))
        else:
            R = self.Rgrid
            a = np.concatenate([[0.0], th[self.nstruct:]])
            w = np.exp(a - logsumexp(a))
        return beta, dbeta, sig, slopes, c, R, w

    def init_theta(self, sigma0=50.0, R0=600.0):
        th = np.zeros(self.ntheta)
        if self.beta_fixed is None:
            th[0] = 0.0
        th[self.isig] = np.log(sigma0)
        th[self.ic] = np.log(2.0) if self.cform == "free" else [np.log(2.0), np.log(0.05)]
        if self.homog:
            th[self.nstruct:self.nstruct + self.nfree] = np.log(R0) + np.linspace(-0.4, 0.4, self.nfree) * (self.nfree > 1)
        return th

    # ---------------- dynamic programme with derivatives ----------------
    def _du(self, th, sig, slopes, c, R, bvec):
        """flow utilities u0 (X,), u1 (K,X) and their derivatives wrt structural params (X,P), (K,X,P)"""
        X, K, P = self.X, self.K, self.nstruct
        u0 = -c / sig
        u1 = -(R[:, None] - bvec[None, :]) / sig
        du0 = np.zeros((X, P)); du1 = np.zeros((K, X, P))
        du0[:, self.isig] = -u0
        du1[:, :, self.isig] = -u1
        du0[:, self.ic] = -self.M * slopes[None, :] / sig
        return u0, u1, du0, du1

    def _step(self, V, dV, u0, u1, du0, du1, beta, dbeta):
        """Bellman step from next-period V (K,X), dV (K,X,P): returns V_t, dV_t, p_t, dp_t"""
        F = self.F
        EV = V @ F.T                                      # (K,X)
        dEV = np.einsum("xy,kyp->kxp", F, dV)
        v0 = u0[None, :] + beta * EV
        v1 = u1 + beta * EV[:, :1]
        v0[:, -1] = -np.inf
        m = np.maximum(v0, v1)
        Vt = m + np.log(np.exp(v0 - m) + np.exp(v1 - m))
        p = np.exp(v1 - Vt)
        dv0 = du0[None] + beta * dEV
        dv1 = du1 + beta * dEV[:, :1, :]
        if self.beta_fixed is None:
            dv0[:, :, 0] += dbeta * EV
            dv1[:, :, 0] += dbeta * EV[:, :1]
        dv0[:, -1, :] = 0.0
        dVt = (1 - p)[:, :, None] * dv0 + p[:, :, None] * dv1
        dp = (p * (1 - p))[:, :, None] * (dv1 - dv0)
        return Vt, dVt, p, dp

    def stationary(self, th, bvec=None, V0=None, grad=True):
        beta, dbeta, sig, slopes, c, R, w = self.unpack(th)
        X, K, P = self.X, self.K, self.nstruct
        bvec = np.zeros(X) if bvec is None else bvec
        u0, u1, du0, du1 = self._du(th, sig, slopes, c, R, bvec)
        V = np.zeros((K, X)) if V0 is None else V0.copy()
        I = np.eye(X)
        F, B = self.F, self.B
        for it in range(80):
            EV = V @ F.T
            v0 = u0[None, :] + beta * EV
            v1 = u1 + beta * EV[:, :1]
            v0[:, -1] = -np.inf
            mm = np.maximum(v0, v1)
            TV = mm + np.log(np.exp(v0 - mm) + np.exp(v1 - mm))
            p = np.exp(v1 - TV)
            err = np.abs(TV - V).max()
            Pm = F[None] + p[:, :, None] * (B - F)[None]   # (K,X,X)
            if err < 1e-11:
                V = TV
                break
            V = V - np.linalg.solve(I[None] - beta * Pm, (V - TV)[:, :, None])[:, :, 0]
        EV = V @ F.T
        v0 = u0[None, :] + beta * EV
        v1 = u1 + beta * EV[:, :1]
        v0[:, -1] = -np.inf
        mm = np.maximum(v0, v1)
        V = mm + np.log(np.exp(v0 - mm) + np.exp(v1 - mm))
        p = np.exp(v1 - V)
        Pm = F[None] + p[:, :, None] * (B - F)[None]
        if not grad:
            return V, p, Pm, None, None
        rhs = (1 - p)[:, :, None] * du0[None] + p[:, :, None] * du1
        if self.beta_fixed is None:
            rhs[:, :, 0] += dbeta * np.einsum("kxy,ky->kx", Pm, V)
        dV = np.linalg.solve(I[None] - beta * Pm, rhs)     # (K,X,P)
        # derivative of p
        EVd = np.einsum("xy,kyp->kxp", F, dV)
        dv0 = du0[None] + beta * EVd
        dv1 = du1 + beta * EVd[:, :1, :]
        if self.beta_fixed is None:
            dv0[:, :, 0] += dbeta * EV
            dv1[:, :, 0] += dbeta * EV[:, :1]
        dv0[:, -1, :] = 0.0
        dp = (p * (1 - p))[:, :, None] * (dv1 - dv0)
        return V, p, Pm, dV, dp

    def window(self, th, V0, dV0, bonuses):
        """CCPs (and derivatives) for the months of an announced programme, in calendar order"""
        beta, dbeta, sig, slopes, c, R, w = self.unpack(th)
        V, dV = V0, dV0
        out = []
        for b in bonuses[::-1]:
            u0, u1, du0, du1 = self._du(th, sig, slopes, c, R, b)
            V, dV, p, dp = self._step(V, dV, u0, u1, du0, du1, beta, dbeta)
            out.append((p, dp))
        return out[::-1]

    def stat_dist(self, Pm, p=None, dp=None):
        """stationary distributions pi (K,X) and derivatives (K,X,P) of the chains Pm (K,X,X)"""
        K, X = Pm.shape[:2]
        pis = np.empty((K, X))
        dpis = None if dp is None else np.empty((K, X, dp.shape[2]))
        ones = np.ones(X)
        for k in range(K):
            A = np.vstack([Pm[k].T - np.eye(X), ones])
            rhs = np.zeros(X + 1); rhs[-1] = 1
            pi = np.linalg.lstsq(A, rhs, rcond=None)[0]
            pi = np.clip(pi, 1e-300, None); pi /= pi.sum()
            pis[k] = pi
            if dp is not None:
                Z = np.linalg.inv(np.eye(X) - Pm[k] + np.outer(ones, pi))
                # dP = diag(dp) (B - F): pi' dP = sum_x pi_x dp_x (B - F)[x]
                BF = self.B - self.F
                dpis[k] = (np.einsum("x,xp,xy->yp", pi, dp[k], BF).T @ Z).T
        return pis, dpis


class Fit:
    """Holds a dataset's sufficient statistics and fits a Model by L-BFGS with exact gradients."""

    def __init__(self, model, x, d, prog):
        self.m = model
        X = model.X
        N, T = x.shape
        self.N = N
        A, E = prog["A"], prog["E"]
        self.prog = prog
        out = np.ones(T, bool); out[A:E + 1] = False
        idx = np.arange(N)
        self.n1 = np.zeros((N, X)); self.n0 = np.zeros((N, X))
        for t in np.where(out)[0]:
            np.add.at(self.n1, (idx, x[:, t]), d[:, t])
            np.add.at(self.n0, (idx, x[:, t]), 1 - d[:, t])
        self.xw = x[:, A:E + 1]; self.dw = d[:, A:E + 1]
        self.x0 = x[:, 0]
        self.bonuses = [prog_bonus(prog, t, X) for t in range(A, E + 1)]
        if model.anticip == "surprise":
            self.bon_s = [prog_bonus(prog, t, X) for t in range(prog["S"], E + 1)]
        self._V0 = None

    def value_and_grad(self, th):
        m = self.m
        V0, p0, Pm, dV0, dp0 = m.stationary(th, V0=self._V0)
        self._V0 = V0
        if m.anticip == "announced":
            wp = m.window(th, V0, dV0, self.bonuses)
        elif m.anticip == "surprise":
            nb = len(self.bonuses) - len(self.bon_s)
            wp = [(p0, dp0)] * nb + m.window(th, V0, dV0, self.bon_s)
        else:
            raise ValueError(m.anticip)
        tiny = 1e-300
        lp1 = np.log(np.maximum(p0, tiny)); lp0 = np.log(np.maximum(1 - p0, tiny))
        LL = self.n1 @ lp1.T + self.n0 @ lp0.T
        wlog = []
        for j, (pj, dpj) in enumerate(wp):
            pr = pj[:, self.xw[:, j]]
            dj = self.dw[:, j][None, :]
            LL += np.where(dj == 1, np.log(np.maximum(pr, tiny)), np.log(np.maximum(1 - pr, tiny))).T
        if m.init == "stationary":
            pis, dpis = m.stat_dist(Pm, p0, dp0)
            LL += np.log(pis[:, self.x0]).T
        beta, dbeta, sig, slopes, c, R, w = m.unpack(th)
        lw = np.log(w)
        Lt = LL + lw[None, :]
        lse = logsumexp(Lt, axis=1)
        q = np.exp(Lt - lse[:, None])                        # posterior (N,K)
        ll = lse.sum()
        # gradient, structural part: aggregate statistics by (k, x)
        K, X = m.K, m.X
        S1 = q.T @ self.n1; S0 = q.T @ self.n0               # (K,X)
        coef = S1 / np.maximum(p0, tiny) - S0 / np.maximum(1 - p0, tiny)
        coef[:, -1] = 0.0
        g = np.einsum("kx,kxp->p", coef, dp0)
        for j, (pj, dpj) in enumerate(wp):
            xj = self.xw[:, j]; dj = self.dw[:, j]
            pr = pj[:, xj]                                    # (K,N)
            cj = np.where(dj[None, :] == 1, 1 / np.maximum(pr, tiny), -1 / np.maximum(1 - pr, tiny)) * q.T
            cj[:, xj == X - 1] = 0.0
            A = np.zeros((K, X))
            for k in range(K):
                A[k] = np.bincount(xj, weights=cj[k], minlength=X)
            g += np.einsum("kx,kxp->p", A, dpj)
        if m.init == "stationary":
            C0 = np.zeros((K, X))
            for k in range(K):
                C0[k] = np.bincount(self.x0, weights=q[:, k], minlength=X)
            g += np.einsum("kx,kxp->p", C0 / pis, dpis)
        grad = np.zeros(m.ntheta)
        grad[:m.nstruct] = g
        if m.homog:
            for j in range(m.nfree):          # log R_j by finite differences
                grad[m.nstruct + j] = self._fd_R(th, ll, m.nstruct + j)
            grad[m.nstruct + m.nfree:] = (q.sum(0) - self.N * w)[1:]
        else:
            grad[m.nstruct:] = (q.sum(0) - self.N * w)[1:]
        self.post = q
        return -ll, -grad

    def _fd_R(self, th, ll, i, h=1e-5):
        t2 = th.copy(); t2[i] += h
        saved = self._V0
        f2, _ = self._value_only(t2)
        self._V0 = saved
        return (-f2 - ll) / h

    def _value_only(self, th):
        m = self.m
        V0, p0, Pm, _, _ = m.stationary(th, V0=self._V0, grad=False)
        dummy = np.zeros(V0.shape + (m.nstruct,))
        if m.anticip == "announced":
            wp = m.window(th, V0, dummy, self.bonuses)
        else:
            nb = len(self.bonuses) - len(self.bon_s)
            wp = [(p0, None)] * nb + m.window(th, V0, dummy, self.bon_s)
        tiny = 1e-300
        LL = self.n1 @ np.log(np.maximum(p0, tiny)).T + self.n0 @ np.log(np.maximum(1 - p0, tiny)).T
        for j, (pj, _) in enumerate(wp):
            pr = pj[:, self.xw[:, j]]
            LL += np.where(self.dw[:, j][None, :] == 1, np.log(np.maximum(pr, tiny)),
                           np.log(np.maximum(1 - pr, tiny))).T
        if m.init == "stationary":
            pis, _ = m.stat_dist(Pm)
            LL += np.log(pis[:, self.x0]).T
        w = m.unpack(th)[6]
        return -logsumexp(LL + np.log(w)[None, :], axis=1).sum(), None

    def fit(self, th0=None, maxiter=2000):
        th0 = self.m.init_theta() if th0 is None else th0
        r = minimize(self.value_and_grad, th0, jac=True, method="L-BFGS-B",
                     options={"maxiter": maxiter, "maxfun": 4 * maxiter, "ftol": 1e-12, "gtol": 1e-6})
        self.value_and_grad(r.x)
        self.theta, self.nll, self.res = r.x, r.fun, r
        return r

    def predict(self, scenarios):
        """relative change of the fleet's long-run replacement rate per scenario (posterior-weighted vans)"""
        m = self.m
        X = m.X

        def fleet(b):
            V, p, Pm, _, _ = m.stationary(self.theta, bvec=b, grad=False)
            pis, _ = m.stat_dist(Pm)
            r = (pis * p).sum(1)
            return (self.post @ r).mean()
        base = fleet(None)
        return base, [fleet(scen_bonus(s, X)) / base - 1 for s in scenarios]


def tread(X):
    return 8.0 - 0.2 * np.arange(X)


def prog_bonus(prog, t, X):
    if prog["S"] <= t <= prog["E"]:
        return prog["amount"] * (tread(X) <= prog["max_tread"] + 1e-9)
    return np.zeros(X)


def scen_bonus(s, X):
    return s["amount"] * (tread(X) <= s["max_tread"] + 1e-9)
