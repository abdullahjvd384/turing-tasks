"""Reference estimator for employment-state-dependence-misreported-panel (task 393545).

Model (as stated in the instruction): true employment state s_t in {0, 1} in months t = 0, ..., T - 1; for t >= 1
    P(s_t = 1 | alpha, W(t), x_t, earlier true states) = F(alpha + W(t) + beta x_t + gamma s_{t-1}),
F logistic, alpha a person effect of unspecified law, W a piecewise-constant stationary latent process of
unspecified form, x_t a randomised outreach indicator; stationary at month 0 given alpha. The reported state is
wrong with probabilities e0 = P(reported 1 | s = 0) and e1 = P(reported 0 | s = 1), independently across months;
in a random subset of person-months the true state is also recorded (verified).

Estimator: maximum likelihood in a flexible version of the stated class.
  * alpha: nonparametric, a discrete law with free weights and free support points (started on the integer grid
    -7, ..., 7);
  * W: a J = 6 state Markov chain with free levels and a free transition matrix within the stated class (every
    state keeps its level with probability at least 0.92), which approximates any such process. Without the
    restriction the chain uses fast-switching states that trade off with gamma and with misreporting;
  * the true state is latent: the hidden chain is (W state, true state), the emission of a month is
    P(reported | true state) times the indicator that a verified value, if any, equals the true state;
  * month 0: the exact stationary law of (W, s) given alpha, outreach averaged with its observed frequency;
  * e0, e1 free.
The likelihood is a scaled forward-backward recursion for every person and alpha point (the transition factorises:
W moves first, then the true state given the new W, so a month costs O(J^2)), maximised by EM (closed-form updates
of the alpha weights, the W transition matrix and e0, e1; a weighted logistic regression for the alpha points, the W
levels, beta and gamma that includes the stationary month-0 term), accelerated by SQUAREM, then polished by L-BFGS
on the exact log-likelihood (gradient by Fisher's identity): the likelihood is flat along the direction in which the
persistence of W and the state dependence trade off, where EM alone stops early. Two starts (fit_best). Output:
gamma, and delta = E[F(alpha + W + gamma) - F(alpha + W)] under the fitted alpha law and the stationary law of the
fitted chain.

usage: python3 estimate.py --data-dir <DIR> --output <FILE>
"""
import argparse
import json
import os

import numba as nb
import numpy as np
from scipy.optimize import minimize

J_STATES = 6
ALPHA_GRID = np.arange(-7.0, 7.01, 1.0)
MAX_ESTEPS = 160
STAY = 0.92        # stated: W keeps its value in every month with probability at least 0.92


def project_stay(PW):
    """Constrained multinomial maximum of each row: a diagonal below STAY is raised to STAY and the off-diagonal
    mass rescaled proportionally (the chain then lies in the stated class)."""
    P = PW.copy()
    for j in range(len(P)):
        if P[j, j] < STAY:
            off = P[j].copy(); off[j] = 0.0
            tot = off.sum()
            P[j] = off * ((1 - STAY) / tot) if tot > 0 else np.full(len(P), (1 - STAY) / max(len(P) - 1, 1))
            P[j, j] = STAY if len(P) > 1 else 1.0
    return P


def F(z):
    return 1.0 / (1.0 + np.exp(-z))


def stat_dist(P):
    n = P.shape[0]
    A = np.vstack([P.T - np.eye(n), np.ones(n)])
    b = np.zeros(n + 1); b[-1] = 1.0
    p = np.clip(np.linalg.lstsq(A, b, rcond=None)[0], 0, None)
    return p / p.sum()


@nb.njit(parallel=True, cache=True)
def estep(R, V, X, ag, lw, PW, b, g, e0, e1, pinit, keep, nch):
    """Forward-backward of every person over (W state j, true state a), for every alpha point k.

    pinit[k, j, a] = P(W_0 = j, s_0 = a | alpha_k). The emission of month t is P(R_t | a) times [V_t < 0 or V_t == a].
    Returns the log-likelihood and the expected sufficient statistics: posterior of (k, W_0, s_0), expected
    transitions to employed / not employed per cell (k, W state, outreach, previous true state), expected W
    transitions and expected (true state, report) counts. Persons are split into `nch` chunks processed in parallel,
    each with its own accumulators."""
    N, T1 = R.shape; K = ag.shape[0]; J = lw.shape[0]
    p1 = np.empty((K, J, 2, 2))
    for k in range(K):
        for j in range(J):
            for x in range(2):
                for ap in range(2):
                    p1[k, j, x, ap] = 1.0 / (1.0 + np.exp(-(ag[k] + lw[j] + b * x + g * ap)))
    em = np.empty((2, 2)); em[0, 0] = 1 - e0; em[0, 1] = e0; em[1, 0] = e1; em[1, 1] = 1 - e1
    LL = np.zeros(nch); P0 = np.zeros((nch, K, J, 2)); N1 = np.zeros((nch, K, J, 2, 2)); N0 = np.zeros((nch, K, J, 2, 2))
    CW = np.zeros((nch, J, J)); CM = np.zeros((nch, 2, 2))
    for c in nb.prange(nch):
        fa = np.empty((K, T1, J, 2)); ba = np.empty((T1, J, 2)); ck = np.empty((K, T1)); lk = np.empty(K)
        e = np.empty((T1, 2)); A = np.empty((J, 2)); B = np.empty((J, 2))
        for i in range(c, N, nch):
            for t in range(T1):
                for a in range(2):
                    ok = V[i, t] < 0 or V[i, t] == a
                    e[t, a] = em[a, R[i, t]] * ok          # zero where a verified value contradicts a
            for k in range(K):
                lk[k] = -1e300
                if not keep[k]:
                    continue
                tot = 0.0
                for j in range(J):
                    for a in range(2):
                        v = pinit[k, j, a] * e[0, a]; fa[k, 0, j, a] = v; tot += v
                if tot <= 0:
                    continue
                for j in range(J):
                    for a in range(2):
                        fa[k, 0, j, a] /= tot
                lsum = np.log(tot); ck[k, 0] = tot
                for t in range(1, T1):
                    x = X[i, t]
                    for j2 in range(J):
                        for ap in range(2):
                            acc = 0.0
                            for j in range(J):
                                acc += fa[k, t - 1, j, ap] * PW[j, j2]
                            A[j2, ap] = acc
                    tot = 0.0
                    for j2 in range(J):
                        q0 = p1[k, j2, x, 0]; q1 = p1[k, j2, x, 1]
                        v1 = (A[j2, 0] * q0 + A[j2, 1] * q1) * e[t, 1]
                        v0 = (A[j2, 0] * (1 - q0) + A[j2, 1] * (1 - q1)) * e[t, 0]
                        fa[k, t, j2, 1] = v1; fa[k, t, j2, 0] = v0; tot += v1 + v0
                    for j2 in range(J):
                        fa[k, t, j2, 0] /= tot; fa[k, t, j2, 1] /= tot
                    ck[k, t] = tot; lsum += np.log(tot)
                lk[k] = lsum
            m = lk.max(); z = 0.0
            for k in range(K):
                if lk[k] > -1e299:
                    z += np.exp(lk[k] - m)
            lli = m + np.log(z); LL[c] += lli
            for k in range(K):
                if lk[k] < -1e299:
                    continue
                wk = np.exp(lk[k] - lli)
                if wk < 1e-10:
                    continue
                for j in range(J):
                    ba[T1 - 1, j, 0] = 1.0; ba[T1 - 1, j, 1] = 1.0
                for t in range(T1 - 1, 0, -1):
                    x = X[i, t]; inv = 1.0 / ck[k, t]
                    for j2 in range(J):
                        for ap in range(2):
                            q = p1[k, j2, x, ap]
                            B[j2, ap] = q * e[t, 1] * ba[t, j2, 1] + (1 - q) * e[t, 0] * ba[t, j2, 0]
                    for j in range(J):
                        for ap in range(2):
                            acc = 0.0
                            for j2 in range(J):
                                acc += PW[j, j2] * B[j2, ap]
                            ba[t - 1, j, ap] = acc * inv
                    # pair statistics t-1 -> t
                    for j2 in range(J):
                        for ap in range(2):
                            acc = 0.0
                            for j in range(J):
                                acc += fa[k, t - 1, j, ap] * PW[j, j2]
                            A[j2, ap] = acc
                    w = wk * inv
                    for j in range(J):
                        for j2 in range(J):
                            q = 0.0
                            for ap in range(2):
                                q += fa[k, t - 1, j, ap] * B[j2, ap]
                            CW[c, j, j2] += w * PW[j, j2] * q
                    for j2 in range(J):
                        for ap in range(2):
                            q = p1[k, j2, x, ap]
                            N1[c, k, j2, x, ap] += w * A[j2, ap] * q * e[t, 1] * ba[t, j2, 1]
                            N0[c, k, j2, x, ap] += w * A[j2, ap] * (1 - q) * e[t, 0] * ba[t, j2, 0]
                for t in range(T1):
                    for j in range(J):
                        for a in range(2):
                            q = wk * fa[k, t, j, a] * ba[t, j, a]
                            CM[c, a, R[i, t]] += q
                            if t == 0:
                                P0[c, k, j, a] += q
    return LL.sum(), P0.sum(0), N1.sum(0), N0.sum(0), CW.sum(0), CM.sum(0)


def stationary_init(ag, lw, PW, b, g, px):
    """P(W_0 = j, s_0 = a | alpha_k): stationary law of the (W, s) chain given alpha_k, outreach averaged."""
    K, J = len(ag), len(lw)
    z = ag[:, None, None, None] + lw[None, :, None, None] + b * np.arange(2.0)[None, None, :, None] + g * np.arange(2.0)[None, None, None, :]
    p1 = F(z)
    q1 = (1 - px) * p1[:, :, 0, :] + px * p1[:, :, 1, :]          # [k, j2, ap]
    M = np.zeros((K, J, 2, J, 2))
    qT = np.transpose(q1, (0, 2, 1))                               # [k, ap, j2]
    M[:, :, :, :, 1] = PW[None, :, None, :] * qT[:, None, :, :]
    M[:, :, :, :, 0] = PW[None, :, None, :] * (1 - qT)[:, None, :, :]
    M = M.reshape(K, 2 * J, 2 * J)
    A = np.transpose(M, (0, 2, 1)) - np.eye(2 * J)[None]
    A[:, -1, :] = 1.0
    rhs = np.zeros((K, 2 * J, 1)); rhs[:, -1, 0] = 1.0
    return np.clip(np.linalg.solve(A, rhs)[:, :, 0], 1e-300, None).reshape(K, J, 2)


def mstep_logit(ag, lw, b, g, n1, n0, post0, PW, px, fix_g=None):
    """Weighted logistic M-step for the alpha support points, the W levels, beta and gamma (gamma held at fix_g if
    given), including the stationary month-0 term (numerical gradient for that term). Alpha points without weight
    (no expected counts) keep their positions."""
    K, J = len(ag), len(lw); xs = np.arange(2.0); fit_w = J > 1

    def split(th):
        a = th[:K]; o = K
        w = th[o:o + J] if fit_w else lw
        o += J if fit_w else 0
        bb = th[o]; gg = fix_g if fix_g is not None else th[o + 1]
        return a, w, bb, gg

    def init_term(th):
        a, w, bb, gg = split(th)
        return -(post0 * np.log(stationary_init(a, w, PW, bb, gg, px))).sum()

    def nll(th):
        a, w, bb, gg = split(th)
        z = a[:, None, None, None] + w[None, :, None, None] + bb * xs[None, None, :, None] + gg * xs[None, None, None, :]
        f = (n1 * np.logaddexp(0, -z) + n0 * np.logaddexp(0, z)).sum()
        r = n1 - (n1 + n0) * F(z)
        gr = [-r.sum(axis=(1, 2, 3))]
        if fit_w:
            gr.append(-r.sum(axis=(0, 2, 3)))
        gr.append([-r[:, :, 1, :].sum()])
        if fix_g is None:
            gr.append([-r[:, :, :, 1].sum()])
        gr = np.concatenate(gr)
        f += init_term(th)
        h = 1e-5
        for i in range(len(th)):
            e = np.zeros(len(th)); e[i] = h
            gr[i] += (init_term(th + e) - init_term(th - e)) / (2 * h)
        return f, gr
    th0 = np.r_[ag, lw if fit_w else [], b, [] if fix_g is not None else g]
    th = minimize(nll, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=50)).x
    return split(th)


def _logit(e):
    return float(np.log(e / (1 - e)))


class Model:
    """Exact model: alpha a discrete law with free support points and weights, W a free J-state chain, latent true
    state with misreporting probabilities e0, e1 (misclass=False: reports taken as true states), stationary start
    given alpha. Parameters p = [W levels, beta, gamma, W transition matrix, alpha weights, alpha points, e0, e1]."""
    def __init__(self, R, V, X, J=J_STATES, ag=None, nch=8, fix_g=None, misclass=True):
        self.R, self.V, self.X, self.J, self.nch, self.fix_g, self.misclass = R, V, X, J, nch, fix_g, misclass
        self.ag = ALPHA_GRID if ag is None else ag
        self.N = R.shape[0]; self.px = float(X.mean())

    def start(self):
        J, K = self.J, len(self.ag)
        lw = np.linspace(-1.5, 1.5, J) if J > 1 else np.zeros(1)
        PW = np.full((J, J), 0.05 / max(J - 1, 1)); np.fill_diagonal(PW, 0.95 if J > 1 else 1.0)
        g0 = 0.5 if self.fix_g is None else self.fix_g
        e = 0.03 * self.misclass
        return [lw, 0.5, g0, PW, np.full(K, 1.0 / K), np.array(self.ag, float), e, e]

    def pack(self, p):
        lw, b, g, PW, wa, ag, e0, e1 = p
        lg = lambda v: np.log(np.clip(v, 1e-300, None))
        le = [_logit(e0), _logit(e1)] if self.misclass else [0.0, 0.0]
        return np.concatenate([lw, [b, g], lg(PW).ravel(), lg(wa), ag, le])

    def unpack(self, th):
        J, K = self.J, len(self.ag); o = 0
        lw = th[o:o + J]; o += J
        b, g = th[o:o + 2]; o += 2
        lp = th[o:o + J * J].reshape(J, J); o += J * J
        PW = np.exp(lp - lp.max(1, keepdims=True)); PW /= PW.sum(1, keepdims=True)
        li = th[o:o + K]; wa = np.exp(li - li.max()); wa /= wa.sum(); o += K
        ag = th[o:o + K]; o += K
        e0, e1 = (1 / (1 + np.exp(-th[o])), 1 / (1 + np.exp(-th[o + 1]))) if self.misclass else (0.0, 0.0)
        if self.fix_g is not None:
            g = self.fix_g
        return [lw, b, g, project_stay(PW), wa, ag, e0, e1]

    def em_step(self, p):
        lw, b, g, PW, wa, ag, e0, e1 = p
        pin = wa[:, None, None] * stationary_init(ag, lw, PW, b, g, self.px)
        keep = wa > 1e-8
        ll, post0, n1, n0, cW, cm = estep(self.R, self.V, self.X, ag, lw, PW, b, g, e0, e1, pin, keep, self.nch)
        wa = post0.sum(axis=(1, 2)) / self.N
        wa[wa < 1e-8] = 0; wa /= wa.sum()
        if self.J > 1:
            PW = np.maximum(cW / cW.sum(1)[:, None], 1e-12); PW /= PW.sum(1, keepdims=True)
            PW = project_stay(PW)
        if self.misclass:
            e0 = min(max(cm[0, 1] / cm[0].sum(), 1e-6), 0.3); e1 = min(max(cm[1, 0] / cm[1].sum(), 1e-6), 0.3)
        ag, lw, b, g = mstep_logit(ag, lw, b, g, n1, n0, post0, PW, self.px, fix_g=self.fix_g)
        return ll, [lw, b, g, PW, wa, ag, e0, e1]

    def fit(self, p0=None, max_estep=MAX_ESTEPS, verbose=False, stop_gain=0.5):
        p = self.start() if p0 is None else p0
        hist = []; nE = 0; it = 0; llc = -np.inf
        while nE < max_estep:
            it += 1
            ll0, p1 = self.em_step(p); ll1, p2 = self.em_step(p1); nE += 2
            t0, t1, t2 = self.pack(p), self.pack(p1), self.pack(p2)
            r = t1 - t0; v = t2 - 2 * t1 + t0; nv = np.linalg.norm(v)
            p, llc = p2, ll1
            if nv > 0:
                a = min(-np.linalg.norm(r) / nv, -1.0)
                tp = t0 - 2 * a * r + a * a * v
                try:
                    llp, pp = self.em_step(self.unpack(tp)); nE += 1
                    if np.isfinite(llp) and llp > ll1:
                        p, llc = pp, llp
                except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                    pass
            hist.append(llc)
            if verbose:
                print(it, nE, round(llc, 3), round(p[2], 4), round(p[1], 4), round(p[6], 4), round(p[7], 4), flush=True)
            if len(hist) > 6 and hist[-1] - hist[-6] < stop_gain:
                break
        self.p, self.ll, self.nE = p, llc, nE
        return self

    def polish(self, maxiter=300, lam=0.0):
        """Quasi-Newton (L-BFGS) maximisation of the exact log-likelihood from the current EM solution. EM converges
        slowly along the flat directions of this model; L-BFGS with the exact gradient does not. The gradient comes
        from one E-step by Fisher's identity (the score equals the gradient of the expected complete-data
        log-likelihood at the current parameters): analytic for the logistic block, the W transition logits, the
        alpha weight logits and the misreporting logits, numerical only for the stationary month-0 term. With
        lam != 0 the objective is loglik + lam * delta (used only for profile-likelihood evidence of delta, never by
        the estimator)."""
        lw, b, g, PW, wa, ag, e0, e1 = self.p
        J, K = self.J, len(ag); fixed = self.fix_g is not None; xs = np.arange(2.0); px = self.px
        mis = self.misclass

        def split(th):
            o = 0
            a = th[o:o + K]; o += K
            w = th[o:o + J]; o += J
            bb = th[o]; o += 1
            if fixed:
                gg = self.fix_g
            else:
                gg = th[o]; o += 1
            L = th[o:o + J * J].reshape(J, J); o += J * J
            u = th[o:o + K]; o += K
            P = rows(L)
            v = np.exp(u - u.max()); v /= v.sum()
            f0, f1 = (1 / (1 + np.exp(-th[o])), 1 / (1 + np.exp(-th[o + 1]))) if mis else (0.0, 0.0)
            return a, w, bb, gg, P, v, f0, f1

        def f(th):
            a, w, bb, gg, P, v, f0, f1 = split(th)
            L = th[K + J + (1 if fixed else 2):K + J + (1 if fixed else 2) + J * J].reshape(J, J)
            init = stationary_init(a, w, P, bb, gg, px)
            ll, post0, n1, n0, cW, cm = estep(self.R, self.V, self.X, a, w, P, bb, gg, f0, f1, v[:, None, None] * init,
                                              v > 1e-12, self.nch)
            z = a[:, None, None, None] + w[None, :, None, None] + bb * xs[None, None, :, None] + gg * xs[None, None, None, :]
            r = n1 - (n1 + n0) * F(z)
            gr = [r.sum(axis=(1, 2, 3)), r.sum(axis=(0, 2, 3)), [r[:, :, 1, :].sum()]]
            if not fixed:
                gr.append([r[:, :, :, 1].sum()])
            gr.append(rows_grad(L, cW).ravel())
            gr.append(post0.sum(axis=(1, 2)) - self.N * v)
            if mis:
                gr.append([cm[0, 1] * (1 - f0) - cm[0, 0] * f0, cm[1, 0] * (1 - f1) - cm[1, 1] * f1])
            gr = np.concatenate(gr)

            def init_ll(t):
                a2, w2, b2, g2, P2 = split(t)[:5]
                return (post0 * np.log(stationary_init(a2, w2, P2, b2, g2, px))).sum()
            n_struct = K + J + (1 if fixed else 2) + J * J        # the blocks the month-0 term depends on
            h = 1e-6
            for i in range(n_struct):
                e = np.zeros(len(th)); e[i] = h
                gr[i] += (init_ll(th + e) - init_ll(th - e)) / (2 * h)
            if lam:
                def dlt(t):
                    a2, w2, b2, g2, P2, v2 = split(t)[:6]
                    s2 = a2[:, None] + w2[None, :]
                    return float(v2 @ (F(s2 + g2) - F(s2)) @ stat_dist(P2))
                dg = np.zeros(len(th))
                for i in range(len(th)):
                    e = np.zeros(len(th)); e[i] = 1e-6
                    dg[i] = (dlt(th + e) - dlt(th - e)) / 2e-6
                return -(ll + lam * dlt(th)), -(gr + lam * dg)
            return -ll, -gr
        th0 = np.r_[ag, lw, b, [] if fixed else [g], rows_inv(project_stay(PW)).ravel(), np.log(np.maximum(wa, 1e-12)),
                    [_logit(e0), _logit(e1)] if mis else []]
        res = minimize(f, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=maxiter, maxcor=20))
        a, w, bb, gg, P, v, f0, f1 = split(res.x)
        v = np.where(v < 1e-12, 0.0, v); v /= v.sum()
        if lam:
            self.p = [w, bb, gg, P, v, a, f0, f1]
            init = stationary_init(a, w, P, bb, gg, px)
            self.ll = estep(self.R, self.V, self.X, a, w, P, bb, gg, f0, f1, v[:, None, None] * init, v > 0, self.nch)[0]
        elif -res.fun > self.ll:
            self.p, self.ll = [w, bb, gg, P, v, a, f0, f1], -res.fun
        return self

    def summary(self):
        lw, b, g, PW, wa, ag, e0, e1 = self.p
        piW = stat_dist(PW) if self.J > 1 else np.ones(1)
        s = ag[:, None] + lw[None, :]
        return dict(gamma=float(g), delta=float(wa @ (F(s + g) - F(s)) @ piW), beta=float(b), e0=float(e0), e1=float(e1),
                    ll=float(self.ll), nE=self.nE)


def rows(L):
    """Transition matrix from unconstrained row parameters: the diagonal entry of L gives the stay probability
    STAY + (1 - STAY) sigmoid(L_jj), the off-diagonal entries share the rest by a softmax."""
    J = L.shape[0]
    if J == 1:
        return np.ones((1, 1))
    P = np.zeros((J, J))
    for j in range(J):
        d = STAY + (1 - STAY) / (1 + np.exp(-L[j, j]))
        o = np.delete(L[j], j); e = np.exp(o - o.max()); e /= e.sum()
        P[j] = np.insert(e * (1 - d), j, d)
    return P


def rows_grad(L, C):
    """Gradient of sum_jk C[j, k] log P[j, k] with respect to the row parameters L (see rows)."""
    J = L.shape[0]
    G = np.zeros((J, J))
    if J == 1:
        return G
    P = rows(L)
    for j in range(J):
        sg = 1 / (1 + np.exp(-L[j, j])); d = P[j, j]
        c_off = C[j].sum() - C[j, j]
        G[j, j] = (C[j, j] / d - c_off / (1 - d)) * (1 - STAY) * sg * (1 - sg)
        share = np.delete(P[j], j) / (1 - d)
        G[j] = np.insert(np.delete(C[j], j) - c_off * share, j, G[j, j])
    return G


def rows_inv(P):
    """Row parameters reproducing a transition matrix in the stated class (inverse of rows)."""
    J = P.shape[0]
    L = np.zeros((J, J))
    if J == 1:
        return L
    for j in range(J):
        d = min(max(P[j, j], STAY + 1e-9), 1 - 1e-9)
        x = (d - STAY) / (1 - STAY)
        o = np.maximum(np.delete(P[j], j), 1e-300)
        L[j] = np.insert(np.log(o) - np.log(o).mean(), j, np.log(x / (1 - x)))
    return L


def _copy(p):
    return [np.copy(v) if isinstance(v, np.ndarray) else v for v in p]


def phase_start(J, K, e=0.03):
    """Starting point with the W states in two groups (low and high level) of J/2 phases each: within a group the
    chain advances phase by phase, and the last phase of a group moves to the first phase of the other. Such a chain
    represents regimes whose durations are more regular than geometric (a semi-Markov regime process), a
    configuration that EM started from spread levels may not reach."""
    hJ = J // 2
    lw = np.r_[np.full(hJ, -1.0), np.full(J - hJ, 1.0)] + np.linspace(-0.05, 0.05, J)
    PW = np.zeros((J, J))
    for grp, (lo, n) in enumerate(((0, hJ), (hJ, J - hJ))):
        other = hJ if grp == 0 else 0
        for q in range(n):
            i = lo + q
            nxt = lo + q + 1 if q < n - 1 else other
            PW[i, nxt] = 0.05
            PW[i, i] = 0.94
            PW[i] += 0.01 / J
    PW /= PW.sum(1, keepdims=True)
    return [lw, 0.5, 0.5, PW, np.full(K, 1.0 / K), np.array(ALPHA_GRID, float), e, e]


def polish_chunks(m, max_iter, chunk=50, min_gain=0.3):
    """L-BFGS polish in chunks of `chunk` iterations, stopping when a chunk gains less than `min_gain`
    log-likelihood units (the likelihood keeps creeping up along redundant directions of the over-complete chain
    long after gamma and delta have settled)."""
    done = 0
    while done < max_iter:
        ll0 = m.ll
        m.polish(maxiter=chunk)
        done += chunk
        if m.ll - ll0 < min_gain:
            break
    return m


def fit_best(R, V, X, J=J_STATES, misclass=True, return_model=False):
    """Maximum likelihood from two starts (spread levels; two groups of Erlang-like phases, phase_start): each is
    EM with SQUAREM followed by an L-BFGS polish of the exact log-likelihood (at most 200 iterations); the better fit
    is polished for at most 100 more. Returns the summary of the highest-likelihood fit (and the fit)."""
    fits = []
    e_start = 0.03 * misclass                              # misreporting start value (0 when not modelled)
    starts = [None] + ([phase_start(J, len(ALPHA_GRID), e_start)] if J >= 4 else [])
    for p0 in starts:
        m = Model(R, V, X, J=J, misclass=misclass).fit(p0=p0)
        fits.append(polish_chunks(m, 200))
    best = polish_chunks(max(fits, key=lambda m: m.ll), 100)
    return (best.summary(), best) if return_model else best.summary()


def read_panel(path):
    """(reported, verified, outreach) as (persons, months) integer arrays; verified is -1 where not verified."""
    raw = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    persons, pidx = np.unique(raw[:, 0], return_inverse=True)
    t = raw[:, 1] - raw[:, 1].min()
    R = np.zeros((len(persons), t.max() + 1), np.int64); V = np.full_like(R, -1); X = np.zeros_like(R)
    R[pidx, t] = raw[:, 2]
    V[pidx, t] = raw[:, 3]
    X[pidx, t] = raw[:, 4]
    return R, V, X


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    ncpu = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    nb.set_num_threads(max(1, min(ncpu, nb.config.NUMBA_NUM_THREADS)))
    R, V, X = read_panel(os.path.join(a.data_dir, "panel.csv"))
    s = fit_best(R, V, X)
    with open(a.output, "w") as fh:
        json.dump({"gamma": s["gamma"], "delta": s["delta"]}, fh)


if __name__ == "__main__":
    main()
