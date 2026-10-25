"""Cheap shortcut estimators (prototype): dwell-time Bell / DHS extrapolation, histogram + constant D,
Kramers-Moyal binned drift/diffusion (generic smoother) at a given bin width."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
from scipy.optimize import minimize_scalar, least_squares

KT = 4.11
L = 12.0


def mfpt_grid(x, U, d, qs, qe):
    U = U - U.min()
    h = np.diff(x)
    inner = np.concatenate([[0.0], np.cumsum(0.5 * (np.exp(-U[1:]) + np.exp(-U[:-1])) * h)])
    y = np.exp(U) / d * inner
    m = (x >= qs) & (x <= qe)
    return float(np.sum(0.5 * (y[m][1:] + y[m][:-1]) * np.diff(x[m])))


def dwell_mfpt(Y, lo, hi):
    """Mean frames from entering (y < lo) to first entering (y > hi), over all traces."""
    times = []
    for tr in np.atleast_2d(Y):
        state, t0 = None, None
        below = tr < lo
        above = tr > hi
        for k in range(len(tr)):
            if below[k] and state != 0:
                state, t0 = 0, k
            elif above[k] and state != 1:
                if state == 0:
                    times.append(k - t0)
                state = 1
    return float(np.mean(times)) if times else np.nan, len(times)


def bell(forces, ys, qs, qe, Fq, dt=1.0):
    lo, hi = qs + 0.25 * (qe - qs), qe - 0.25 * (qe - qs)
    obs = np.array([np.log10(dwell_mfpt(y, lo, hi)[0] * dt) for y in ys])
    p = np.polyfit(forces, obs, 1)
    return [float(np.polyval(p, F)) for F in Fq], obs


def dhs(forces, ys, qs, qe, Fq, nu=2 / 3, dt=1.0):
    """Dudko-Hummer-Szabo: tau(F) = tau0 (1 - nu F x/G)^(1 - 1/nu) exp(-G [1 - (1 - nu F x/G)^(1/nu)])."""
    _, obs = bell(forces, ys, qs, qe, Fq, dt)
    F = np.asarray(forces)

    def model(p, F):
        lt0, x, G = p
        z = np.clip(1 - nu * F * x / (KT * G), 1e-9, None)
        return lt0 + ((1 - 1 / nu) * np.log(z) - G * (1 - z ** (1 / nu))) / np.log(10)

    best = None
    for G0 in (3.0, 6.0, 10.0, 20.0):
        for x0 in (1.0, 2.0, 4.0):
            p0 = [obs[1] + 1, x0, G0]
            try:
                r = least_squares(lambda p: model(p, F) - obs, p0, bounds=([-5, 0.05, 0.5], [20, 12, 60]))
            except Exception:
                continue
            if best is None or r.cost < best.cost:
                best = r
    return [float(model(best.x, np.array([f]))[0]) for f in Fq]


def boltzmann_constD(forces, ys, qs, qe, Fq, dt=1.0):
    lo, hi = qs + 0.25 * (qe - qs), qe - 0.25 * (qe - qs)
    obs = np.array([np.log10(dwell_mfpt(y, lo, hi)[0] * dt) for y in ys])
    edges = np.linspace(0, L, 97); xc = 0.5 * (edges[1:] + edges[:-1])
    G = np.zeros(len(xc)); n = 0
    for F, y in zip(forces, ys):
        h, _ = np.histogram(np.clip(np.ravel(y), 1e-6, L - 1e-6), edges, density=True)
        g = -np.log(np.maximum(h, 1e-6)) + F / KT * xc
        G += g - g[len(xc) // 2]; n += 1
    G /= n
    x = np.linspace(0, L, 2401)
    Gx = np.interp(x, xc, G)

    def T(D, F):
        return np.log10(mfpt_grid(x, Gx - F / KT * x, D * np.ones_like(x), qs, qe))

    r = minimize_scalar(lambda lD: sum((T(np.exp(lD), F) - o) ** 2 for F, o in zip(forces, obs)),
                        bounds=(-6, 4), method="bounded")
    return [T(np.exp(r.x), F) for F in Fq]


def kramers_moyal(forces, ys, qs, qe, Fq, width=0.5, dt=1.0):
    """Generic: bin consecutive frames by position, drift = E[dy]/dt, D = (Var[dy] + 2 Cov(dy_k, dy_k+1))/(2 dt)
    (noise-corrected), pooled over forces after removing the force term from the drift; then
    G' = (D' - drift_0)/D integrated, MFPT from (G, D)."""
    edges = np.arange(0, L + 1e-9, width); xc = 0.5 * (edges[1:] + edges[:-1])
    nb = len(xc)
    Dsum = np.zeros(nb); Dn = np.zeros(nb); asum = np.zeros(nb)
    for F, Y in zip(forces, ys):
        for tr in np.atleast_2d(Y):
            dy = np.diff(tr)
            y0 = tr[:-2]; d1 = dy[:-1]; d2 = dy[1:]
            b = np.clip(((y0 - 0) / width).astype(int), 0, nb - 1)
            np.add.at(Dsum, b, d1 * d1 + 2 * d1 * d2)
            np.add.at(asum, b, d1 - (0.0))
            np.add.at(Dn, b, 1)
            # force part of the drift is D * F/kT; subtract later per bin
            np.add.at(asum, b, 0.0)
        # (drift pooled across forces includes D F/kT; remove with the bin's D estimate below)
    with np.errstate(invalid="ignore", divide="ignore"):
        D = np.maximum(Dsum / np.maximum(Dn, 1) / (2 * dt), 1e-3)
        drift = asum / np.maximum(Dn, 1) / dt
    fbar = np.mean(forces) / KT
    # drift = D (f - G') + D'  ->  G' = f - (drift - D')/D, with the pooled mean force
    dD = np.gradient(D, xc)
    Gp = fbar - (drift - dD) / D
    ok = Dn > 50
    Gp = np.where(ok, Gp, 0.0)
    G = np.concatenate([[0.0], np.cumsum(0.5 * (Gp[1:] + Gp[:-1]) * width)])
    x = np.linspace(0, L, 2401)
    Gx = np.interp(x, xc, G); Dx = np.interp(x, xc, np.where(ok, D, np.median(D[ok])))
    return [np.log10(mfpt_grid(x, Gx - F / KT * x, Dx, qs, qe)) for F in Fq]


def msm_rate_matrix(forces, ys, qs, qe, Fq, width=0.5, dt=1.0, knot_G=0.5, knot_D=1.5):
    """Generic Markov-state model: observed positions binned at `width`; a reversible nearest-neighbour rate
    matrix on the bins (G at bin centres, D at interfaces, both cubic splines) is fitted by maximising the
    lag-one transition-count likelihood sum C_ij log [exp(dt Q_F)]_ij jointly over the forces (Hummer 2005,
    observed positions taken as the state: no noise or exposure model). MFPT from the fitted G, D."""
    from scipy.interpolate import CubicSpline
    from scipy.optimize import minimize
    lo = np.floor(min(np.min(y) for y in ys) / width) * width
    hi = np.ceil(max(np.max(y) for y in ys) / width) * width
    edges = np.arange(lo, hi + width / 2, width); xc = 0.5 * (edges[1:] + edges[:-1]); M = len(xc)
    xh = edges[1:-1]
    C = []
    for Y in ys:
        c = np.zeros((M, M))
        for tr in np.atleast_2d(Y):
            b = np.clip(((tr - lo) / width).astype(int), 0, M - 1)
            np.add.at(c, (b[:-1], b[1:]), 1)
        C.append(c)
    kG = np.arange(lo, hi + 1e-9, knot_G); kD = np.linspace(lo, hi, max(3, int(round((hi - lo) / knot_D)) + 1))

    def basis(knots, pts):
        B = np.empty((len(pts), len(knots)))
        for j in range(len(knots)):
            e = np.zeros(len(knots)); e[j] = 1
            B[:, j] = CubicSpline(knots, e, bc_type="natural")(pts)
        return B
    BG, BD = basis(kG, xc), basis(kD, xh)
    nG = len(kG)
    D2 = np.diff(np.eye(nG), 2, axis=0)

    def nll(th):
        G = BG @ th[:nG]; a = np.exp(BD @ th[nG:]) / width ** 2
        val = 0.0; dG = np.zeros(M); da = np.zeros(M - 1)
        for F, c in zip(forces, C):
            U = G - F / KT * xc
            ep = np.exp(-(U[1:] - U[:-1]) / 2); em = 1 / ep
            diag = np.zeros(M); diag[:-1] -= a * ep; diag[1:] -= a * em
            S = np.diag(diag) + np.diag(a, 1) + np.diag(a, -1)
            lam, V = np.linalg.eigh(S)
            E = (V * np.exp(dt * lam)) @ V.T
            R = np.exp(0.5 * (U[:, None] - U[None, :]))
            P = np.maximum(E * R, 1e-300)
            val -= np.sum(c * np.log(P))
            WP = c / P
            Y = WP * P
            dU = 0.5 * (Y.sum(1) - Y.sum(0))
            el = np.exp(dt * lam); dl = dt * (lam[:, None] - lam[None, :])
            with np.errstate(divide="ignore", invalid="ignore"):
                Phi = (el[:, None] - el[None, :]) / dl
            Phi = np.where(np.abs(dl) < 1e-10, np.exp(0.5 * dt * (lam[:, None] + lam[None, :])), Phi)
            Gam = V @ (((V.T @ (WP * R) @ V)) * Phi) @ V.T
            gd = np.diag(Gam); go = np.diag(Gam, 1) + np.diag(Gam, -1)
            dU[:-1] += dt * gd[:-1] * (-a * ep / 2); dU[1:] += dt * gd[1:] * (-a * em / 2)
            dU[1:] += dt * gd[:-1] * (a * ep / 2); dU[:-1] += dt * gd[1:] * (a * em / 2)
            da += dt * (go - gd[:-1] * ep - gd[1:] * em)
            dG -= dU
        gth = np.concatenate([BG.T @ dG, -(BD.T @ (da * a))])
        pen = np.sum((D2 @ th[:nG]) ** 2)
        gth[:nG] += 2 * D2.T @ (D2 @ th[:nG])
        return val + pen, gth
    # start: pooled histogram free energy, D = 0.5
    acc = np.zeros(M)
    for F, Y in zip(forces, ys):
        h, _ = np.histogram(np.ravel(Y), edges)
        acc += -np.log(np.maximum(h, 1) / h.sum()) + F / KT * xc
    g0 = np.interp(kG, xc, acc / len(forces))
    th0 = np.concatenate([g0 - g0.mean(), np.log(0.5) * np.ones(len(kD))])
    r = minimize(nll, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=2000, maxcor=20))
    Gs = CubicSpline(kG, r.x[:nG], bc_type="natural"); Ds = CubicSpline(kD, r.x[nG:], bc_type="natural")
    x = np.linspace(lo, hi, 4001)
    return [np.log10(mfpt_grid(x, Gs(x) - F / KT * x, np.exp(Ds(x)), qs, qe)) for F in Fq]
