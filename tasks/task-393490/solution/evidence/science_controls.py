"""Science controls: the natural shortcuts, each computed once outside the verifier (docs/EVIDENCE_BUDGET.md rule 2).

usage: python science_controls.py <method> <dataset dir> [--hidden]   -> appends one JSON record to fits.jsonl

Every record carries the SHA-256 of the dataset's frames file, taken BEFORE the fit, the method, the answer and the
run time. make_answers.py turns the records into answers.json, which controls.py replays inside the verifier image.

Methods
  bell                  dwell-time mean first-passage times at the three recorded forces (two-threshold state
                        assignment), log10 extrapolated linearly in force (Bell's law)
  dhs                   the same three dwell-time values fitted by the Dudko-Hummer-Szabo formula (nu = 2/3,
                        three parameters) and extrapolated
  histogram_constant_D  free energy by Boltzmann inversion of the pooled histograms (force term removed), one
                        constant diffusivity matched to the three dwell-time values, MFPT integral at the queries
  msm_025, msm_050      generic Markov-state model: positions binned at 0.25 / 0.5 nm, a reversible
                        nearest-neighbour rate matrix on the bins (free energy and diffusivity splines) fitted to the
                        lag-one transition counts jointly over the three forces (Hummer 2005, observed positions
                        taken as the state: no noise or exposure model); MFPT integral at the queries
  v1_method             the method that solved version 1 (reference_v1.py: no dynamic disorder), unchanged
  no_exposure           the reference two-substate HMM with the observation at the frame's end, not its average
  disorder_averages     the reference fit (solution/estimate.py's estimate()), recorded as "reference", with the
                        first-passage time also computed by the quenched average ("quenched") and by the annealed
                        average ("annealed") instead of the switching chain
"""
import hashlib
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize, minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import estimate as R  # noqa: E402  (solution/estimate.py: the reference model and the MFPT integral)

L = R.L


def load(d, hidden=False):
    pre = "hidden_" if hidden else ""
    setup = json.load(open(os.path.join(d, pre + "setup.json")))
    query = json.load(open(os.path.join(d, pre + "query.json")))
    frames = pd.read_csv(os.path.join(d, pre + "frames.csv")).sort_values(["trace", "frame"])
    force_of = {int(k): float(v) for k, v in setup["trace_force_pN"].items()}
    groups = {}
    for tr, sub in frames.groupby("trace"):
        groups.setdefault(force_of[int(tr)], []).append(sub["position_nm"].to_numpy(float))
    grouped = [(F, np.array(groups[F])) for F in sorted(groups)]
    return grouped, setup, query


def sha(d, hidden=False):
    with open(os.path.join(d, ("hidden_" if hidden else "") + "frames.csv"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


# ----------------------------------------------------------------------------- phenomenological
def dwell_log10_mfpt(Y, lo, hi, dt):
    """log10 of the mean time (ms) from entering y < lo to first entering y > hi, over all traces."""
    times = []
    for tr in Y:
        state, t0 = None, None
        for k, v in enumerate(tr):
            if v < lo and state != 0:
                state, t0 = 0, k
            elif v > hi and state != 1:
                if state == 0:
                    times.append(k - t0)
                state = 1
    return float(np.log10(np.mean(times) * dt))


def _observed(grouped, setup, query):
    qs, qe = query["q_start_nm"], query["q_end_nm"]
    lo, hi = qs + 0.25 * (qe - qs), qe - 0.25 * (qe - qs)
    F = np.array([g[0] for g in grouped])
    obs = np.array([dwell_log10_mfpt(Y, lo, hi, setup["frame_interval_ms"]) for _, Y in grouped])
    return F, obs


def bell(grouped, setup, query):
    F, obs = _observed(grouped, setup, query)
    p = np.polyfit(F, obs, 1)
    return [float(np.polyval(p, f)) for f in query["forces_pN"]]


def dhs(grouped, setup, query, nu=2.0 / 3.0):
    """Dudko-Hummer-Szabo: tau(F) = tau0 (1 - nu F x / G)^(1 - 1/nu) exp(-G (1 - (1 - nu F x / G)^(1/nu))), F in kT/nm."""
    F, obs = _observed(grouped, setup, query)
    kT = setup["kT_pN_nm"]

    def model(p, F):
        lt0, x, G = p
        z = np.clip(1 - nu * F * x / (kT * G), 1e-9, None)
        return lt0 + ((1 - 1 / nu) * np.log(z) - G * (1 - z ** (1 / nu))) / np.log(10)

    best = None
    for G0 in (3.0, 6.0, 10.0, 20.0):
        for x0 in (1.0, 2.0, 4.0):
            r = least_squares(lambda p: model(p, F) - obs, [obs[1] + 1, x0, G0],
                              bounds=([-5, 0.05, 0.5], [20, 12, 60]))
            if best is None or r.cost < best.cost:
                best = r
    return [float(model(best.x, np.array([f]))[0]) for f in query["forces_pN"]]


def _mfpt_grid(x, U, d, qs, qe):
    U = U - U.min()
    h = np.diff(x)
    inner = np.concatenate([[0.0], np.cumsum(0.5 * (np.exp(-U[1:]) + np.exp(-U[:-1])) * h)])
    y = np.exp(U) / d * inner
    m = (x >= qs) & (x <= qe)
    return float(np.sum(0.5 * (y[m][1:] + y[m][:-1]) * np.diff(x[m])))


def histogram_constant_D(grouped, setup, query):
    F, obs = _observed(grouped, setup, query)
    kT = setup["kT_pN_nm"]
    qs, qe = query["q_start_nm"], query["q_end_nm"]
    edges = np.linspace(0, L, 97)
    xc = 0.5 * (edges[1:] + edges[:-1])
    G = np.zeros(len(xc))
    for f, Y in grouped:
        h, _ = np.histogram(np.clip(Y.ravel(), 1e-6, L - 1e-6), edges, density=True)
        g = -np.log(np.maximum(h, 1e-6)) + f / kT * xc
        G += g - g[len(xc) // 2]
    G /= len(grouped)
    x = np.linspace(0, L, 2401)
    Gx = np.interp(x, xc, G)

    def T(D, f):
        return np.log10(_mfpt_grid(x, Gx - f / kT * x, D * np.ones_like(x), qs, qe))

    r = minimize_scalar(lambda lD: sum((T(np.exp(lD), f) - o) ** 2 for f, o in zip(F, obs)),
                        bounds=(-6, 4), method="bounded")
    return [float(T(np.exp(r.x), f)) for f in query["forces_pN"]]


# ----------------------------------------------------------------------------- generic Markov-state model
def msm(grouped, setup, query, width):
    kT, dt = setup["kT_pN_nm"], setup["frame_interval_ms"]
    qs, qe = query["q_start_nm"], query["q_end_nm"]
    lo = np.floor(min(Y.min() for _, Y in grouped) / width) * width
    hi = np.ceil(max(Y.max() for _, Y in grouped) / width) * width
    edges = np.arange(lo, hi + width / 2, width)
    xc = 0.5 * (edges[1:] + edges[:-1])
    M = len(xc)
    xh = edges[1:-1]
    C = []
    for _, Y in grouped:
        c = np.zeros((M, M))
        for tr in Y:
            b = np.clip(((tr - lo) / width).astype(int), 0, M - 1)
            np.add.at(c, (b[:-1], b[1:]), 1)
        C.append(c)
    kG = np.arange(lo, hi + 1e-9, 0.5)
    kD = np.linspace(lo, hi, max(3, int(round((hi - lo) / 1.5)) + 1))
    BG, BD = R._spline_basis(kG, xc), R._spline_basis(kD, xh)
    nG = len(kG)
    D2 = np.diff(np.eye(nG), 2, axis=0)
    forces = [g[0] for g in grouped]

    def nll(th):
        G = BG @ th[:nG]
        a = np.exp(BD @ th[nG:]) / width ** 2
        val = 0.0
        dG = np.zeros(M)
        da = np.zeros(M - 1)
        for F, c in zip(forces, C):
            U = G - F / kT * xc
            ep = np.exp(-(U[1:] - U[:-1]) / 2)
            em = 1 / ep
            diag = np.zeros(M)
            diag[:-1] -= a * ep
            diag[1:] -= a * em
            S = np.diag(diag) + np.diag(a, 1) + np.diag(a, -1)
            lam, V = np.linalg.eigh(S)
            E = (V * np.exp(dt * lam)) @ V.T
            Rm = np.exp(0.5 * (U[:, None] - U[None, :]))
            P = np.maximum(E * Rm, 1e-300)
            val -= np.sum(c * np.log(P))
            WP = c / P
            Yv = WP * P
            dU = 0.5 * (Yv.sum(1) - Yv.sum(0))
            el = np.exp(dt * lam)
            dl = dt * (lam[:, None] - lam[None, :])
            with np.errstate(divide="ignore", invalid="ignore"):
                Phi = (el[:, None] - el[None, :]) / dl
            Phi = np.where(np.abs(dl) < 1e-10, np.exp(0.5 * dt * (lam[:, None] + lam[None, :])), Phi)
            Gam = V @ ((V.T @ (WP * Rm) @ V) * Phi) @ V.T
            gd = np.diag(Gam)
            go = np.diag(Gam, 1) + np.diag(Gam, -1)
            dU[:-1] += dt * gd[:-1] * (-a * ep / 2)
            dU[1:] += dt * gd[1:] * (-a * em / 2)
            dU[1:] += dt * gd[:-1] * (a * ep / 2)
            dU[:-1] += dt * gd[1:] * (a * em / 2)
            da += dt * (go - gd[:-1] * ep - gd[1:] * em)
            dG -= dU
        g = np.concatenate([BG.T @ dG, -(BD.T @ (da * a))])
        g[:nG] += 2 * D2.T @ (D2 @ th[:nG])
        return val + np.sum((D2 @ th[:nG]) ** 2), g

    acc = np.zeros(M)
    for F, Y in grouped:
        h, _ = np.histogram(Y.ravel(), edges)
        acc += -np.log(np.maximum(h, 1) / h.sum()) + F / kT * xc
    g0 = np.interp(kG, xc, acc / len(grouped))
    th0 = np.concatenate([g0 - g0.mean(), np.log(0.5) * np.ones(len(kD))])
    r = minimize(nll, th0, jac=True, method="L-BFGS-B", options=dict(maxiter=2000, maxcor=20))
    Gs = CubicSpline(kG, r.x[:nG], bc_type="natural")
    Ds = CubicSpline(kD, r.x[nG:], bc_type="natural")
    x = np.linspace(lo, hi, 4001)
    return [float(np.log10(_mfpt_grid(x, Gs(x) - f / kT * x, np.exp(Ds(x)), qs, qe))) for f in query["forces_pN"]]


# ----------------------------------------------------------------------------- HMM variants of the reference
def v1_method(grouped, setup, query):
    """The method that solved version 1 of this task: reference_v1.py (one substate: no dynamic disorder; exact
    exposure kernel, 48-cell chain, chain first-passage time), unchanged."""
    import reference_v1 as V1
    V1.set_num_threads(V1.NTHREADS)
    kT, dt, s = setup["kT_pN_nm"], setup["frame_interval_ms"], float(setup["noise_sd_nm"])
    coarse = V1.Model(grouped, kT, dt, M=24, mode="exact")
    th = V1.fit(coarse, V1.initial_theta(coarse, grouped, kT, s), 400, 1e-9)
    model = V1.Model(grouped, kT, dt, M=48, mode="exact")
    th = V1.fit(model, th, 400, 1e-10)
    return [float(np.log10(V1.chain_mfpt(model, th, F, query["q_start_nm"], query["q_end_nm"])))
            for F in query["forces_pN"]]


def _single_mfpt(model, th, F, qs, qe, scale):
    """First-passage time of the fitted chain with one fixed diffusivity factor (no switching)."""
    (Q,), _, _ = model.chain(th, F, scale=(scale,))
    ne = int(np.sum(model.x < qe))
    T = np.linalg.solve(Q[:ne, :ne], -np.ones(ne))
    return float(np.interp(qs, model.x[:ne], T))


def disorder_averages(grouped, setup, query):
    """The reference fit (two substates, exact kernel), but the first-passage time computed by the two textbook
    averages instead of the switching chain: quenched (substate frozen for the whole passage: p1 T(1) + p2 T(lam))
    and annealed (switching infinitely fast: one chain with the mean factor p1 + p2 lam)."""
    R.set_num_threads(R.NTHREADS)
    model, th = R.estimate(grouped, setup)
    lam_, k12, k21 = np.exp(th[-4]), np.exp(th[-3]), np.exp(th[-2])
    p1 = k21 / (k12 + k21)
    qs, qe = query["q_start_nm"], query["q_end_nm"]
    out = {}
    out["quenched"] = [float(np.log10(p1 * _single_mfpt(model, th, F, qs, qe, 1.0) +
                                      (1 - p1) * _single_mfpt(model, th, F, qs, qe, lam_))) for F in query["forces_pN"]]
    out["annealed"] = [float(np.log10(_single_mfpt(model, th, F, qs, qe, p1 + (1 - p1) * lam_)))
                       for F in query["forces_pN"]]
    out["reference"] = [float(np.log10(R.chain_mfpt(model, th, F, qs, qe))) for F in query["forces_pN"]]
    return out


def no_exposure(grouped, setup, query):
    """The reference model (two substates) with the observation taken at the frame's end instead of the frame
    average (the textbook noisy-diffusion HMM emission)."""
    R.set_num_threads(R.NTHREADS)
    model, th = R.estimate(grouped, setup, mode="instant")
    return [float(np.log10(R.chain_mfpt(model, th, F, query["q_start_nm"], query["q_end_nm"])))
            for F in query["forces_pN"]]


METHODS = {
    "bell": bell, "dhs": dhs, "histogram_constant_D": histogram_constant_D,
    "msm_025": lambda g, s, q: msm(g, s, q, 0.25), "msm_050": lambda g, s, q: msm(g, s, q, 0.5),
    "v1_method": v1_method, "no_exposure": no_exposure,
    "disorder_averages": disorder_averages,          # writes the records "reference", "quenched", "annealed"
}


def main():
    method, d = sys.argv[1], sys.argv[2]
    hidden = "--hidden" in sys.argv
    digest = sha(d, hidden)                      # taken before the fit
    t0 = time.time()
    grouped, setup, query = load(d, hidden)
    res = METHODS[method](grouped, setup, query)
    named = res if isinstance(res, dict) else {method: res}
    out = os.environ.get("FITS_OUT", os.path.join(HERE, "fits.jsonl"))
    for name, vals in named.items():
        rec = {"method": name, "dataset": os.path.basename(os.path.normpath(d)), "sha256": digest,
               "answer": {"log10_mfpt_1": vals[0], "log10_mfpt_2": vals[1]}, "seconds": round(time.time() - t0, 1)}
        with open(out, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
