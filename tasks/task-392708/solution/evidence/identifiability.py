"""Identifiability of the scored quantities under the stated model, with the activity level left free.

usage: python identifiability.py                       (level unrestricted: identifiability.json)
       python identifiability.py --restrict 420 2      (level correlation >= 1 - u/420, variance <= 2 x truth)

Question (post-eval Task Clarity check 4): the instruction does not give the form of the activity
level. Could some *other* parameter set that obeys everything the instruction states (linear
3-type Hawkes, truncated-Lomax kernels on [0, 600] s per triggering instrument, a background whose
random part is independent across instruments and of the events) produce the same observed data
while a scored quantity differs by at least its tolerance?

Method (second-order, Whittle). For a stationary Hawkes process with a Cox background,
    S(w) = M(w) B(w) M(w)^H,   M = (I - Phi(w))^-1,   Phi_ij(w) = A_ij ghat_j(w),
    B(w) = diag(Lambda_k + P_k(w)),
where Lambda is the vector of mean event rates (the martingale part: every point process has the
spectral floor Lambda) and P_k >= 0 is the spectrum of instrument k's background fluctuation. The
stated independence makes B diagonal; nothing else is assumed about P_k: the alternative may use
ANY non-negative P'_k. For a candidate (A', c', gamma') with the same Lambda, the best P' at each
frequency has a closed form: with Y = (I - Phi') S (I - Phi')^H, the Whittle divergence
    D(w) = tr(S S'^-1) - log det(S S'^-1) - 3 = sum_k [Y_kk / b_k + log b_k] - log det Y - 3
is minimised by b_k = max(Y_kk, Lambda_k). The expected log-likelihood ratio between the truth and
the best such alternative over the observed time T is KL = T / (2 pi) * int D(w) dw.

For every hidden dataset and every scored quantity (each A_ij, the spectral radius, each
endogenous fraction), the alternative is pushed to truth +/- tolerance (equality constraint) and
KL is minimised over all 15 free parameters (A', c', gamma'), subject to A' >= 0, spectral radius
< 1 and a non-negative mean background (I - A') Lambda >= 0. Conservative choices: the shape is
ignored and only frequencies above 2 pi / 3600 s are used (the instruction states the shape has
no features shorter than about an hour, so the low-frequency band, where the shape and slow level
moves live, contributes nothing); allowing any P' >= 0 is a relaxation of "some level process";
second-order information is only part of the information in the data. Each of these can only
lower KL, so the reported minimum understates how well the data separate the alternatives.
Session ends and outages are ignored (stationary approximation).
"""
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / "tests" / "generate_data.py"            # as shipped: solution/evidence/ -> tests/
if not GEN.exists():                                            # in the author's repository
    GEN = HERE.parents[2] / "tasks" / "task-392708" / "tests" / "generate_data.py"
spec = importlib.util.spec_from_file_location("gen", GEN)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

TOL = {"A": 0.10, "rho": 0.07, "f": 0.10}            # = tests/test_state.py TOL_A, TOL_RHO, TOL_F
L_CUT = 600.0
W_MIN, W_MAX, NW = 2 * np.pi / 3600.0, 30.0, 360
W = np.geomspace(W_MIN, W_MAX, NW)
DW = np.gradient(W)                                     # trapezoid-like weights on the log grid

# kernel grid: dense near 0 (Lomax scales down to ~0.5 s), exact Fourier weights for the
# piecewise-linear interpolant, so ghat is accurate at every frequency
K = 12.0
S_GRID = L_CUT * np.expm1(K * np.linspace(0, 1, 700)) / np.expm1(K)


def _linear_fourier_weights(s, w):
    """Matrix F (n_w x n_s): int g(s) e^{-i w s} ds = F @ g for g linear between grid points."""
    a, b = s[:-1], s[1:]
    h = b - a
    iw = 1j * w[:, None]
    Ea, Eb = np.exp(-iw * a), np.exp(-iw * b)
    I0 = (Ea - Eb) / iw                                  # int_a^b E
    I1 = -h * Eb / iw + (Ea - Eb) / iw ** 2              # int_a^b (s - a) E
    R = I1 / h
    Lw = I0 - R
    small = np.abs(w[:, None] * h) < 1e-4                # cancellation: use trapezoid there
    Lw = np.where(small, 0.5 * h * Ea, Lw)
    R = np.where(small, 0.5 * h * Eb, R)
    F = np.zeros((len(w), len(s)), complex)
    F[:, :-1] += Lw
    F[:, 1:] += R
    return F


F_W = _linear_fourier_weights(S_GRID, W)
TRAP = np.zeros(len(S_GRID))
TRAP[:-1] += 0.5 * np.diff(S_GRID)
TRAP[1:] += 0.5 * np.diff(S_GRID)


def ghat(c, g):
    dens = (1.0 + S_GRID / c) ** (-(1.0 + g))
    return F_W @ (dens / (TRAP @ dens))                 # normalised: ghat(0) = 1


def phi(A, c, g):
    gh = np.stack([ghat(c[j], g[j]) for j in range(3)], axis=1)   # (nw, 3), column j = trigger j
    return A[None, :, :] * gh[:, None, :]


def true_spectrum(sp):
    A = np.asarray(sp["A"], float)
    m = np.asarray(sp["m"], float)
    Lam = np.linalg.solve(np.eye(3) - A, m)
    # background fluctuation: Markov-jump lognormal level (mean 1, iid draws, exponential dwell)
    # times the intraday shape: covariance m^2 <s^2> Var(L) exp(-|u| / dwell), Lorentzian spectrum;
    # <s^2> >= 1 adds power, which only gives the alternative more room (conservative)
    global VAR_TRUE
    x = np.linspace(-1, 1, 20001)
    P = np.zeros((NW, 3))
    VAR_TRUE = np.zeros(3)
    for k in range(3):
        s = (1 + sp["depth"][k] * x * x + sp["skew"][k] * x) / (1 + sp["depth"][k] / 3)
        var = m[k] ** 2 * np.mean(s * s) * (np.exp(sp["lev_sd"] ** 2) - 1)
        tau = sp["dwell"]
        VAR_TRUE[k] = var
        P[:, k] = 2 * var * tau / (1 + (W * tau) ** 2)
    Phi = phi(A, np.asarray(sp["c"], float), np.asarray(sp["g"], float))
    M = np.linalg.inv(np.eye(3)[None] - Phi)
    B = np.zeros((NW, 3, 3))
    B[:, range(3), range(3)] = Lam[None, :] + P
    S = M @ B @ np.conj(np.transpose(M, (0, 2, 1)))
    T = G.N_DAYS * G.SESSION * (1 - sp["outage_frac"])
    return A, Lam, S, T


# Optional restriction on the alternative's level (RESTRICT = (tau_min, var_factor)): the
# correlation of the level at lag u is at least 1 - u / tau_min, i.e. its structure function
# E[(mu(t+u) - mu(t))^2] = (1/pi) int P(w) (1 - cos w u) dw <= 2 Var' u / tau_min, with the
# alternative's background variance Var' at most var_factor times the truth's (the low band,
# left out of the fit, would show a larger one). Only the band's share of the structure function
# is constrained, which loosens the restriction (conservative). The inner problem is convex in
# q = 1/b; its dual value (a lower bound on the constrained minimum) is used, so the reported KL
# is again a lower bound.
RESTRICT = None
FAST = False
# alternative kernels: c' (s) and gamma' ranges; default = essentially free. With --kernel-bounds the
# alternative must use c' in [1, 10] s and gamma' in [0.4, 0.9] (the generator's ranges).
KERNEL_BOUNDS = ((0.05, 600.0), (0.05, 5.0))
U_LAGS = np.array([2.0, 5, 10, 20, 50, 100, 200, 400, 600])
C_WU = (1 - np.cos(W[:, None] * U_LAGS[None, :])) * DW[:, None] / np.pi     # (nw, nu)
VAR_TRUE = None                                                             # set per dataset


def _inner_restricted(yk, lam_k, var_k, wts):
    """min over b >= lam_k of sum wts (yk / b + log b) s.t. C_WU^T (b - lam_k) <= R (dual value)."""
    tau_min, factor = RESTRICT
    Rt = 2 * factor * var_k * U_LAGS / tau_min + C_WU.T @ np.full(NW, lam_k)
    Cn = C_WU / Rt[None, :]                  # normalised constraints: sum_w Cn[w, u] / q_w <= 1

    def neg_dual(lam):
        eta = Cn @ lam
        q = (wts + np.sqrt(wts * wts + 4 * wts * yk * eta)) / (2 * wts * yk)
        q = np.minimum(q, 1.0 / lam_k)
        slack = Cn.T @ (1 / q) - 1.0
        val = np.sum(wts * (yk * q - np.log(q))) + lam @ slack
        return -val, -slack                  # envelope theorem: d(dual)/d(lam) = slack

    from scipy.optimize import minimize as _min
    best = None
    for lam0 in (0.0, 0.1, 10.0):
        r = _min(neg_dual, np.full(len(U_LAGS), lam0), jac=True, method="L-BFGS-B",
                 bounds=[(0, None)] * len(U_LAGS), options={"maxiter": 500})
        best = -r.fun if best is None else max(best, -r.fun)
    return best                              # any lam >= 0 gives a valid lower bound


def kl(theta, S, Lam, T):
    A = theta[:9].reshape(3, 3)
    c, g = np.exp(theta[9:12]), np.exp(theta[12:15])
    IminusPhi = np.eye(3)[None] - phi(A, c, g)
    Y = IminusPhi @ S @ np.conj(np.transpose(IminusPhi, (0, 2, 1)))
    yd = np.real(np.einsum("wkk->wk", Y))
    _, logdet = np.linalg.slogdet(Y)
    if RESTRICT is None:
        b = np.maximum(yd, Lam[None, :])
        D = np.sum(yd / b + np.log(b), axis=1) - np.real(logdet) - 3.0
        return T / (2 * np.pi) * float(np.sum(np.maximum(D, 0.0) * DW))
    total = -float(np.sum((np.real(logdet) + 3.0) * DW))
    for k in range(3):
        total += _inner_restricted(np.maximum(yd[:, k], 1e-12), Lam[k], VAR_TRUE[k], DW)
    return T / (2 * np.pi) * max(total, 0.0)


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def frac(A, Lam):
    return (A @ Lam) / Lam                              # expected share of triggered events


def targets(A0, Lam):
    out = []
    for i in range(3):
        for j in range(3):
            for sgn in (+1, -1):
                v = A0[i, j] + sgn * TOL["A"]
                # --fast: diagonal entries only (on #381730 every off-diagonal shift was >= 4 nats
                # under the same restrictions; the diagonal, rho and f were the weak ones)
                if v >= 0 and (i == j or not FAST):
                    out.append((f"A[{i}][{j}]", sgn, v, lambda th, i=i, j=j, v=v: th[3 * i + j] - v))
    r0 = rho(A0)
    for sgn in (+1, -1):
        v = r0 + sgn * TOL["rho"]
        if 0 <= v < 1:
            out.append(("rho", sgn, v, lambda th, v=v: rho(th[:9].reshape(3, 3)) - v))
    f0 = frac(A0, Lam)
    for i in range(3):
        for sgn in (+1, -1):
            v = f0[i] + sgn * TOL["f"]
            if 0 <= v <= 1:
                out.append((f"f[{i}]", sgn, v, lambda th, i=i, v=v: frac(th[:9].reshape(3, 3), Lam)[i] - v))
    return out


def solve(name, sp, rng):
    A0, Lam, S, T = true_spectrum(sp)
    th0 = np.concatenate([A0.ravel(), np.log(sp["c"]), np.log(sp["g"])])
    assert kl(th0, S, Lam, T) < 1e-6, "the truth must have KL 0"
    cons_base = [{"type": "ineq", "fun": lambda th: (np.eye(3) - th[:9].reshape(3, 3)) @ Lam},
                 {"type": "ineq", "fun": lambda th: 0.995 - rho(th[:9].reshape(3, 3))}]
    cb, gb = KERNEL_BOUNDS
    bounds = [(0, 1.5)] * 9 + [(np.log(cb[0]), np.log(cb[1]))] * 3 + [(np.log(gb[0]), np.log(gb[1]))] * 3
    rows = []
    weak = None
    if RESTRICT is not None and KERNEL_BOUNDS[0][1] > 100 and (HERE / "identifiability.json").exists():
        # a restriction can only raise KL: re-check only what the unrestricted run found weak
        weak = {(r["quantity"], r["shift"]) for r in json.loads((HERE / "identifiability.json").read_text())
                if r["dataset"] == name and (r["min_kl_nats"] is None or r["min_kl_nats"] < 20)}
    for label, sgn, v, eq in targets(A0, Lam):
        if weak is not None and (label, sgn) not in weak:
            continue
        best = None
        starts = [th0.copy()]
        for _ in range(0 if FAST else (3 if RESTRICT is None else 1)):   # --fast: truth start only
            st = th0.copy()
            st[:9] = np.clip(A0.ravel() + rng.normal(0, 0.08, 9), 0, 1)
            st[9:] += rng.normal(0, 0.7, 6)
            starts.append(st)
        if label.startswith("A["):
            for st in starts:
                st[int(label[2]) * 3 + int(label[5])] = v
        for st in starts:
            res = minimize(kl, st, args=(S, Lam, T), method="SLSQP", bounds=bounds,
                           constraints=cons_base + [{"type": "eq", "fun": eq}],
                           options={"maxiter": 400, "ftol": 1e-6})
            if abs(eq(res.x)) < 1e-4 and np.all((np.eye(3) - res.x[:9].reshape(3, 3)) @ Lam >= -1e-9):
                val = kl(res.x, S, Lam, T)
                if best is None or val < best[0]:
                    best = (val, res.x)
        rows.append({"dataset": name, "quantity": label, "shift": sgn, "target": round(v, 4),
                     "min_kl_nats": None if best is None else round(best[0], 1),
                     "best_alternative_A": None if best is None else np.round(best[1][:9].reshape(3, 3), 3).tolist()})
        print(f"{name} {label:8s} {'+' if sgn > 0 else '-'}tol -> min KL = "
              f"{'n/a' if best is None else f'{best[0]:.1f}'} nats", flush=True)
    return rows


def main():
    import sys
    global RESTRICT
    tag = ""
    if len(sys.argv) >= 4 and sys.argv[1] == "--restrict":
        RESTRICT = (float(sys.argv[2]), float(sys.argv[3]))
        tag = f"_restricted_tau{int(RESTRICT[0])}_var{RESTRICT[1]:g}"
        print(f"restriction: level correlation >= 1 - u/{RESTRICT[0]:g}, variance <= {RESTRICT[1]:g} x truth")
    global KERNEL_BOUNDS, FAST
    FAST = "--fast" in sys.argv
    if FAST:
        tag += "_fast"
    if "--kernel-bounds" in sys.argv:
        KERNEL_BOUNDS = ((1.0, 10.0), (0.4, 0.9))
        tag += "_kernelbounds"
        print("kernel bounds: c in [1, 10] s, gamma in [0.4, 0.9]")
    rng = np.random.default_rng(20261017)
    rows = []
    for key, sp in G.SPECS.items():
        if key.startswith("hidden/"):
            rows += solve("hidden_" + key.split("_")[-1], sp, rng)
    (HERE / f"identifiability{tag}.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    print("\nper dataset: smallest KL over every scored quantity and both directions")
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds and r["min_kl_nats"] is not None]
        w = min(sub, key=lambda r: r["min_kl_nats"])
        print(f"  {ds}: {w['min_kl_nats']:.1f} nats ({w['quantity']} {'+' if w['shift'] > 0 else '-'}tol)")


if __name__ == "__main__":
    main()
