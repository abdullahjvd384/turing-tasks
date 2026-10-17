"""Identifiability of the scored quantities under the stated model (shared activity level).

usage: python identifiability.py            (writes identifiability.json; log in logs/identifiability.log)

Question (post-eval Task Clarity check 4): the instruction does not give the form of the shared
activity level. Could another parameter set that obeys everything the instruction states (linear
3-type Hawkes, truncated power-law kernels on [0, 600] s, one activity level shared by the three
instruments and multiplying each instrument's time-of-day shape, not influenced by the events)
produce the same observed data while a scored quantity differs by at least its tolerance?

Method (second-order, Whittle), as for #381730 but with the shared level. For a stationary
Hawkes process with a Cox background
    S(w) = M(w) B(w) M(w)^H,   M = (I - Phi(w))^-1,   Phi_ij(w) = A_ij ghat_j(w),
    B(w) = diag(Lambda) + p(w) G,
where Lambda is the vector of mean event rates (every point process has the spectral floor
Lambda), p >= 0 is the spectrum of the shared level and G = diag(m) H diag(m) with m the mean
background rates and H_ij = E[s_i s_j] the session averages of the shape products (H = 11^T + a
PSD matrix, because each shape has mean 1). The alternative may use ANY level spectrum p' >= 0
(chosen per frequency, on a fine log grid) and ANY shapes (H' = 11^T + C C^T, C free lower
triangular), with m' = (I - A') Lambda. For a candidate (A', c', gamma', C) the Whittle divergence
    D(w) = tr(S S'^-1) - log det(S S'^-1) - 3
is minimised over p'(w), and KL = T / (2 pi) * int D(w) dw is the expected log-likelihood ratio
between the truth and the best such alternative over the observed time T.

For every hidden dataset and every scored quantity (each A_ij, the spectral radius, each
endogenous fraction), the alternative is pushed to truth +/- tolerance (equality constraint) and KL
is minimised over all free parameters, subject to A' >= 0, spectral radius < 1 and a non-negative
mean background. Conservative choices (each can only lower KL): only frequencies above 2 pi / 3600
s (the shape has no features shorter than about an hour); the level's stated bounds (standard
deviation at most its mean, correlation at least 0.8 one minute apart) are NOT imposed on the
alternative; second-order information is only part of the information in the data; free
alternative kernels (c' in [0.05, 600] s, gamma' in [0.05, 5]).
"""
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

HERE = Path(__file__).resolve().parent
GEN = HERE.parents[1] / "tests" / "generate_data.py"            # as shipped: solution/evidence/ -> tests/
if not GEN.exists():                                            # in the author's repository
    GEN = HERE.parents[2] / "tasks" / "task-390027" / "tests" / "generate_data.py"
spec = importlib.util.spec_from_file_location("gen", GEN)
G = importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

TOL = {"A": 0.10, "rho": 0.07, "f": 0.10}            # = tests/test_state.py TOL_A, TOL_RHO, TOL_F
L_CUT = 600.0
W = np.geomspace(2 * np.pi / 3600.0, 30.0, 240)
DW = np.gradient(W)
P_GRID = np.concatenate([[0.0], np.geomspace(1e-3, 1e7, 160)])    # level spectrum values tried

K = 12.0
S_GRID = L_CUT * np.expm1(K * np.linspace(0, 1, 700)) / np.expm1(K)


def _linear_fourier_weights(s, w):
    """Matrix F (n_w x n_s): int g(s) e^{-i w s} ds = F @ g for g linear between grid points."""
    a, b = s[:-1], s[1:]
    h = b - a
    iw = 1j * w[:, None]
    Ea, Eb = np.exp(-iw * a), np.exp(-iw * b)
    I0 = (Ea - Eb) / iw
    I1 = -h * Eb / iw + (Ea - Eb) / iw ** 2
    R = I1 / h
    Lw = I0 - R
    small = np.abs(w[:, None] * h) < 1e-4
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
    return F_W @ (dens / (TRAP @ dens))


def phi(A, c, g):
    gh = np.stack([ghat(c[j], g[j]) for j in range(3)], axis=1)
    return A[None, :, :] * gh[:, None, :]


def shape_gram(sp):
    x = np.linspace(-1, 1, 20001)
    s = np.stack([(1 + sp["depth"][k] * x * x + sp["skew"][k] * x) / (1 + sp["depth"][k] / 3) for k in range(3)])
    return (s @ s.T) / s.shape[1]


def true_spectrum(sp):
    A = np.asarray(sp["A"], float)
    m = np.asarray(sp["m"], float)
    Lam = np.linalg.solve(np.eye(3) - A, m)
    H = shape_gram(sp)
    Gm = np.diag(m) @ H @ np.diag(m)
    tau, var = sp["dwell"], np.exp(sp["lev_sd"] ** 2) - 1
    p = 2 * var * tau / (1 + (W * tau) ** 2)                      # Markov-jump level, mean 1
    Phi = phi(A, np.asarray(sp["c"], float), np.asarray(sp["g"], float))
    M = np.linalg.inv(np.eye(3)[None] - Phi)
    B = np.diag(Lam)[None] + p[:, None, None] * Gm[None]
    S = M @ B @ np.conj(np.transpose(M, (0, 2, 1)))
    T = G.N_DAYS * G.SESSION * (1 - sp["outage_frac"])
    return A, Lam, S, T, H


def unpack(theta, Lam):
    A = theta[:9].reshape(3, 3)
    c, g = np.exp(theta[9:12]), np.exp(theta[12:15])
    C = np.zeros((3, 3))
    C[np.tril_indices(3)] = theta[15:21]
    H = np.ones((3, 3)) + C @ C.T
    m = (np.eye(3) - A) @ Lam
    return A, c, g, H, m


def kl(theta, S, Lam, T):
    A, c, g, H, m = unpack(theta, Lam)
    Gm = np.diag(m) @ H @ np.diag(m)
    IminusPhi = np.eye(3)[None] - phi(A, c, g)
    Y = IminusPhi @ S @ np.conj(np.transpose(IminusPhi, (0, 2, 1)))
    _, logdetY = np.linalg.slogdet(Y)
    # whiten by diag(Lambda): Bt = I + p Gt, Gt = L^-1/2 Gm L^-1/2 = U diag(gk) U^T
    li = 1 / np.sqrt(Lam)
    Gt = li[:, None] * Gm * li[None, :]
    gk, U = np.linalg.eigh(Gt)
    gk = np.maximum(gk, 0)
    Yt = li[None, :, None] * Y * li[None, None, :]
    z = np.real(np.einsum("ki,wkl,li->wi", U, Yt, U))                  # (nw, 3)
    f = (z[:, None, :] / (1 + P_GRID[None, :, None] * gk[None, None, :])
         + np.log1p(P_GRID[None, :, None] * gk[None, None, :])).sum(axis=2)   # (nw, np)
    D = f.min(axis=1) + np.sum(np.log(Lam)) - np.real(logdetY) - 3.0
    return T / (2 * np.pi) * float(np.sum(np.maximum(D, 0.0) * DW))


def rho(A):
    return float(np.max(np.abs(np.linalg.eigvals(A))))


def frac(A, Lam):
    return (A @ Lam) / Lam


def targets(A0, Lam):
    out = []
    for i in range(3):
        for j in range(3):
            for sgn in (+1, -1):
                v = A0[i, j] + sgn * TOL["A"]
                # off-diagonal entries are pinned by the cross-spectra (all >= 13 nats on #381730
                # even with three free level spectra); the shared level is far more constrained
                if v >= 0 and i == j:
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
    A0, Lam, S, T, H0 = true_spectrum(sp)
    C0 = np.linalg.cholesky(H0 - np.ones((3, 3)) + 1e-9 * np.eye(3))
    th0 = np.concatenate([A0.ravel(), np.log(sp["c"]), np.log(sp["g"]), C0[np.tril_indices(3)]])
    k0 = kl(th0, S, Lam, T)
    assert k0 < 1.0, f"the truth must have KL ~0 (got {k0}; grid resolution)"
    cons = [{"type": "ineq", "fun": lambda th: (np.eye(3) - th[:9].reshape(3, 3)) @ Lam},
            {"type": "ineq", "fun": lambda th: 0.995 - rho(th[:9].reshape(3, 3))}]
    bounds = [(0, 1.5)] * 9 + [(np.log(0.05), np.log(600))] * 3 + [(np.log(0.05), np.log(5))] * 3 + [(-5, 5)] * 6
    rows = []
    for label, sgn, v, eq in targets(A0, Lam):
        best = None
        starts = [th0.copy()]
        for _ in range(0 if FAST else 2):              # --fast: start from the truth only
            st = th0.copy()
            st[:9] = np.clip(A0.ravel() + rng.normal(0, 0.08, 9), 0, 1)
            st[9:15] += rng.normal(0, 0.7, 6)
            st[15:] += rng.normal(0, 0.3, 6)
            starts.append(st)
        if label.startswith("A["):
            for st in starts:
                st[int(label[2]) * 3 + int(label[5])] = v
        for st in starts:
            res = minimize(kl, st, args=(S, Lam, T), method="SLSQP", bounds=bounds,
                           constraints=cons + [{"type": "eq", "fun": eq}], options={"maxiter": 300, "ftol": 1e-6})
            if abs(eq(res.x)) < 1e-4 and np.all((np.eye(3) - res.x[:9].reshape(3, 3)) @ Lam >= -1e-9):
                val = kl(res.x, S, Lam, T) - k0
                if best is None or val < best[0]:
                    best = (val, res.x)
        rows.append({"dataset": name, "quantity": label, "shift": sgn, "target": round(v, 4),
                     "min_kl_nats": None if best is None else round(max(best[0], 0.0), 1),
                     "best_alternative_A": None if best is None else np.round(best[1][:9].reshape(3, 3), 3).tolist()})
        print(f"{name} {label:8s} {'+' if sgn > 0 else '-'}tol -> min KL = "
              f"{'n/a' if best is None else f'{max(best[0], 0):.1f}'} nats", flush=True)
    return rows, k0


FAST = False


def main():
    import sys
    global FAST
    FAST = "--fast" in sys.argv
    only = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), None)
    rng = np.random.default_rng(20261017)
    rows = []
    for key, sp in G.SPECS.items():
        if key.startswith("hidden/") and (only is None or "hidden_" + key.split("_")[-1] in only):
            r, k0 = solve("hidden_" + key.split("_")[-1], sp, rng)
            print(f"  (KL of the truth itself on the p grid: {k0:.3f} nats, subtracted)", flush=True)
            rows += r
    out = "identifiability.json" if only is None else f"identifiability_{'_'.join(only)}.json"
    (HERE / out).write_text(json.dumps(rows, indent=1), encoding="utf-8")
    vals = [r["min_kl_nats"] for r in rows if r["min_kl_nats"] is not None]
    print(f"\n{len(vals)} shifts: min KL {min(vals):.1f} nats, median {float(np.median(vals)):.1f}")
    for ds in sorted({r["dataset"] for r in rows}):
        sub = [r for r in rows if r["dataset"] == ds and r["min_kl_nats"] is not None]
        w = min(sub, key=lambda r: r["min_kl_nats"])
        print(f"  {ds}: {w['min_kl_nats']:.1f} nats ({w['quantity']} {'+' if w['shift'] > 0 else '-'}tol)")


if __name__ == "__main__":
    main()
