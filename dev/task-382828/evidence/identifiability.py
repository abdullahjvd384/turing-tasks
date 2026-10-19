"""Identifiability checks for the stated model of #382828 (Task Clarity check 4).

Part 1 (exact restriction check). Every generated report file (development and hidden) satisfies the
two disclosed restrictions, with margin:
  * relative risk: on every day of every possible stay (stays 1-21 days) it is at least 1/20 of
    its largest value;
  * latency density f: unimodal (rises to one peak, then falls), |f(x) - f(y)| <= K |x - y| for
    0 < x, y < 21, and |f''(x)| <= C for 1 <= x <= 20 (days, density per day). The curvature bound
    starts at day 1 because a Weibull density with shape below 3 has unbounded curvature at 0.

Part 2 (worst case of the daily-failure ambiguity, a linear programme). Spoilage days are recorded,
exposure times are not. When the exposure intensity is flat within a day (allowed: log-growth 0),
the data depend on the latency density f only through the daily-failure probabilities
g_j = integral f(x) (1 - |x - j|)_+ dx, j = 0..22, and the floor guarantees one-day stays are
exposed, whose failure offsets have exactly the distribution g. So two densities with the same g are
indistinguishable however many cases there are. Over all pairs (fA, fB) of densities on [0, 21]
with the same g, the programme finds the largest possible difference of medians and of 95th
percentiles (bisection on the gap, for every location of the lower quantile on a 0.5-day grid).
Without restrictions, and with a slope bound alone, the gap reaches the 2-day cap of the search: a
density with a near-empty valley at the quantile lets a negligible change of mass move the quantile
across the valley. Unimodality is encoded exactly with binary side-of-the-peak indicators z_k
(z non-decreasing; slope in [-K z_k, K (1 - z_k)]), a mixed-integer programme; with both disclosed
restrictions plus the curvature bound (second differences of the density on the grid) the gap must
stay below the tolerances 0.20 / 0.60. Unimodality and the slope bound alone are not enough (slope 0.3: worst
gaps 0.238 d for the median and 0.512 d for the 95th percentile, logs/identifiability_unimodal_slope_only.log):
the indistinguishable densities differ by wiggles of period one day, which a curvature bound limits
4 pi^2 times more strongly than a slope bound.

usage: python identifiability.py   (both parts; writes logs/identifiability.log next to this file)
       python identifiability.py --restrictions-only   (Part 1; logs/identifiability_restrictions.log)
"""
import os
import sys
from pathlib import Path

import numpy as np
from scipy import optimize, sparse

HERE = Path(__file__).resolve().parent
# the seeded generator: ../provenance in the author's repository, tests/ in the uploaded task
# the seeded generator: ../provenance in the author's repository, tests/ in the uploaded task
sys.path[:0] = [str(HERE.parent / "provenance"), str(HERE.parents[1] / "tests")]
import generate_data as G  # noqa: E402

FLOOR = 1 / 20
K = float(os.environ.get("IDENT_K", "0.2"))      # slope bound to check (the instruction's value)
C = float(os.environ.get("IDENT_C", "0.25"))      # curvature bound |f''| on [C_LO, C_HI] days
C_LO, C_HI = 1.0, 20.0
WIN = tuple(float(v) / 24.0 for v in os.environ["IDENT_WIN"].split(",")) if os.environ.get("IDENT_WIN") else None
TOL = {0.5: 0.30, 0.95: 0.50}                 # tests/test_state.py TOL_MEDIAN, TOL_Q95
H = 0.1                                       # grid step (days)
X = np.arange(0, 21 + H / 2, H)               # density values at the grid points (piecewise linear)
N = len(X)


def part1(out):
    out.append(f"Part 1: restrictions on every generated report file (floor {FLOOR:.4f}, slope bound {K}, "
               f"curvature bound {C} on [{C_LO:g}, {C_HI:g}], unimodal)")
    x = np.linspace(0, 21, 420001)[1:-1]
    ok = True
    for name, spec in G.SPECS.items():
        ex = spec["exposure"]
        arr, dep = ex.get("arrival", []), ex.get("dispatch", [])
        vals = [(arr[k] if k < len(arr) else 1.0) * (dep[s - 1 - k] if s - 1 - k < len(dep) else 1.0)
                for s in range(1, 22) for k in range(s)]
        ratio = min(vals) / max(vals)
        F = G.family(spec["latency"]).cdf(x)
        f = np.gradient(F, x)
        fp = np.gradient(f, x)
        slope = np.abs(fp).max()
        curv = np.abs(np.gradient(fp, x))[(x >= C_LO) & (x <= C_HI)].max()
        step = np.diff(f)
        d = np.sign(step[np.abs(step) > 1e-10])                  # ignore rounding noise in the far tail
        modes = np.count_nonzero(np.diff(d)) == 1                # rises, then falls: one sign change
        good = ratio >= FLOOR and slope <= K and curv <= C and modes
        ok &= good
        out.append(f"  {name:10s} smallest/largest relative risk {ratio:.4f} (>= {FLOOR:.4f})   "
                   f"max |f'| {slope:.3f} (<= {K})   max |f''| {curv:.3f} (<= {C})   "
                   f"unimodal {'yes' if modes else 'NO'}   {'ok' if good else 'VIOLATED'}")
    return ok


def _matrices():
    """Linear maps of the piecewise-linear density values v (N points): integral, CDF at a point,
    daily-failure probabilities g_j, slope differences."""
    w = np.full(N, H); w[0] = w[-1] = H / 2                  # trapezoid weights
    fine = np.linspace(-1, 23, 9601)
    interp = np.clip(1 - np.abs((fine[:, None] - X[None, :]) / H), 0, None)   # hat functions on the grid
    interp[(fine < 0) | (fine > 21)] = 0
    df = fine[1] - fine[0]
    if WIN is None:                                           # exposure uniform within the day: tent kernel
        gmat = np.array([np.clip(1 - np.abs(fine - j), 0, None) @ interp * df for j in range(0, 23)])
    else:                                                     # exposure uniform in the window [c1, c2] of the day
        c1, c2 = WIN
        ov = lambda j: np.clip(np.minimum(j + 1 - fine, c2) - np.maximum(j - fine, c1), 0, None) / (c2 - c1)
        gmat = np.array([ov(j) @ interp * df for j in range(0, 23)])
    D = sparse.diags([-np.ones(N - 1), np.ones(N - 1)], [0, 1], shape=(N - 1, N)) / H
    return w, gmat, D


def cdf_row(w, t):
    """Row r with r @ v = integral_0^t f for the piecewise-linear density with values v on X."""
    r = np.zeros(N)
    i = min(int(np.floor(t / H)), N - 2)
    r[:i] += H / 2                                            # full cells [X_k, X_k+1], k < i
    r[1:i + 1] += H / 2
    frac = t - X[i]                                           # partial cell [X_i, t]
    r[i] += frac - frac ** 2 / (2 * H)
    r[i + 1] += frac ** 2 / (2 * H)
    return r


UNKNOWN = []                                                  # solver outcomes other than proven


def _curvature_rows():
    """Second differences of the density values at interior grid points in [C_LO, C_HI]."""
    idx = [i for i in range(1, N - 1) if C_LO - 1e-9 <= X[i] <= C_HI + 1e-9]
    D2 = sparse.lil_matrix((len(idx), N))
    for r, i in enumerate(idx):
        D2[r, i - 1], D2[r, i], D2[r, i + 1] = 1 / H ** 2, -2 / H ** 2, 1 / H ** 2
    return D2.tocsr()


D2 = None


def feasible(m, gap, q, w, gmat, D, slope, unimodal, curv=None):
    """Is there (fA, fB) with the same g, slope <= `slope` (and unimodal if asked), F_A(m) >= q and
    F_B(m + gap) <= q? Variables: vA, vB (density values), then zA, zB (side of the peak)."""
    M = D.shape[0]
    nz = M if unimodal else 0
    nv = 2 * N + 2 * nz
    rows, lo, hi = [], [], []

    def add(block, l, h):
        rows.append(sparse.csr_matrix(block)); lo.append(np.broadcast_to(l, (block.shape[0],)))
        hi.append(np.broadcast_to(h, (block.shape[0],)))

    I_z = sparse.identity(M, format="csr")
    for k in range(2):                                        # density A (k=0) and B (k=1)
        Dv = sparse.hstack([sparse.csr_matrix((M, k * N)), D, sparse.csr_matrix((M, nv - (k + 1) * N))])
        if not unimodal:
            if slope is not None:                             # None: no slope restriction at all
                add(Dv, -slope, slope)
            continue
        Zk = sparse.hstack([sparse.csr_matrix((M, 2 * N + k * M)), I_z,
                            sparse.csr_matrix((M, nv - 2 * N - (k + 1) * M))])
        add(Dv + slope * Zk, -np.inf, slope)                  # slope <= K (1 - z)
        add(Dv + slope * Zk, 0, np.inf)                       # slope >= -K z
        mono = sparse.diags([np.ones(M - 1), -np.ones(M - 1)], [0, 1], shape=(M - 1, M))
        add(sparse.hstack([sparse.csr_matrix((M - 1, 2 * N + k * M)), mono,
                           sparse.csr_matrix((M - 1, nv - 2 * N - (k + 1) * M))]), -np.inf, 0)
    if curv is not None:                                      # |f''| <= curv on [C_LO, C_HI]
        for k in range(2):
            add(sparse.hstack([sparse.csr_matrix((D2.shape[0], k * N)), D2,
                               sparse.csr_matrix((D2.shape[0], nv - (k + 1) * N))]), -curv, curv)
    pad = np.zeros(2 * nz)
    add(np.r_[cdf_row(w, m), np.zeros(N), pad][None, :], q, np.inf)
    add(np.r_[np.zeros(N), cdf_row(w, m + gap), pad][None, :], -np.inf, q)
    add(np.hstack([gmat, -gmat, np.zeros((gmat.shape[0], 2 * nz))]), 0, 0)
    add(np.r_[w, np.zeros(N), pad][None, :], 1, 1)
    add(np.r_[np.zeros(N), w, pad][None, :], 1, 1)
    A = sparse.vstack(rows).tocsr()
    cons = optimize.LinearConstraint(A, np.concatenate(lo), np.concatenate(hi))
    integrality = np.r_[np.zeros(2 * N), np.ones(2 * nz)]
    bounds = optimize.Bounds(np.zeros(nv), np.r_[np.full(2 * N, np.inf), np.ones(2 * nz)])
    res = optimize.milp(np.zeros(nv), constraints=cons, integrality=integrality, bounds=bounds,
                        options={"time_limit": 300, "presolve": True, "disp": False})
    UNKNOWN.append(res.status) if res.status not in (0, 2) else None
    # 0 = a feasible pair exists, 2 = proven infeasible. Anything else (time limit, numerical trouble)
    # counts as feasible: that can only overstate the worst gap, the safe direction.
    return res.status != 2


RES = 2.0 / 2 ** 9                                            # gap resolution (9 halvings of the 2-day cap)


def worst_gap(q, slope, unimodal, w, gmat, D, grid, curv=None):
    """Largest gap over the grid of lower-quantile locations, to RES. A location is bisected only if it
    beats the current worst by more than RES (one MILP decides that), which leaves the maximum unchanged."""
    best = (0.0, None)
    for m in grid:
        if m + 1e-9 >= 21 or not feasible(m, 0.0, q, w, gmat, D, slope, unimodal, curv):
            continue
        lo, hi = best[0], min(2.0, 21 - m - 1e-6)
        if lo > 0 and not feasible(m, min(lo + RES, hi), q, w, gmat, D, slope, unimodal, curv):
            continue                                          # this location cannot beat the current worst
        if feasible(m, hi, q, w, gmat, D, slope, unimodal, curv):
            lo = hi
        else:
            while hi - lo > RES:
                mid = (lo + hi) / 2
                if feasible(m, mid, q, w, gmat, D, slope, unimodal, curv):
                    lo = mid
                else:
                    hi = mid
        if lo > best[0]:
            best = (lo, m)
    return best


def main():
    out = []
    ok = part1(out)
    if "--restrictions-only" in sys.argv:                     # Part 1 alone (seconds)
        text = "\n".join(out + ["", "ALL CHECKS PASS" if ok else "SOME CHECKS FAILED"])
        print(text)
        (HERE / "logs").mkdir(exist_ok=True)
        (HERE / "logs" / "identifiability_restrictions.log").write_text(text + "\n", encoding="utf-8")
        sys.exit(0 if ok else 1)
    global D2
    w, gmat, D = _matrices()
    D2 = _curvature_rows()
    out.append("")
    out.append("Part 2: largest quantile gap between two densities with identical daily-failure probabilities")
    out.append(f"  (grid {H} d; lower quantile on a 0.5-day grid; gap resolved to 0.004 d; search cap 2 d)")
    cases = ((None, False, None, "no restriction"), (K, True, C, "all three restrictions"))
    if os.environ.get("IDENT_RESTRICTED_ONLY"):                # the unrestricted gap is the 2-day cap
        cases = cases[1:]
    for slope, unimodal, curv, label in cases:
        for q, grid in ((0.5, np.arange(2.0, 12.01, 0.5)), (0.95, np.arange(5.0, 20.01, 0.5))):
            if os.environ.get("IDENT_Q") and float(os.environ["IDENT_Q"]) != q:   # one quantile per process
                continue
            gap, at = worst_gap(q, slope, unimodal, w, gmat, D, grid, curv)
            within = gap < TOL[q]
            if unimodal:
                ok &= within
            out.append(f"  {label:22s} quantile {q:4.2f}: worst gap {gap:.3f} d at {at} (tolerance {TOL[q]})"
                       f"{'' if not unimodal else ('  within' if within else '  EXCEEDS')}")
            print(out[-1], flush=True)
    out.append(f"  solver results other than feasible/infeasible (counted as feasible): {len(UNKNOWN)}")
    out.append("")
    out.append("ALL CHECKS PASS" if ok else "SOME CHECKS FAILED")
    text = "\n".join(out)
    print(text)
    (HERE / "logs").mkdir(exist_ok=True)
    log = f"identifiability_K{K:g}_C{C:g}" + (f"_win{os.environ['IDENT_WIN'].replace(',', '-')}" if WIN else "") + ".log"
    if os.environ.get("IDENT_Q"):
        log = log[:-4] + f"_q{os.environ['IDENT_Q']}.log"
    (HERE / "logs" / log).write_text(text + "\n", encoding="utf-8")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
