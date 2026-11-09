"""Conditioning of the spectral radius for candidate specs: gap to the second eigenvalue, eigenvalue condition number,
and the worst rho change over random non-negative entry perturbations of size <= 0.05."""
import numpy as np
SPECS = {
 "D1": [[.35, .00, .05], [.30, .20, .00], [.00, .25, .30]],
 "D2": [[.15, .40, .00], [.05, .20, .00], [.10, .05, .40]],
 "D3": [[.45, .05, .05], [.05, .35, .05], [.05, .05, .40]],
 "H1": [[.30, .00, .00], [.40, .15, .05], [.00, .35, .20]],
 "H2": [[.10, .40, .00], [.00, .12, .40], [.40, .00, .08]],
 "H3": [[.45, .05, .00], [.05, .40, .05], [.00, .05, .50]],
 "H4": [[.35, .00, .00], [.35, .20, .00], [.30, .00, .22]],
 "H5": [[.25, .10, .00], [.35, .25, .00], [.05, .30, .30]],
 "H6": [[.20, .00, .30], [.05, .15, .00], [.00, .35, .15]],
}
rng = np.random.default_rng(0)
for k, A in SPECS.items():
    A = np.array(A); w, V = np.linalg.eig(A); o = np.argsort(-np.abs(w)); w = w[o]; V = V[:, o]
    wl, U = np.linalg.eig(A.T); ol = np.argsort(-np.abs(wl)); U = U[:, ol]
    v = np.real(V[:, 0]); u = np.real(U[:, 0])
    kappa = np.linalg.norm(u) * np.linalg.norm(v) / abs(u @ v)
    rho = abs(w[0]); worst = 0
    for _ in range(4000):
        E = rng.uniform(-.05, .05, (3, 3)); B = np.maximum(A + E, 0)
        worst = max(worst, abs(np.max(np.abs(np.linalg.eigvals(B))) - rho))
    print(f"{k} rho {rho:.3f} |l2| {abs(w[1]):.3f} gap {rho-abs(w[1]):.3f} kappa {kappa:.2f} worst drho(0.05) {worst:.3f}")
