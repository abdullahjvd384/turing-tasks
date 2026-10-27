"""Replace the comparator's eigendecomposition of the lattice generator (unstable: the generator is non-normal and
nearly defective) by uniform time stepping with one matrix exponential per segment (scipy.linalg.expm of G dt)."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/evidence/comparator.py"
s = p.read_text(encoding="utf-8")
start = s.index("def lattice_densities(")
end = s.index("class Lik:")
new = '''def lattice_densities(tgrid, L, v, Q, D, back=0.6, nsteps=1500):
    """State-resolved first-passage density matrices F_L(t)[i, j] on tgrid from the lattice chain: the probability
    row vectors of the K start cells are propagated on a uniform time grid by repeated multiplication with
    P = expm(G dt) (one matrix exponential per call; stable, unlike an eigendecomposition of the non-normal G), the
    absorption flux of state j is p(last cell of j) * forward rate of j, and the flux is interpolated at tgrid."""
    from scipy.linalg import expm
    n = NCELL
    h = (L + back) / n
    m = int(round(back / h - 0.5))
    dim = K * n
    G = np.zeros((dim, dim))
    fwd = np.zeros(K)
    idx = np.arange(n)
    for k in range(K):
        pe = v[k] * h / D
        a = D / h ** 2 * pe / (1.0 - np.exp(-pe))      # forward rate (Scharfetter-Gummel)
        b = D / h ** 2 * pe / (np.exp(pe) - 1.0)       # backward rate
        fwd[k] = a
        base = k * n
        G[base + idx[:-1], base + idx[1:]] += a
        G[base + idx[1:], base + idx[:-1]] += b
        G[base + idx, base + idx] -= a                 # leaving forward (last cell: into the absorber)
        G[base + idx[1:], base + idx[1:]] -= b         # leaving backward (cell 0 reflects)
    for i in range(K):
        for j in range(K):
            G[i * n:(i + 1) * n, j * n:(j + 1) * n] += Q[i, j] * np.eye(n)
    tmax = float(tgrid[-1]) * 1.02
    dt = tmax / nsteps
    P = expm(G * dt)
    last = np.array([j * n + n - 1 for j in range(K)])
    p = np.zeros((K, dim))
    for i in range(K):
        p[i, i * n + m] = 1.0
    times = np.arange(nsteps + 1) * dt
    flux = np.zeros((nsteps + 1, K, K))
    flux[0] = p[:, last] * fwd[None, :]
    for step in range(1, nsteps + 1):
        p = p @ P
        flux[step] = p[:, last] * fwd[None, :]
    out = np.empty((len(tgrid), K, K))
    for i in range(K):
        for j in range(K):
            out[:, i, j] = np.interp(tgrid, times, flux[:, i, j])
    return np.maximum(out, 1e-300)


'''
s = s[:start] + new + s[end:]
s = s.replace("the\n    state-resolved first-passage density matrices are the absorption fluxes of exp(G t), obtained from one\n    eigendecomposition of the lattice generator per segment (no Laplace transform, no root selection);",
              "the\n    state-resolved first-passage density matrices are the absorption fluxes of exp(G t), obtained by uniform time\n    stepping with one matrix exponential of the lattice generator per segment (no Laplace transform, no root selection);")
s = s.replace("NCELL = 120", "NCELL = 100")
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("comparator patched")
