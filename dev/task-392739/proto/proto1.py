import os, sys, time
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 1)
d, r, T = 6, 10, 300_000

# --- sources -------------------------------------------------------------
def src(kind, n):
    if kind == "laplace":
        return rng.laplace(size=n) / np.sqrt(2)
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), n)
    if kind == "bpsk":
        return rng.choice([-1.0, 1.0], n)
    if kind == "ternary":  # P(0)=2/3, P(+-c)=1/6: excess kurtosis 0
        v = rng.choice([-1.0, 0.0, 1.0], n, p=[1 / 6, 2 / 3, 1 / 6])
        return v * np.sqrt(3)
    if kind == "t3":
        return rng.standard_t(3, n) / np.sqrt(3)
    if kind == "skew0":  # two-point, kurtosis 0
        p = (1 - np.sqrt(1 / 3)) / 2
        b = rng.random(n) < p
        a_, b_ = np.sqrt((1 - p) / p), -np.sqrt(p / (1 - p))
        return np.where(b, a_, b_)
    if kind == "arcsine":
        return np.sqrt(2) * np.sin(rng.uniform(0, 2 * np.pi, n))
    if kind == "expo":
        return rng.exponential(size=n) - 1
    raise ValueError(kind)

kinds = ["laplace", "uniform", "bpsk", "ternary", "t3", "skew0", "arcsine", "expo", "ternary", "t3"][:r]

def rand_A():
    while True:
        A = rng.standard_normal((d, r)); A /= np.linalg.norm(A, axis=0)
        G = np.abs(A.T @ A); np.fill_diagonal(G, 0)
        if np.degrees(np.arccos(G.max())) >= 25:
            return A

A = rand_A()
S = np.stack([src(k, T) for k in kinds])
Q, _ = np.linalg.qr(rng.standard_normal((d, d)))
lam = rng.uniform(0.02, 0.2, d)
N = (Q * np.sqrt(lam)) @ rng.standard_normal((d, T))
X = (A @ S + N).T  # T x d

# --- helpers -------------------------------------------------------------
iu = np.triu_indices(d)
wsym = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))

def svec(M):
    return M[..., iu[0], iu[1]] * wsym

def smat(v):
    M = np.zeros(v.shape[:-1] + (d, d), dtype=v.dtype)
    M[..., iu[0], iu[1]] = v / wsym
    M[..., iu[1], iu[0]] = v / wsym
    return M

def angles(Ahat, A):
    C = np.abs(Ahat.T @ A)
    from scipy.optimize import linear_sum_assignment
    ri, ci = linear_sum_assignment(-C)
    return np.degrees(np.arccos(np.clip(C[ri, ci], 0, 1))), ci

def rank1_extract(V, nstart=300, seed=0):
    """unit a with svec(aa^T) in span(V) (V: m x k orthonormal cols)"""
    g = np.random.default_rng(seed)
    sols = []
    for s in range(nstart):
        a = g.standard_normal(d); a /= np.linalg.norm(a)
        for it in range(300):
            w = svec(np.outer(a, a))
            P = smat(V @ (V.T @ w))
            ev, evec = np.linalg.eigh(P)
            j = np.argmax(np.abs(ev))
            an = evec[:, j]
            if abs(an @ a) > 1 - 1e-12:
                a = an; break
            a = an
        obj = np.linalg.norm(V.T @ svec(np.outer(a, a)))
        sols.append((obj, a))
    return sols

def cluster(sols, thr_obj, k):
    sols = sorted(sols, key=lambda t: -t[0])
    out = []
    for obj, a in sols:
        if obj < thr_obj:
            break
        if all(abs(a @ b) < np.cos(np.radians(5)) for _, b in out):
            out.append((obj, a))
        if len(out) == k:
            break
    return out

# --- reference: CHF Hessians --------------------------------------------
t0 = time.time()
Xc = X - X.mean(0)
Cov = Xc.T @ Xc / T
K = 240
dirs = rng.standard_normal((K, d)); dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
# radius scaled by projected std
sd = np.sqrt(np.einsum("kd,de,ke->k", dirs, Cov, dirs))
rad = rng.uniform(0.6, 2.0, K) / sd
U = dirs * rad[:, None]
XX = svec(Xc[:, :, None] * Xc[:, None, :])  # T x 21
rows = []; wts = []
for b in range(0, K, 40):
    Ub = U[b:b + 40]
    E = np.exp(1j * (Xc @ Ub.T))  # T x kb
    phi = E.mean(0)
    g1 = 1j * (Xc.T @ E) / T  # d x kb
    g2 = -(XX.T @ E) / T  # 21 x kb
    for j in range(Ub.shape[0]):
        H = smat(g2[:, j]) / phi[j] - np.outer(g1[:, j], g1[:, j]) / phi[j] ** 2
        D = H + Cov
        v = svec(D)
        rows += [v.real, v.imag]; wts += [abs(phi[j])] * 2
M = np.array(rows) * np.array(wts)[:, None]
sv = np.linalg.svd(M, compute_uv=False)
print("phi range", np.min(wts), np.max(wts))
print("CHF singular values:", np.round(sv, 4))
_, _, Vt = np.linalg.svd(M, full_matrices=False)
V = Vt[:r].T
sols = rank1_extract(V)
cl = cluster(sols, 0.95, r)
Ahat = np.array([a for _, a in cl]).T
print("found", Ahat.shape[1], "objs", np.round([o for o, _ in cl], 4))
ang, ci = angles(Ahat, A)
print("CHF angles (deg):", np.round(ang, 2), [kinds[c] for c in ci], "time", round(time.time() - t0, 1))

# --- control: 4th-order cumulant ----------------------------------------
m2 = Cov
C4 = np.einsum("ti,tj,tk,tl->ijkl", Xc, Xc, Xc, Xc, optimize=True) / T
C4 -= (np.einsum("ij,kl->ijkl", m2, m2) + np.einsum("ik,jl->ijkl", m2, m2) + np.einsum("il,jk->ijkl", m2, m2))
Mf = C4[iu[0], iu[1]][:, iu[0], iu[1]] * wsym[:, None] * wsym[None, :]
ev = np.linalg.eigvalsh(Mf)
print("cum4 eigenvalues:", np.round(sorted(np.abs(ev))[::-1], 3))
ew, evec = np.linalg.eigh(Mf)
order = np.argsort(-np.abs(ew))
for rr in (r,):
    V4 = evec[:, order[:rr]]
    cl4 = cluster(rank1_extract(V4), 0.95, rr)
    A4 = np.array([a for _, a in cl4]).T
    if A4.size:
        ang4, ci4 = angles(A4, A)
        print("cum4 r=%d found %d angles" % (rr, A4.shape[1]), np.round(ang4, 2), [kinds[c] for c in ci4])
