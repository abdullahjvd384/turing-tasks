"""Enforce the stated class in the reference and the comparator through a bounded parametrisation (rates, hazards,
noise sd inside the stated intervals; onset-law components above the floor; marker means sorted with gaps of at
least 1.5 sigma). Without it a three-state fit of a two-state truth split a state into two with nearly equal marker
means and an out-of-range hazard (hidden_3: h = 0.38, separation 0.27 sigma; hidden_5: h = 0.42, separation 0.19
sigma), moving t10 by 6-10 %."""
import os

TASK = r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\tasks\task-392739"

BOUNDS = '''
# ---------------------------------------------------------------- stated class (instruction.md), enforced by the parametrisation
A_FLOOR = 0.02            # every onset-law component at least 0.02
RATE_LO, RATE_HI = 0.004, 0.5     # direct transition rates per month
H_LO, H_HI = 0.002, 0.3           # progression hazards per month
D_LO, D_HI = 0.002, 0.1           # loss-to-follow-up hazards per month
S_LO, S_HI = 0.3, 1.5             # marker sd
SEP = 1.5                         # marker means of distinct states at least SEP * sigma apart


def _bounded(t, lo, hi):
    return lo + (hi - lo) / (1.0 + np.exp(-np.asarray(t, float)))


def _unbounded(x, lo, hi):
    p = np.clip((np.asarray(x, float) - lo) / (hi - lo), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def unpack(theta, K):
    """theta = [alpha logits (K-1)] [rate logits K(K-1)] [h logits K] [d logits K] [sigma logit] [mu_1] [log gaps (K-1)]
    -> alpha, Q, h, d, mu, sigma inside the stated class (states ordered by increasing marker mean)."""
    p = 0
    a = np.concatenate([[0.0], theta[p:p + K - 1]])
    p += K - 1
    a = np.exp(a - a.max())
    a /= a.sum()
    alpha = A_FLOOR + (1.0 - K * A_FLOOR) * a
    rates = _bounded(theta[p:p + K * (K - 1)], RATE_LO, RATE_HI)
    p += K * (K - 1)
    Q = np.zeros((K, K))
    c = 0
    for i in range(K):
        for j in range(K):
            if i != j:
                Q[i, j] = rates[c]
                c += 1
        Q[i, i] = -Q[i].sum()
    h = _bounded(theta[p:p + K], H_LO, H_HI)
    p += K
    d = _bounded(theta[p:p + K], D_LO, D_HI)
    p += K
    sigma = float(_bounded(theta[p], S_LO, S_HI))
    p += 1
    mu = np.empty(K)
    mu[0] = theta[p]
    p += 1
    for k in range(1, K):
        mu[k] = mu[k - 1] + SEP * sigma + np.exp(theta[p + k - 1])
    return alpha, Q, h, d, mu, sigma


def pack(alpha, Q, h, d, mu, sigma):
    """Inverse of unpack (states relabelled by increasing marker mean; values clipped into the stated class)."""
    alpha, Q, h, d, mu = map(lambda x: np.asarray(x, float), (alpha, Q, h, d, mu))
    K = len(h)
    o = np.argsort(mu)
    alpha, Q, h, d, mu = alpha[o], Q[np.ix_(o, o)], h[o], d[o], mu[o]
    a = np.clip((alpha - A_FLOOR) / (1.0 - K * A_FLOOR), 1e-6, None)
    out = [np.log(a[1:] / a[0]), _unbounded([Q[i, j] for i in range(K) for j in range(K) if i != j], RATE_LO, RATE_HI),
           _unbounded(h, H_LO, H_HI), _unbounded(d, D_LO, D_HI), [float(_unbounded(sigma, S_LO, S_HI))], [mu[0]],
           np.log(np.maximum(np.diff(mu) - SEP * float(np.clip(sigma, S_LO, S_HI)), 1e-3))]
    return np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in out])
'''

# ---------------- reference
p = os.path.join(TASK, "solution", "estimate.py")
s = open(p, encoding="utf-8").read()
i = s.index("def unpack(theta, K):")
j = s.index("class Likelihood:")
s = s[:i] + BOUNDS.lstrip("\n") + "\n\n" + s[j:]
old_starts = s[s.index("def starts(D, K):"):s.index("def _run_start(args):")]
new_starts = '''def starts(D, K):
    """Moment-based starts: marker means at quantiles of all marker values (spread to the stated separation),
    hazards from the exit counts with two spreads, two switching rates."""
    y = D.Y[D.has]
    qs = np.quantile(y, np.linspace(0.2, 0.8, K))
    expo = D.tau.sum()
    h0 = max((D.kind == 0).sum() / expo, 1e-3)
    d0 = max((D.kind == 1).sum() / expo, 1e-3)
    sigma0 = max(y.std() / 2, 0.35)
    out = []
    for spread in (2.0, 1.0):
        for rate in (0.03, 0.1):
            Q = np.full((K, K), rate)
            np.fill_diagonal(Q, -rate * (K - 1))
            out.append(pack(np.full(K, 1.0 / K), Q, h0 * np.linspace(spread, 1 / spread, K),
                            d0 * np.linspace(1 / spread, spread, K), qs, sigma0))
    return out


def extend_to_three(theta2, where):
    """Three-state start from a two-state optimum: the third state's marker mean below, between or above the two
    (at least the stated separation away), with moderate rates in and out and intermediate hazards."""
    alpha, Q, h, d, mu, sigma = unpack(theta2, 2)
    lo, hi = mu
    third = {"below": lo - 2.0 * sigma, "between": 0.5 * (lo + hi), "above": hi + 2.0 * sigma}[where]
    r = [Q[0, 1], Q[1, 0]]
    small = max(0.3 * float(np.mean(r)), 0.01)
    Q3 = np.array([[0.0, r[0], small], [r[1], 0.0, small], [small, small, 0.0]])
    np.fill_diagonal(Q3, -Q3.sum(axis=1))
    a3 = np.array([alpha[0], alpha[1], 0.1])
    a3 /= a3.sum()
    return pack(a3, Q3, [h[0], h[1], np.sqrt(h[0] * h[1])], [d[0], d[1], np.sqrt(d[0] * d[1])], [mu[0], mu[1], third], sigma)


'''
s = s.replace(old_starts, new_starts)
s = s.replace('''    S3 = starts(D, 3)[::3] + [extend_to_three(x2, w) for w in ("below", "between", "above")]''',
              '''    S3 = starts(D, 3)[:2] + [extend_to_three(x2, w) for w in ("below", "between", "above")]''')
s = s.replace('''        alpha, Q, h, d, mu, sigma = unpack(theta, K)
        try:
            beta = entry_law(alpha, Q, h)''', '''        alpha, Q, h, d, mu, sigma = unpack(theta, K)           # inside the stated class by construction
        try:
            beta = entry_law(alpha, Q, h)''')
s = s.replace('''Two-state and three-state chains are fitted (the two-state chain is a member of the three-state class, so the
higher likelihood is kept without model selection)''', '''The parametrisation keeps every fit inside the stated class (rates, hazards and noise sd in their
intervals, onset-law components above the floor, marker means at least 1.5 sigma apart): without it a three-state fit
of a two-state truth splits a state into two with nearly equal marker means and an out-of-range hazard and moves the
0.1 quantile by 6-10 %. Two-state and three-state chains are fitted (a two-state chain is approximated inside the
three-state class by a third state at the floors, so the higher likelihood is kept without model selection)''')
assert "A_FLOOR" in s and "def pack" in s and 'starts(D, 3)[:2]' in s
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("estimate.py patched")

# ---------------- comparator (same bounded parametrisation on the lattice)
p = os.path.join(TASK, "solution", "evidence", "comparator.py")
s = open(p, encoding="utf-8").read()
i = s.index("def unpack(theta, K):")
j = s.index("def objective(theta, L, K, Ecache):")
comp_bounds = BOUNDS.replace("def unpack(theta, K):", "def unpack_cont(theta, K):").lstrip("\n") + '''

def unpack(theta, K):
    """Continuous-time parameters inside the stated class -> alpha, Euler step matrix P (transient block), exit
    probabilities e (K, 2), mu, sigma, and the survival-only step matrix P_s."""
    alpha, Q, h, d, mu, sigma = unpack_cont(theta, K)
    P = Q * EPS
    e = np.column_stack([h * EPS, d * EPS])
    Ps = P.copy()
    for i in range(K):
        P[i, i] = 1.0 - (P[i].sum() - P[i, i]) - e[i].sum()
        Ps[i, i] = 1.0 - (Ps[i].sum() - Ps[i, i]) - e[i, 0]
    return alpha, P, e, mu, sigma, Ps


'''
s = s[:i] + comp_bounds + s[j:]
old = s[s.index("def theta_from_em(beta, P, e, mu, sigma, K):"):s.index("def incident_quantiles(alpha, Ps, e, levels):")]
new = '''def theta_from_em(beta, P, e, mu, sigma, K):
    """Start for the direct maximisation: EM's rates/hazards/emissions (clipped into the stated class by pack) and the
    onset law obtained by inverting the discrete length-bias relation on EM's free entry law."""
    Ps = P.copy()
    np.fill_diagonal(Ps, np.diag(P) + e[:, 1])
    alpha = beta @ (np.eye(K) - Ps)
    alpha = np.maximum(alpha, 0.02)
    alpha /= alpha.sum()
    Q = P / EPS
    np.fill_diagonal(Q, 0.0)
    np.fill_diagonal(Q, -Q.sum(axis=1))
    return pack(alpha, Q, e[:, 0] / EPS, e[:, 1] / EPS, mu, sigma)


'''
s = s.replace(old, new)
s = s.replace("  * estimator: the EM algorithm", "  * stated class enforced by the same bounded parametrisation as the reference (rates, hazards, sd, onset-law\n    floor, marker separation);\n  * estimator: the EM algorithm")
assert "unpack_cont" in s and "def pack" in s
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("comparator.py patched")

# ---------------- evidence scripts: use R.pack
for name in ("asymptotic_precision.py", "converge_check.py"):
    p = os.path.join(r"C:\Users\abdul\OneDrive\Desktop\Turing-tasks\dev\task-392739\evidence", name)
    s = open(p, encoding="utf-8").read()
    if name == "asymptotic_precision.py":
        s = s.replace("    th = theta_of(alpha, Q, h, d, mu, sigma)", "    th = R.pack(alpha, Q, h, d, mu, sigma)")
    else:
        s = s.replace('''    th = np.concatenate([np.log(alpha[1:] / alpha[0]), np.log([Q[i, j] for i in range(K) for j in range(K) if i != j]),
                         np.log(h), np.log(d), mu, [np.log(sigma)]])''', "    th = R.pack(alpha, Q, h, d, mu, sigma)")
    assert "R.pack" in s
    open(p, "w", encoding="utf-8", newline="\n").write(s)
print("evidence scripts patched")
