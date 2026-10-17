"""Re-check the weakest shifts of identifiability.py (min KL < 1 nat without kernel ranges) with the
alternative's kernels restricted to the stated ranges c' in [1, 10] s, gamma' in [0.4, 0.9]."""
import json, re, sys
import numpy as np
from scipy.optimize import minimize
import identifiability as I

LOGS = ["logs/identifiability_sets12.log", "logs/identifiability_sets3456.log"]
weak = set()
for path in LOGS:
    for line in open(path, encoding="utf-8"):
        m = re.match(r"(hidden_\d) (\S+)\s+([+-])tol -> min KL = ([\d.]+)", line)
        if m and float(m.group(4)) < 1.0:
            weak.add((m.group(1), m.group(2), +1 if m.group(3) == "+" else -1))
rows = []
for key, sp in I.G.SPECS.items():
    name = "hidden_" + key.split("_")[-1]
    if not key.startswith("hidden/") or not any(w[0] == name for w in weak):
        continue
    A0, Lam, S, T, H0 = I.true_spectrum(sp)
    C0 = np.linalg.cholesky(H0 - np.ones((3, 3)) + 1e-9 * np.eye(3))
    th0 = np.concatenate([A0.ravel(), np.log(sp["c"]), np.log(sp["g"]), C0[np.tril_indices(3)]])
    k0 = I.kl(th0, S, Lam, T)
    cons = [{"type": "ineq", "fun": lambda th: (np.eye(3) - th[:9].reshape(3, 3)) @ Lam},
            {"type": "ineq", "fun": lambda th: 0.995 - I.rho(th[:9].reshape(3, 3))}]
    bounds = [(0, 1.5)] * 9 + [(np.log(1.0), np.log(10.0))] * 3 + [(np.log(0.4), np.log(0.9))] * 3 + [(-5, 5)] * 6
    for label, sgn, v, eq in I.targets(A0, Lam):
        if (name, label, sgn) not in weak:
            continue
        st = th0.copy()
        if label.startswith("A["):
            st[int(label[2]) * 3 + int(label[5])] = v
        res = minimize(I.kl, st, args=(S, Lam, T), method="SLSQP", bounds=bounds,
                       constraints=cons + [{"type": "eq", "fun": eq}], options={"maxiter": 300, "ftol": 1e-6})
        val = max(I.kl(res.x, S, Lam, T) - k0, 0.0) if abs(eq(res.x)) < 1e-4 else None
        rows.append({"dataset": name, "quantity": label, "shift": sgn, "min_kl_nats_kernel_ranges": None if val is None else round(val, 1)})
        print(f"{name} {label:8s} {'+' if sgn > 0 else '-'}tol -> min KL with kernel ranges = {val if val is None else round(val, 1)} nats", flush=True)
json.dump(rows, open("identifiability_kernelranges.json", "w"), indent=1)
