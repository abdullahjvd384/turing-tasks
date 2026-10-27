"""v3b: velocities fitted as logarithms, L-BFGS-B unbounded (bounds made the line search stall at the start)."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks/task-394683/solution/estimate.py"
s = p.read_text(encoding="utf-8")
rep = [
    ('    """theta = [v_1..v_K, log off-diagonal rates (row-major, K(K-1)), log D]."""\n    v = np.array(theta[:K], float)',
     '    """theta = [log v_1..log v_K, log off-diagonal rates (row-major, K(K-1)), log D]."""\n    v = np.exp(np.array(theta[:K], float))'),
    ("    v3 = np.array([v[0], v[1], 1.2 * max(v)])", "    v3 = np.log([v[0], v[1], 1.2 * max(v)])"),
    ("np.any(pi0 < -1e-9) or np.any(v <= 0) or np.any(v > 5.0)", "np.any(pi0 < -1e-9) or np.any(v < 0.01) or np.any(v > 5.0)"),
    ("        th0 = np.concatenate([vbar * np.array(spread), np.full(2, np.log(rate)), [np.log(0.02)]])",
     "        th0 = np.concatenate([np.log(vbar * np.array(spread)), np.full(2, np.log(rate)), [np.log(0.02)]])"),
    ("    v0 = vbar * np.array([1.5, 0.6])", "    v0 = np.log(vbar * np.array([1.5, 0.6]))"),
    ('    return minimize(fun, x0, method="L-BFGS-B", bounds=bounds_for(K), options={"maxiter": 500, "maxfun": 6000})',
     '    return minimize(fun, x0, method="L-BFGS-B", options={"maxiter": 500, "maxfun": 6000})'),
    ('    """L-BFGS-B with finite-difference gradients (default options; the likelihood is smooth and its finite-difference\n    gradient is consistent across step sizes) within the stated parameter bounds."""',
     '    """L-BFGS-B with finite-difference gradients, default options, unbounded: every parameter is a logarithm, so\n    positivity is built in (bounds made the line search stall at the start), and the likelihood\'s own guard rejects\n    numerically unreliable regions."""'),
]
for a, b in rep:
    assert a in s, a[:70]
    s = s.replace(a, b)
# drop the now unused bounds helper
start = s.index("def bounds_for(K):")
end = s.index("def lbfgs(")
s = s[:start] + s[end:]
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("v3b applied; bounds_for left:", "bounds_for" in s)
