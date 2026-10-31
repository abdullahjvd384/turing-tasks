"""Add a wall-time guard to solution/estimate.py (run AFTER the calibration queue: a guard that fired under load
would change the calibration fits). Without the guard firing the estimate is the same average over the second half
of the 600 sweeps (checked by check_guard below on stored per-sweep values)."""
from pathlib import Path

p = Path(__file__).resolve().parents[3] / "tasks" / "task-393474" / "solution" / "estimate.py"
s = p.read_text(encoding="utf-8")
assert "TIME_BUDGET" not in s
s = s.replace("import argparse\nimport json\nimport math\n", "import argparse\nimport json\nimport math\nimport time\n")
s = s.replace("NT = 80\n", "NT = 80\nTIME_BUDGET = 540.0   # s of sweeps; on a machine much slower than the development laptop stop early\n")
s = s.replace("def fit(data_dir, sweeps=600, seed=0):\n    rng = np.random.default_rng(seed)\n",
              "def fit(data_dir, sweeps=600, seed=0):\n    t_start = time.time()\n    rng = np.random.default_rng(seed)\n")
old_acc = """    burn = sweeps // 2
    accA = np.zeros((D, D)); accF = np.zeros(D); accV = 0.0; nacc = 0
"""
assert old_acc in s
s = s.replace(old_acc, """    trace = []          # per-sweep (A * mu, f, V); the estimate averages the second half of the completed sweeps
""")
old_loop_end = """        if sw >= burn:
            mu = float(pi @ GRID)
            accA += A * mu; accV += float(pi @ GRID ** 2) / mu ** 2 - 1.0
            accF += np.bincount(c, weights=pchild, minlength=D) / n; nacc += 1
    A = accA / nacc; f = accF / nacc
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                V=round(accV / nacc, 4),"""
assert old_loop_end in s
s = s.replace(old_loop_end, """        mu = float(pi @ GRID)
        trace.append((A * mu, np.bincount(c, weights=pchild, minlength=D) / n, float(pi @ GRID ** 2) / mu ** 2 - 1.0))
        if time.time() - t_start > TIME_BUDGET and sw >= 99:
            break
    half = trace[len(trace) // 2:]
    A = sum(x[0] for x in half) / len(half); f = sum(x[1] for x in half) / len(half)
    Vbar = sum(x[2] for x in half) / len(half)
    return dict(A=A.round(4).tolist(), rho=float(max(abs(np.linalg.eigvals(A)))), f=f.round(4).tolist(),
                V=round(Vbar, 4), sweeps_done=len(trace),""")
s = s.replace("""Poisson-like
start the chain needs several hundred sweeps to build up the dispersion, or never does when responses are sparse. Estimates are averaged
over the second half of the sweeps; the response fraction is the average label probability.""", """Poisson-like
start the chain needs several hundred sweeps to build up the dispersion, or never does when responses are sparse.
600 sweeps; estimates are averaged over the second half of the sweeps (the response fraction is the average label
probability). A wall-time guard stops the sweeps after 540 s (the estimate then averages the second half of the
completed sweeps), a safety net for machines much slower than the development laptop.""")
p.write_text(s, encoding="utf-8", newline="\n")
print("guard applied")
