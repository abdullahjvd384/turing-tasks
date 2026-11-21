"""Derive solution/evidence/fine_variant.py from solution/estimate.py (the reference with finer approximations:
30-s level steps, 61 grid points, 15 Metropolis-Hastings proposals, 1000 sweeps). Run after every reference change.
usage: python make_fine.py"""
from pathlib import Path

SOL = Path(__file__).resolve().parents[3] / "tasks" / "task-381775" / "solution"
s = (SOL / "estimate.py").read_text(encoding="utf-8")
HEAD = ('"""Correct alternative for remediation-audit-cascades: the reference with finer approximations (level factors on\n'
        'a 30-s, 61-point grid instead of 60 s and 41 points; 15 Metropolis-Hastings proposals per action and sweep\n'
        'instead of 9; the same 1000 sweeps).\n\nReference description:\n')
subs = [('"""Reference estimator for remediation-audit-cascades.\n', HEAD),
        ("DT = 60.0\n", "DT = 30.0\n"), ("NQ = 41\n", "NQ = 61\n"), ("NMH = 9\n", "NMH = 15\n"),
        ("usage: python3 estimate.py", "usage: python3 fine_variant.py")]
for a, b in subs:
    assert s.count(a) == 1, a
    s = s.replace(a, b)
(SOL / "evidence" / "fine_variant.py").write_text(s, encoding="utf-8", newline="\n")
print("fine_variant.py written")
