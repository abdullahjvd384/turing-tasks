"""Set the tolerances of tests/test_state.py by the stated rule, with exact decimal arithmetic:
TOL = smallest multiple of 0.005 that is >= 1.25 x worst absolute error of the correct methods.
Patches the TOL_* constants and the docstring line of the rule (placeholders @EA@ ... or earlier numbers).
usage: python fill_tolerances.py <worst_A> <worst_rho> <worst_f>     e.g. 0.0265 0.0219 0.0303
"""
import re
import sys
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

P = Path(__file__).resolve().parents[3] / "tasks" / "task-381774" / "tests" / "test_state.py"


def tol(worst):
    raw = Decimal("1.25") * Decimal(worst)
    return raw, (raw / Decimal("0.005")).to_integral_value(ROUND_CEILING) * Decimal("0.005")


ea, er, ef = sys.argv[1:4]
(ra, ta), (rr, tr), (rf, tf) = tol(ea), tol(er), tol(ef)
s = P.read_text(encoding="utf-8")
a = s.index("(solution/evidence/calibration_table.txt):\n") + len("(solution/evidence/calibration_table.txt):\n")
b = s.index("Grading is offline:")
s = s[:a] + (f"A 1.25 x {ea} = {ra.normalize():f} -> {ta:.3f}; spectral radius 1.25 x {er} = {rr.normalize():f} -> {tr:.3f};\n"
             f"response fraction 1.25 x {ef} = {rf.normalize():f} -> {tf:.3f}.\n") + s[b:]
s = re.sub(r"^TOL_A = [0-9.]+$", f"TOL_A = {ta:.3f}", s, flags=re.M)
s = re.sub(r"^TOL_RHO = [0-9.]+$", f"TOL_RHO = {tr:.3f}", s, flags=re.M)
s = re.sub(r"^TOL_F = [0-9.]+$", f"TOL_F = {tf:.3f}", s, flags=re.M)
P.write_text(s, encoding="utf-8", newline="\n")
print(f"TOL_A = {ta:.3f}  TOL_RHO = {tr:.3f}  TOL_F = {tf:.3f}")
