"""Write the tolerances of solution/evidence/calibration_table.txt (calibrate_table.py output) into tests/test_state.py
(constants + the tolerance-rule docstring) and instruction.md (the absolute-error sentence). usage: python apply_tol.py"""
import re
import textwrap
from pathlib import Path

TASK = Path(__file__).resolve().parents[3] / "tasks" / "task-381775"
tab = (TASK / "solution" / "evidence" / "calibration_table.txt").read_text(encoding="utf-8")
got = {}
for name in ("TOL_A", "TOL_RHO", "TOL_F"):
    m = re.search(rf"^{name}: worst ([0-9.]+) .*?= ([0-9.]+) -> ([0-9.]+)(?![0-9])", tab, re.M)
    got[name] = (m.group(1), m.group(2), m.group(3))
nfits = re.search(r"^(\d+) fits; per method", tab, re.M).group(1)
print(got, nfits)
ts = TASK / "tests" / "test_state.py"
s = ts.read_text(encoding="utf-8")
for name, (_, _, tol) in got.items():
    s, n = re.subn(rf"^{name} = [0-9.]+$", f"{name} = {tol}", s, flags=re.M)
    assert n == 1, name
lab = {"TOL_A": "matrix entry", "TOL_RHO": "spectral radius", "TOL_F": "caused fraction"}
rule = ("Tolerance rule (README.md, Verification): each tolerance is the smallest multiple of 0.005 that is at least "
        f"1.25 x the worst absolute error of the correct methods over the whole stated class, {nfits} fits (the "
        "reference on the six shipped hidden files, two fresh realisations of each hidden specification and four "
        "realisations of each of the two class-edge specifications; the two correct alternatives, grid_comparator.py "
        "and fine_variant.py, on the shipped files, one fresh realisation each and two realisations of each class "
        "edge; solution/evidence/calibration_table.txt): "
        + "; ".join(f"{lab[k]} 1.25 x {w} = {p} -> {t}" for k, (w, p, t) in got.items()) + ".")
a = s.index("Tolerance rule (README.md, Verification):")
b = s.index("Grading is offline:", a)
s = s[:a] + "\n".join(textwrap.wrap(rule, 115)) + "\n" + s[b:]
ts.write_text(s, encoding="utf-8", newline="\n")
ins = TASK / "instruction.md"
t = ins.read_text(encoding="utf-8")
t, n = re.subn(r"Absolute error must not exceed [0-9.]+ for each matrix entry, [0-9.]+ for the spectral radius, and "
               r"[0-9.]+ for each caused fraction\.",
               f"Absolute error must not exceed {got['TOL_A'][2]} for each matrix entry, {got['TOL_RHO'][2]} for the "
               f"spectral radius, and {got['TOL_F'][2]} for each caused fraction.", t)
assert n == 1
ins.write_text(t, encoding="utf-8", newline="\n")
print("written")
