"""Write the tolerances of solution/evidence/calibration_table.txt (calibrate_table.py output) into tests/test_state.py
(constants + docstring arithmetic) and instruction.md (the absolute-error sentence). usage: python apply_tol.py"""
import re
from pathlib import Path

TASK = Path(__file__).resolve().parents[2] / "tasks" / "task-392762"
tab = (TASK / "solution" / "evidence" / "calibration_table.txt").read_text(encoding="utf-8")
got = {}
for name in ("TOL_A", "TOL_RHO", "TOL_F", "TOL_AF"):
    m = re.search(rf"^{name}: worst ([0-9.]+) .*?= ([0-9.]+) -> ([0-9.]+)(?![0-9])", tab, re.M)
    got[name] = (m.group(1), m.group(2), m.group(3))
print(got)
ts = TASK / "tests" / "test_state.py"
s = ts.read_text(encoding="utf-8")
for name, (_, _, tol) in got.items():
    s, n = re.subn(rf"^{name} = [0-9.]+$", f"{name} = {tol}", s, flags=re.M)
    assert n == 1, name
lab = {"TOL_A": "matrix entry", "TOL_RHO": "spectral radius", "TOL_F": "endogenous fraction",
       "TOL_AF": "anticipatory fraction"}
new = "; ".join(f"{lab[k]} 1.25 x {w} = {p} -> {t}" for k, (w, p, t) in got.items()) + "."
a = s.index("matrix entry 1.25 x "); b = s.index("\n", s.index("anticipatory fraction 1.25 x ", a))
words, lines, cur = new.split(" "), [], ""
for w in words:
    if len(cur) + len(w) + 1 > 115:
        lines.append(cur); cur = w
    else:
        cur = (cur + " " + w).strip()
lines.append(cur)
s = s[:a] + "\n".join(lines) + s[b:]
ts.write_text(s, encoding="utf-8", newline="\n")
ins = TASK / "instruction.md"
t = ins.read_text(encoding="utf-8")
t, n = re.subn(r"Absolute error must not exceed [0-9.]+ for each entry of `branching_matrix`, [0-9.]+ for the spectral "
               r"radius, [0-9.]+ for each endogenous fraction and [0-9.]+ for each anticipatory fraction\.",
               f"Absolute error must not exceed {got['TOL_A'][2]} for each entry of `branching_matrix`, {got['TOL_RHO'][2]} "
               f"for the spectral radius, {got['TOL_F'][2]} for each endogenous fraction and {got['TOL_AF'][2]} for each "
               f"anticipatory fraction.", t)
assert n == 1
ins.write_text(t, encoding="utf-8", newline="\n")
print("written")
