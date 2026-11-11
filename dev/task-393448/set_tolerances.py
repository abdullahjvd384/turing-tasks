"""One-off: write the calibrated tolerances into the verifier and the instruction (dev helper)."""
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "tasks" / "task-393448"
t = root / "tests" / "test_state.py"
s = t.read_text(encoding="utf-8")
for a, b in [("TOL_A = 0.035\n", "TOL_A = 0.080\n"), ("TOL_RHO = 0.030\n", "TOL_RHO = 0.085\n"),
             ("TOL_F = 0.040\n", "TOL_F = 0.095\n"), ("TOL_S = 0.005\n", "TOL_S = 0.013\n"),
             ("Tolerance rule (README.md, Verification): TOLERANCE_RULE_PLACEHOLDER",
              "Tolerance rule (README.md, Verification): each tolerance is the smallest multiple of its step (0.005 for the\n"
              "matrix, the radius and the fractions, 0.001 for the alarm share) that is at least 1.25 x the worst absolute\n"
              "error of the correct methods over 72 calibration fits (the reference on the six shipped hidden files and two\n"
              "fresh realisations of each of the nine specifications; the approximation-free variant, the AR-level variant\n"
              "and the structurally independent comparator on the shipped hidden files and one fresh realisation each;\n"
              "solution/evidence/calibration_table.txt):\n"
              "A 1.25 x 0.0638 = 0.0798 -> 0.080; spectral radius 1.25 x 0.0666 = 0.0833 -> 0.085;\n"
              "response fraction 1.25 x 0.0720 = 0.0900 -> 0.095; alarm share 1.25 x 0.0099 = 0.0124 -> 0.013.")]:
    assert a in s, a[:60]
    s = s.replace(a, b)
t.write_text(s, encoding="utf-8", newline="\n")
i = root / "instruction.md"
s = i.read_text(encoding="utf-8")
a = ("Absolute error must not exceed TOL_A for each `response_matrix` entry against $ A $, TOL_RHO for the spectral "
     "radius of `response_matrix` against that of $ A $, TOL_F for each `response_fraction` and TOL_S for `alarm_share`")
b = ("Absolute error must not exceed 0.08 for each `response_matrix` entry against $ A $, 0.085 for the spectral "
     "radius of `response_matrix` against that of $ A $, 0.095 for each `response_fraction` and 0.013 for `alarm_share`")
assert a in s
i.write_text(s.replace(a, b), encoding="utf-8", newline="\n")
print("tolerances set")
