"""README v1.1.0: data facts and the tolerance paragraph from the v1.1 calibration."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
R = [
    ("17,442-26,604 recorded spikes", "17,132-25,859 recorded spikes"),
    ("120 s (2.0-3.7 Hz per neuron)", "120 s (1.9-3.6 Hz per neuron)"),
    ("| firing rates | 2.0-3.7 Hz per unit recorded", "| firing rates | 1.9-3.6 Hz per unit recorded"),
    ("17-26 % of each neuron's spikes carry efficacy exactly 1", "19-27 % of each neuron's spikes carry efficacy exactly 1"),
    ("and these are 17-26 %\nof each neuron's recorded spikes on every hidden file (1,344-1,805 per neuron)",
     "and these are 19-27 %\nof each neuron's recorded spikes on every hidden file (1,389-1,887 per neuron)"),
    ("while the activity-weighted radius is 0.58 to 0.68.", "while the activity-weighted radius is 0.57 to 0.67."),
]
for a, b in R:
    if a not in s:
        print("NOT FOUND:", a[:60])
    s = s.replace(a, b)
a = s.index("**Tolerances.**"); b = s.index("**Identifiability.**")
tol = ("**Tolerances.** `TOL_A = 0.075`, `TOL_RHO = 0.070`, `TOL_F = 0.020`. Rule: the smallest multiple of 0.005 at least\n"
       "1.25 times the worst absolute error of the correct methods over 30 fits: the reference and the structurally\n"
       "independent comparator on the six shipped hidden files and on a fresh realisation of each hidden specification\n"
       "(seed + 1000), and the AR-level variant on the shipped files. Worst errors 0.0593 (matrix entry, reference, fresh\n"
       "hidden_2, an age-factor set with rho(A) = 1.04), 0.0559 (spectral radius, reference, fresh hidden_4, rho(A) =\n"
       "1.25), 0.0131 (fraction, comparator, fresh hidden_3): 1.25 x 0.0593 = 0.0741 -> 0.075, 1.25 x 0.0559 = 0.0699 ->\n"
       "0.070, 1.25 x 0.0131 = 0.0164 -> 0.020. On the shipped files the reference's worst errors are 0.044 / 0.024 / 0.006\n"
       "(`solution/evidence/calibration_table.txt`).\n\n")
s = s[:a] + tol + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("README v1.1b done")
