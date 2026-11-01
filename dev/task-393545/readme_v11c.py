"""README v1.1.0: control margins, edge stress, runtimes from the v1.1 fits (control_margins.txt, edge_stress.txt)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
R = [
    ("fitted matrix looks plausible: subcritical, spectral radius 0.41 to 0.66 on the hidden files, nothing in",
     "fitted matrix looks plausible: subcritical, spectral radius 0.43 to 0.66 on the hidden files, nothing in"),
    ("reads rho 0.21 to 0.59 too low on the six\n   hidden files (4.2 to 11.8 times the tolerance) and GPT-6's pooled smoother 0.16 to 0.59 at every width tried.",
     "reads rho 0.19 to 0.59 too low on the six\n   hidden files (2.7 to 8.4 times the tolerance) and GPT-6's pooled smoother 0.15 to 0.59 at every width tried."),
    ("fails\n   hidden_4 and hidden_6 (5.2 and 2.2 times the tolerance); on hidden_2 (rho(A) = 1.04) the cap stays within it.",
     "fails\n   hidden_4 and hidden_6 (3.7 and 1.6 times the tolerance) and hidden_2 (1.1 times, rho(A) = 1.04)."),
]
for a, b in R:
    if a not in s:
        print("NOT FOUND:", a[:70])
    s = s.replace(a, b)
# item 3 numbers
a = s.index("   efficacy indexed by the time since the latest spike only (`renewal`) are each biased on some forms:")
b = s.index("   The identifying fact is the 500-ms rule:")
s = s[:a] + ("   efficacy indexed by the time since the latest spike only (`renewal`) are each biased on some forms: `tm` fails\n"
             "   1 of 6 files (1.15 times the tolerance), `renewal` 2 of 6 (worst 1.45 times); they score 0, but only narrowly,\n"
             "   so the form alone is not claimed as a barrier: an agent with a reasonable flexible depression model can get it\n"
             "   right. The barrier is items 1, 2 and 4.\n") + s[b:]
# item 4 numbers
a = s.index("dropping it\n   (`nolevel`)")
b = s.index("weakest of the three.")
s = s[:a] + ("dropping it\n   (`nolevel`) fails 2 of 6 files (2.9 and 1.5 times the tolerance, both through the evoked fractions): the\n   ") + s[b:]
# runtime
s = s.replace("80-101 s per shipped hidden file on this laptop with three fits at once.",
              "200-340 s per shipped hidden file on this laptop with five fits and a Docker stream at once.")
# edge numbers
a = s.index("Reference 0.023 / 0.012 / 0.010 and 0.039 / 0.023 / 0.018, comparator")
b = s.index("Approximation in the reported matrix:")
s = s[:a] + ("Reference 0.041 / 0.010 / 0.004 and 0.022 / 0.015 / 0.006, comparator\n"
             "0.033 / 0.014 / 0.006 and 0.057 / 0.034 / 0.004. ") + s[b:]
s = s.replace("spurious reverse entries of 0.003 lift the spectral radius by about 0.03 (edge_2: +0.056 without the rule, +0.023\nwith it); on the shipped and fresh files the rule moves rho by at most 0.0013.",
              "spurious reverse entries of 0.003 lift the spectral radius by about 0.03 (measured on the v1.0 edge_2 set: +0.056\nwithout the rule, +0.023 with it).")
# margins paragraph
a = s.index("Two correct methods that differ from the oracle score 1")
b = s.index("References:")
s = s[:a] + ("Two correct methods that differ from the oracle score 1 (graded by replay): the comparator and the AR-level\n"
             "variant. Every control that omits a crux scores 0 (worst check / tolerance per hidden file, `control_margins.txt`):\n"
             "`noeff` 2.7 to 8.4 and GPT-6's smoother 2.6 to 8.4 on all six files at every width, `rho_capped` 3.7, 1.6 and 1.1\n"
             "on the three supercritical files, `nolevel` 2.9 and 1.5 on two files (0.33 to 0.69 on the others). The two\n"
             "depression-form shortcuts score 0 only narrowly (`tm` 1.15 on one file, `renewal` 1.22 and 1.45 on two; 0.28 to\n"
             "0.67 on the rest), which is why the depression form is not claimed as a crux (Difficulty, item 3). Stated plainly:\n"
             "an agent that models depression flexibly, never constrains rho and handles the level can pass.\n\n") + s[b:]
p.write_text(s, encoding="utf-8", newline="\n")
print("README v1.1c done")
