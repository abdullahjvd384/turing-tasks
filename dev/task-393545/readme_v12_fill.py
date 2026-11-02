"""README v1.2.0: fill placeholders from the v1.2 fits (control_margins, calibration_table, edge_stress)."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
F = {
 "NOEFF_TBD": ("A linear Hawkes EM with the level and the refractoriness handled exactly (`noeff`) reads rho 0.17 to 0.48\n"
               "   too low on the six hidden files (fitted radius 0.45-0.77; 2.6 to 7.3 times the tolerance), and GPT-6's\n"
               "   pooled smoother SMOOTHRANGE_TBD at every width tried."),
 "RHOCAP_TBD": ("the reference's own fit projected to rho = 0.99 (`rho_capped`) fails hidden_4 and\n"
                "   hidden_6 (4.0 and 1.7 times the tolerance); on hidden_2 (rho(A) = 1.04) the cap stays within it."),
 "FORM_TBD": ("The textbook parametric default, Tsodyks-Markram with exponential recovery (`tm`), and an efficacy\n"
              "   indexed by the time since the latest spike only (`renewal`) read rho slightly too high on every hidden file\n"
              "   (+0.02 to +0.08 and +0.004 to +0.075) and each fails 1 of 6 files (1.21 and 1.16 times the tolerance): they\n"
              "   score 0 only narrowly, so the form alone is not claimed as a barrier; an agent with a reasonable flexible\n"
              "   depression model can get it right. The barrier is items 1, 2 and 4."),
 "NOLEVEL_TBD": ("dropping it (`nolevel`) fails\n   2 of 6 files (1.67 and 1.31 times the tolerance, both through the evoked fractions): the weakest of the three."),
 "REFSHIP_TBD": "On the shipped files the reference's worst errors are 0.042 / 0.017 / 0.005",
 "EDGE_TBD": ("Reference 0.047 / 0.004 / 0.007 and 0.031 / 0.023 / 0.004, comparator\n"
              "0.032 / 0.014 / 0.006 and 0.020 / 0.001 / 0.004 (all inside the tolerances)."),
}
for k, v in F.items():
    assert k in s, k
    s = s.replace(k, v)
p.write_text(s, encoding="utf-8", newline="\n")
print("left:", [w for w in ("TBD",) if w in s], s.count("TBD"))
