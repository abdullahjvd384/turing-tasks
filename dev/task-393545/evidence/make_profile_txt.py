"""solution/evidence/profile_check.txt from the profile_check.py outputs (final reference unless stated)"""
import json
rows = [("profile32_p6.json", "hidden_6 change_1, final 32-point reference"),
        ("profile32_p1.json", "hidden_1 change_1, final 32-point reference"),
        ("profile32_p5.json", "hidden_5 change_1 (regenerated design), final 32-point reference"),
        ("profile_h3.json", "hidden_3 change_2, first (16-point) reference"),
        ("superseded_profile_h5_v1.json", "hidden_5 change_1, FIRST DESIGN (replaced), 16-point reference, held at +-0.025"),
        ("profile_6_c1.json", "hidden_6 change_1, 16-point reference (grid too coarse; fixed by the 32-point grid)")]
out = ["Profile likelihood of the scored change (profile_check.py): the reference refitted with the change held at",
       "truth - tol and truth + tol; deficit = unconstrained max log-likelihood - held max; excluded if both >= 3.0.", ""]
for f, label in rows:
    r = json.load(open(f))
    out.append(f"{label}: truth {r['truth']:+.5f}, tol {r['tol']}, unconstrained estimate {r['unconstrained']['change']:+.5f}; "
               f"held at {r['minus']['held_at']:+.5f}: deficit {r['minus']['loglik_deficit']:.2f}; "
               f"held at {r['plus']['held_at']:+.5f}: deficit {r['plus']['loglik_deficit']:.2f}; "
               f"excluded on both sides: {r['excluded_both_sides']}")
open("../../../tasks/task-393545/solution/evidence/profile_check.txt", "w", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
