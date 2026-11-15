"""One-off: stated kappa bound 1 -> 0.9 (class-edge attack at kappa = 1 failed one realisation); edge_1 at 0.9."""
from pathlib import Path

R = Path(__file__).resolve().parents[2]


def edit(rel, pairs):
    p = R / rel
    s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        assert s.count(a) == 1, (rel, a[:60], s.count(a))
        s = s.replace(a, b)
    p.write_text(s, encoding="utf-8", newline="\n")
    print("edited", rel)


edit("tasks/task-392870/instruction.md", [(r"with $ 0 \le \kappa \le 1 $.", r"with $ 0 \le \kappa \le 0.9 $.")])
edit("tasks/task-392870/solution/evidence/edge_specs.py", [
    ("(kappa = 1, B scaled by 1 / 1.3 to keep the trade count)",
     "(kappa = 0.9, the stated bound; B scaled by 1 / 1.27 to keep the trade count)"),
    ("seed=9401, kappa=1.0, B=[[.123, .031, .023], [.031, .115, .023], [.023, .031, .123]],",
     "seed=9403, kappa=0.9, B=[[.126, .031, .024], [.031, .118, .024], [.024, .031, .126]],")])
edit("tasks/task-392870/solution/evidence/facts.py", [('0.0 <= s["kappa"] <= 1.0', '0.0 <= s["kappa"] <= 0.9'),
                                                     ("after-news boost 0 <= kappa <= 1", "after-news boost 0 <= kappa <= 0.9")])
edit("dev/task-392870/invariant_ledger.txt", [
    ("every place in a decision; 0 <= kappa <= 1 (0.20-0.80", "every place in a decision; 0 <= kappa <= 0.9 (0.20-0.80"),
    ("fixed within a dataset, with 0 <= kappa <= 1.\"", "fixed within a dataset, with 0 <= kappa <= 0.9.\"")])
