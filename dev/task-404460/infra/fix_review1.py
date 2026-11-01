from pathlib import Path
R = Path(__file__).resolve().parents[3]
def edit(rel, pairs):
    p = R / rel; s = p.read_text(encoding="utf-8")
    for a, b in pairs:
        assert s.count(a) == 1, (rel, a); s = s.replace(a, b)
    p.write_text(s, encoding="utf-8", newline="\n")
edit("tasks/task-404460/README.md", [
 ("40 to 61 % of the trades are later trades of bursts.", "40 to 61 % of the trades belong to bursts."),
 ("0.42 to 0.88; hidden `R` 0.47 to 0.72)", "0.4 to 0.88; hidden `R` 0.47 to 0.72)"),
 ("Instrument 2 of\nhidden_3 is isolated (its own `B` only), so the maximum over starting instruments in the definition of `R` matters.",
  "Instrument 2 of\nhidden_3 has no cross-instrument entries in `B`; it is coupled to instruments 0 and 1 only through cross-instrument burst trades."),
 ("(largest over smallest within any hour at most 1.8; generated at most 1.70)", "(largest over smallest within any hour at most 1.8; generated at most 1.703)"),
])
edit("tasks/task-404460/instruction.md", [
 ("and with probability $ \pi_S $ if its parent is a single-trade decision.", "and with probability $ \pi_S $ if its parent is the trade of a single-trade decision."),
 ("Apart from the dependence on the parent stated above, nothing about a decision's execution depends on",
  "Apart from the burst probability's dependence on the parent, nothing about a decision's execution depends on"),
 ("The later trades of a burst do not start bursts of their own.", "A later trade of a burst is not followed by further trades of its own; only a decision's primary trade is."),
])
edit("docs/task-404460/PROJECT_LOG.md", [
 ("instrument 2 of hidden_3 isolated (B row and column zero except its\n  own 0.05), so the maximum over starting instruments in the definition of R matters.",
  "instrument 2 of hidden_3 has no cross-instrument entries in B (coupled\n  to instruments 0 and 1 only through cross-instrument burst trades, so K stays irreducible)."),
])
edit("tasks/task-404460/solution/evidence/control_sem.py", [("# followers of response leaders", "# later trades of evoked primary trades")])
print("ok")
