"""One-off: README reference-solution text for the after-news boost (v2)."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-392870" / "README.md"
s = p.read_text(encoding="utf-8")


def rep(a, b):
    global s
    assert s.count(a) == 1, (a[:70], s.count(a))
    s = s.replace(a, b)


rep("""- **evoked primary** of an earlier trade within 600 s, with weight `B[i][j] g_j(lag)`;""",
    """- **evoked primary** of an earlier trade `l` within 600 s, with weight `(1 + kappa b_l) B[i][j] g_j(lag)`, where
  `b_l = 1` if `l` lies in the after-news window of a current event (600 s after its time) and 0 otherwise;""")
rep("""- the 24-bin daily profile; `(c_j, gamma_j)` by the exact truncated likelihood with `B` profiled out; `B`; the burst""",
    """- every event time also carries the change of the evocation likelihood of each trade whose window flag it flips
  (`n_l log(1 + kappa) - kappa F_l`, `n_l` the decisions evoked by `l`, `F_l` their expected number without boost);
- the 24-bin daily profile; `(c_j, gamma_j)` by the exact truncated likelihood with `B` profiled out and exposures
  weighted by `1 + kappa b_l`; `B` and `kappa` by a closed-form alternation; the burst""")
rep("""kernel mass of the instrument-`j` trades. The fractions""",
    """kernel mass of the instrument-`j` trades outside the after-news windows plus `1 + kappa` times that of the ones
inside (the calm-market matrix the instruction defines). The fractions""")
rep("""- Event times on a grid of at most 120 points per event.""",
    """- Event times on a grid of at most 120 points per event.
- Births and deaths of news events inside the role sweep use the window flags of the start of the sweep (the flags
  are recomputed after it and after every event-time update).""")
p.write_text(s, encoding="utf-8", newline="\n")
print("ok")
