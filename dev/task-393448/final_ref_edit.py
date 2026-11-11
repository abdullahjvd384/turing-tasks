"""One-off: final reference settings (STEP 300 s, start 8.45 kHz, exact jump cap) and the matching docstring."""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
p = root / "tasks" / "task-393448" / "solution" / "estimate.py"
s = p.read_text(encoding="utf-8")
for a, b in [
    ("STEP = 60.0\n", "STEP = 300.0\n"),
    ("START_KHZ = 8.3\n", "START_KHZ = 8.45\n"),
    ("p_move = min(max(moves / (nsteps - 1), 1e-6), STEP / LEVEL_TAU_MIN)",
     "p_move = min(max(moves / (nsteps - 1), 1e-6), 1.0 - np.exp(-STEP / LEVEL_TAU_MIN))"),
    ("  * a shared flock level M(t) (Markov jump process on a 31-point log grid, 60-s steps; a step keeps its value with\n"
     "    probability 1 - p, otherwise draws a fresh log-normal value; the log-sd and p are estimated, p at most\n"
     "    STEP / LEVEL_TAU_MIN, the jump rate allowed by the stated correlation bound of the level);",
     "  * a shared flock level M(t) (Markov jump process on a 31-point log grid, 300-s steps; a step keeps its value with\n"
     "    probability 1 - p, otherwise draws a fresh log-normal value; the log-sd and p are estimated, p at most\n"
     "    1 - exp(-STEP / LEVEL_TAU_MIN), the jump rate allowed by the stated correlation bound of the level; the\n"
     "    5-min steps keep the level from absorbing a 4-5-min freeze, which would stall the seet labels);"),
    ("Start: every call at or above 8.3 kHz is a seet call", "Start: every call at or above 8.45 kHz is a seet call"),
]:
    assert a in s, a[:70]
    s = s.replace(a, b)
p.write_text(s, encoding="utf-8", newline="\n")
q = root / "tasks" / "task-393448" / "solution" / "evidence" / "ar_level_variant.py"
t = q.read_text(encoding="utf-8")
for a, b in [("out = E.estimate(a.data_dir, seed=2, start_khz=7.9)", "out = E.estimate(a.data_dir, seed=2, start_khz=8.6)"),
             ("the start puts every call at or above 7.9 kHz in the seet class", "the start puts every call at or above 8.6 kHz in the seet class"),
             ("models log M(t) as a stationary Gaussian AR(1) process on the same 60-s steps", "models log M(t) as a stationary Gaussian AR(1) process on the same 300-s steps"),
             ("Its persistence a = corr(log M(t), log M(t + 60 s))", "Its persistence a = corr(log M(t), log M(t + 300 s))"),
             ("with a kept at or above exp(-60 / 1200)", "with a kept at or above exp(-300 / 1200)")]:
    assert a in t, a[:70]
    t = t.replace(a, b)
q.write_text(t, encoding="utf-8", newline="\n")
print("final reference settings written")
