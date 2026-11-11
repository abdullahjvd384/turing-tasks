"""One-off: apply the check-10 premise fixes to tasks/task-393445/tests/generate_data.py (run from repo root)."""
import re

p = "tasks/task-393445/tests/generate_data.py"
s = open(p, encoding="utf-8").read()


def rep(a, b):
    global s
    assert s.count(a) == 1, a[:70]
    s = s.replace(a, b)


rep("""        slow: Poisson(Bs[i][j]) decisions on instrument i, primary trades at truncated-Lomax delays
              g_j(s) ~ (1 + s / c_j)^-(1 + gamma_j) on [0, 600] s;
        fast: Poisson(Bf[i][j]) decisions on instrument i, primary trades at delays from ONE fast law phi on
              [F_LO, F_HI] = [0.02, 0.5] s (the same law for every pair (i, j); its form differs between datasets:
              lognorm, unif, gamma, twopeak = mixture of two log-normals), independent of the slow group.""",
    """        power-law ("slow" in the code): Poisson(Bs[i][j]) decisions on instrument i, primary trades at
              delays from the truncated, shifted Lomax law g_j(s) ~ (1 + (s - D0) / c_j)^-(1 + gamma_j) on
              [D0, 600] s, D0 = 0.02 s (no reaction is faster than the 20-ms latency floor);
        fast (latency-bound hedges and quote matching): Poisson(Bf[i][j]) decisions on instrument i, primary
              trades at delays from ONE fast law phi on [F_LO, F_HI] = [0.02, 0.5] s (the same law for every
              pair (i, j); its form differs between datasets: lognorm, unif, gamma, twopeak = mixture of two
              log-normals), independent of the power-law group.""")
rep("L_CUT = 600.0\n", "L_CUT = 600.0\nD0 = 0.02          # latency floor of every reaction (s)\n")
rep("""def lomax_delays(rng, c, g, n):
    z = 1.0 - (1.0 + L_CUT / c) ** (-g)
    return c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)""",
    """def lomax_delays(rng, c, g, n):
    \"\"\"n draws from the shifted truncated Lomax law on [D0, L_CUT] (inverse CDF).\"\"\"
    z = 1.0 - (1.0 + (L_CUT - D0) / c) ** (-g)
    return D0 + c * ((1.0 - rng.uniform(0.0, 1.0, n) * z) ** (-1.0 / g) - 1.0)""")
rep("# Bs / Bf: slow / fast decisions", "# Bs / Bf: power-law / fast decisions")
rep("seed=4456, Bs=[[.03, .20, .00], [.00, .03, .20], [.20, .00, .03]]",
    "seed=4456, Bs=[[.09, .14, .00], [.00, .09, .14], [.14, .00, .09]]")


def shrink(m):
    a1 = [round(0.2 + 0.5 * (x - 0.3), 2) for x in eval(m.group(1))]          # 0.3..0.7 -> 0.20..0.40
    a2 = [round(0.05 + 0.5 * (x - 0.1), 3) for x in eval(m.group(3))]         # 0.10..0.20 -> 0.05..0.10
    p1 = [min(17, max(13, x)) for x in eval(m.group(2))]
    return f"day=dict(a1={a1}, p1={p1}, a2={a2}, p2={m.group(4)})"


s, n = re.subn(r"day=dict\(a1=(\[[^\]]*\]), p1=(\[[^\]]*\]), a2=(\[[^\]]*\]), p2=(\[[^\]]*\])\)", shrink, s)
assert n == 9, n
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("patched", n)
