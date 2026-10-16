"""Check the restriction on G stated in instruction.md for every literature (dev and hidden), and
write g_bounds.md (shipped in solution/evidence/). Exact: closed-form CDFs, no simulation.

Stated: the standard deviation of G is at most SD_MAX, and less than TAIL_MAX of its mass lies
outside [-BOUND, BOUND]. Consequence (Cauchy-Schwarz): the mass outside the interval moves the mean
by at most sqrt(TAIL_MAX * SD_MAX^2).

usage: python g_bounds.py <path to tests/generate_data.py>
"""
import importlib.util
import math
import sys
from pathlib import Path

from scipy import stats

SD_MAX, TAIL_MAX, BOUND = 0.5, 1e-6, 3.0


def components(g):
    if g[0] == "normal":
        return [(1.0, stats.norm(g[1], g[2]), 0.0, 1)]
    if g[0] == "gamma":
        shape, mean, sd, sign = g[1:]
        scale = sd / math.sqrt(shape)
        base = mean - shape * scale if sign > 0 else mean + shape * scale
        return [(1.0, stats.gamma(shape, scale=scale), base, sign)]
    return [(w, stats.norm(m, s), 0.0, 1) for w, m, s in g[1]]


def mass_outside(g, b):
    tot = 0.0
    for w, dist, base, sign in components(g):
        # theta = base + sign * X
        hi, lo = (b - base) * sign, (-b - base) * sign
        if sign < 0:
            hi, lo = lo, hi
        tot += w * (dist.sf(hi) + dist.cdf(lo))
    return tot


def mean_sd(g):
    if g[0] == "normal":
        return g[1], g[2]
    if g[0] == "gamma":
        return g[2], g[3]
    mu = sum(w * m for w, m, _ in g[1])
    return mu, math.sqrt(sum(w * (s * s + (m - mu) ** 2) for w, m, s in g[1]))


def main(gen_path):
    spec = importlib.util.spec_from_file_location("generate_data", gen_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    rows, ok = [], True
    for name, sp in mod.SPECS.items():
        g = sp["G"]
        mu, sd = mean_sd(g)
        tail = mass_outside(g, BOUND)
        good = sd <= SD_MAX and tail < TAIL_MAX
        ok &= good
        rows.append(f"| {name} | {g[0]} | {mu:.3f} | {sd:.3f} | {tail:.1e} | {'yes' if good else 'NO'} |")
    shift = math.sqrt(TAIL_MAX * SD_MAX ** 2)
    text = f"""# Stated restriction on G, checked for every literature

`instruction.md` states that the standard deviation of $ G $ is at most {SD_MAX} and that less
than $ 10^{{-6}} $ of its mass lies outside $ [-{BOUND:g}, {BOUND:g}] $. Exact values from the generator's
parameters (`tests/generate_data.py`, closed-form CDFs):

| Literature | $ G $ family | Mean (truth) | SD | Mass outside $ [-3, 3] $ | Restriction holds |
|---|---|---|---|---|---|
""" + "\n".join(rows) + f"""

Consequence: for any $ G $ in the stated class, the mass outside $ [-3, 3] $ changes the mean by at
most $ \\sqrt{{10^{{-6}} \\times {SD_MAX}^2}} = {shift:.4f} $ (Cauchy–Schwarz), so a vanishing
far-tail mass cannot move the mean by a visible amount.
"""
    out = Path(__file__).resolve().parent / "g_bounds.md"
    out.write_text(text, encoding="utf-8", newline="\n")
    print(text)
    if not ok:
        sys.exit("restriction violated")


if __name__ == "__main__":
    main(sys.argv[1])
