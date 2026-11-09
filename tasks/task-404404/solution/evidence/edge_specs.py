"""Identifiability attack: two datasets at the edges of the class the instruction states, written by the shipped
generator (tests/generate_data.py) with its truth; the reference is then run on them (edge_results.txt).

  edge_A  slowest stated delay law everywhere (c = 10 s, gamma = 0.7), every species with two males, the smallest
          stated salience variance (0.30, two-point 0.5 / 1.6), every column sum at the stated minimum 0.25, the level at
          its stated persistence edge (jump process, mean spacing 1200 s, log-sd 0.75)
  edge_B  fastest stated delay law everywhere (c = 1 s, gamma = 1.5), census (2, 1, 2), the largest stated salience
          variance (1.30: 3 Beta(0.18, 0.36)), large column sums (0.53-0.60), semi-Markov level, log-sd 0.75

usage: python edge_specs.py OUT_DIR   (writes OUT_DIR/edge_A, OUT_DIR/edge_B)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tests"))
import generate_data as G  # noqa: E402

G.SPECS["edge/edge_A"] = dict(
    seed=4901, n=[2, 2, 2], A=[[.10, .075, .075], [.075, .10, .075], [.075, .075, .10]],
    c=[10, 10, 10], g=[.7, .7, .7], m=[0.0225, 0.0225, 0.0225], dawn=[(5.5, 1.3), (5.5, 1.3), (5.5, 1.3)],
    day=[.16, .16, .16], dusk=[.30, .30, .30], act=("jump", .75, 1200), sal=("two", .5, 1.6))
G.SPECS["edge/edge_B"] = dict(
    seed=4902, n=[2, 1, 2], A=[[.30, .20, .14], [.14, .00, .12], [.14, .20, .30]],
    c=[1, 1, 1], g=[1.5, 1.5, 1.5], m=[0.0225, 0.0225, 0.0225], dawn=[(6.0, 1.3), (5.5, 1.3), (6.0, 1.3)],
    day=[.16, .16, .16], dusk=[.30, .30, .30], act=("semimarkov", .75, 1500), sal=("beta", .18))

if __name__ == "__main__":
    out = sys.argv[1]
    for name in ("edge/edge_A", "edge/edge_B"):
        mean, top, kurt = G.salience_law(G.SPECS[name]["sal"])
        rec = G.run_one(name, os.path.join(out, name.split("/")[1]))
        print(f"{name}: songs {rec['n_calls']} V {rec['salience_variance']:.3f} (law variance {mean:.3f}, max {top:.2f}) "
              f"colsum {[round(sum(col), 3) for col in zip(*G.SPECS[name]['A'])]} rho {rec['spectral_radius']:.3f} "
              f"shape max/min half-hour {max(rec['shape_max_ratio_half_hour']):.2f}")


def variants():
    """One-factor variants of edge_A (development diagnostics): which stated edge breaks the salience variance."""
    base = dict(G.SPECS["edge/edge_A"])
    mid = dict(base, c=[3, 3, 3], g=[1.0, 1.0, 1.0], A=[[.16, .11, .11], [.11, .16, .11], [.11, .11, .16]],
               act=("jump", .6, 2000), sal=("two", .5, 1.6))                       # only the low variance kept
    G.SPECS["edge/va_lowV"] = dict(mid, seed=4911)
    G.SPECS["edge/va_slow"] = dict(mid, seed=4912, c=[10, 10, 10], g=[.7, .7, .7])  # + slowest kernel
    G.SPECS["edge/va_weak"] = dict(mid, seed=4913, A=base["A"])                     # + column sums 0.25
    G.SPECS["edge/va_level"] = dict(mid, seed=4914, act=base["act"])                # + level at its edge
    return ["edge/va_lowV", "edge/va_slow", "edge/va_weak", "edge/va_level"]


def narrowed():
    """Edges of the NARROWED stated class (c <= 7 s, gamma >= 0.75, level sd <= 0.7 x mean, corr >= 1 - u/1400):
    edge_A2 (every edge at once, two seeds), va_slow2 (only the slowest delay law), va_level2 (only the level edge)."""
    base = dict(G.SPECS["edge/edge_A"])
    mid = dict(base, c=[3, 3, 3], g=[1.0, 1.0, 1.0], A=[[.16, .11, .11], [.11, .16, .11], [.11, .11, .16]],
               act=("jump", .6, 2000))
    lvl = ("jump", .9, 1400)                                   # sd / mean 0.706 under the generator's level cap
    G.SPECS["edge/edge_A2"] = dict(base, seed=4921, c=[7, 7, 7], g=[.75, .75, .75], act=lvl)
    G.SPECS["edge/edge_A2s"] = dict(base, seed=4922, c=[7, 7, 7], g=[.75, .75, .75], act=lvl)
    G.SPECS["edge/va_slow2"] = dict(mid, seed=4923, c=[7, 7, 7], g=[.75, .75, .75])
    G.SPECS["edge/va_level2"] = dict(mid, seed=4924, act=lvl)
    return ["edge/edge_A2", "edge/edge_A2s", "edge/va_slow2", "edge/va_level2"]


def final_edges():
    """Edges of the FINAL stated class (c <= 7 s, gamma >= 0.75, salience variance >= 0.35, level sd <= 0.6 x mean,
    corr >= 1 - u/1500, column sums >= 0.25): edge_A3 / edge_A3s every edge at once (two seeds, census (2, 2, 2)),
    edge_A3c the same with column sums 0.28."""
    base = dict(G.SPECS["edge/edge_A"])
    lvl = ("jump", .72, 1500)                                  # sd / mean about 0.60 under the generator's level cap
    sal = ("two", .45, 1.6)                                    # variance 0.35 (two-point 0.45 / 1.6)
    G.SPECS["edge/edge_A3"] = dict(base, seed=4931, c=[7, 7, 7], g=[.75, .75, .75], act=lvl, sal=sal)
    G.SPECS["edge/edge_A3s"] = dict(base, seed=4932, c=[7, 7, 7], g=[.75, .75, .75], act=lvl, sal=sal)
    G.SPECS["edge/edge_A3c"] = dict(base, seed=4933, c=[7, 7, 7], g=[.75, .75, .75], act=lvl, sal=sal,
                                    A=[[.12, .08, .08], [.08, .12, .08], [.08, .08, .12]])
    return ["edge/edge_A3", "edge/edge_A3s", "edge/edge_A3c"]


def q_floor_edges():
    """Edges of the class with a per-listener floor (conspecific q >= 0.2, heterospecific q >= 0.06; generated 0.22-0.26
    and 0.07-0.18): census (2, 2, 2), every q at its floor (A_ii = 1 x 0.2, A_ij = 2 x 0.06), slowest delays, the level
    at its edge, salience variance 0.33. Two seeds."""
    base = dict(G.SPECS["edge/edge_A"])
    lvl = ("jump", .72, 1500)
    sal = ("two", .45, 1.6)
    A = [[.20, .12, .12], [.12, .20, .12], [.12, .12, .20]]
    G.SPECS["edge/edge_A4"] = dict(base, seed=4941, c=[7, 7, 7], g=[.75, .75, .75], act=lvl, sal=sal, A=A)
    G.SPECS["edge/edge_A4s"] = dict(base, seed=4942, c=[7, 7, 7], g=[.75, .75, .75], act=lvl, sal=sal, A=A)
    return ["edge/edge_A4", "edge/edge_A4s"]
