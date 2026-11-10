"""Information wall: moments of the salience pair from the TRUE parent counts (complete information).

Re-simulates a specification with the generator's own draws plus parent bookkeeping (same law, own seed stream),
then estimates Var(x), Var(y), corr(x, y) from the factorial moments of each call's conspecific and heterospecific
response counts: E[n_c (n_c - 1)] = M_c^2 E[x^2], E[n_h (n_h - 1)] = M_h^2 E[y^2], E[n_c n_h] = M_c M_h E[x y],
with M the call's expected counts (A column, censoring at the end ignored: the last 600 s are dropped).
usage: python complete_info.py SPEC [REPS]
"""
import sys

import numpy as np

import proto_specs as P

G = P.G


def sim_counts(spec, rng):
    A = np.asarray(spec["A"], float)
    # exogenous + co-evoked calls as in the generator
    roots = []
    for i in range(G.D):
        for t0 in G.exogenous_times(rng, spec["level"], spec["base"][i], spec["amp"][i], spec["peak"][i]):
            roots.append((t0, i))
            if rng.uniform() < spec["cm"]["p"]:
                nf = G.cm_count(rng, spec["cm"])
                for r, dl in zip(rng.choice(G.D, nf, p=spec["cm"]["mix"][i]), G.cm_delays(rng, spec["cm"], nf)):
                    roots.append((t0 + dl, int(r)))
    sp = [s for _, s in roots]; tt = [t for t, _ in roots]
    nc, nh = [], []
    frontier = list(range(len(sp)))
    while frontier:
        xs, ys = G.salience_draw(rng, spec["sal"], len(frontier))
        nxt = []
        for k, x, y in zip(frontier, xs, ys):
            j = sp[k]; a = b = 0
            for i in range(G.D):
                m = rng.poisson(A[i, j] * (x if i == j else y))
                if i == j:
                    a += m
                else:
                    b += m
                for _ in range(m):
                    sp.append(i); tt.append(tt[k] + 1.0); nxt.append(len(sp) - 1)
            nc.append(a); nh.append(b)
        frontier = nxt
    # nc/nh are appended in BFS order = index order of frontier processing; rebuild by index
    return np.asarray(sp), np.asarray(nc), np.asarray(nh)


def moments(spec, sp, nc, nh):
    A = np.asarray(spec["A"], float)
    Mc = np.diag(A)[sp]; Mh = (A.sum(0) - np.diag(A))[sp]
    ex2 = np.mean(nc * (nc - 1)) / np.mean(Mc ** 2)
    ey2 = np.mean(nh * (nh - 1)) / np.mean(Mh ** 2)
    exy = np.mean(nc * nh) / np.mean(Mc * Mh)
    vx, vy = ex2 - 1, ey2 - 1
    return vx, vy, (exy - 1) / np.sqrt(vx * vy)


if __name__ == "__main__":
    name = sys.argv[1]; reps = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    spec = P.SPECS[name]
    tm = G.salience_moments(spec["sal"])
    print(name, "truth V", round(tm["var_con"], 3), round(tm["var_het"], 3), "corr", round(tm["corr"], 3))
    for r in range(reps):
        sp, nc, nh = sim_counts(spec, np.random.default_rng(5000 + r))
        # processing order equals index order (frontier lists are increasing), so nc[k] belongs to call k
        print("  rep", r, "N", len(sp), "est", [round(v, 3) for v in moments(spec, sp, nc, nh)])
