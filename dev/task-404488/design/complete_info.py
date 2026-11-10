"""Information wall under the current generator: Var(x), Var(y), corr(x, y) from the TRUE child counts of every call
(factorial moments, calls in the last 600 s dropped). Re-implements simulate() with parent bookkeeping and the same
random stream. usage: python complete_info.py SPEC_NAME OFFSET [DAYS FACTOR]"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402

name, off = sys.argv[1], int(sys.argv[2])
spec = dict(G.SPECS[name])
if len(sys.argv) > 3:
    G.N_DAYS = int(sys.argv[3]); G.T_END = G.N_DAYS * G.DAY; spec["base"] = [b * float(sys.argv[4]) for b in spec["base"]]
rng = np.random.default_rng(spec["seed"] + 1000 * off)
A = np.asarray(spec["A"], float); cm = spec["cm"]
times, species, par, cause = [], [], [], []
salx, saly = {}, {}
for i in range(G.D):
    for t0 in G.exogenous_times(rng, spec["level"], spec["base"][i], spec["shape"][i], None):
        times.append(t0); species.append(i); par.append(-1); cause.append(0)
        k0 = len(times) - 1
        if rng.uniform() < cm["p"]:
            nf = G.cm_count(rng, cm); kinds = rng.choice(G.D, nf, p=cm["mix"][i])
            for r, dl in zip(kinds, G.cm_delays(rng, cm, nf)):
                if t0 + dl < G.T_END:
                    times.append(t0 + dl); species.append(int(r)); par.append(k0); cause.append(1)
nc = {}; nh = {}
frontier = list(range(len(times)))
while frontier:
    xs, ys = G.salience_draw(rng, spec["sal"], len(frontier))
    nxt = []
    for k, x, y in zip(frontier, xs, ys):
        j, tk = species[k], times[k]; a = b = 0; salx[k] = x; saly[k] = y
        for i in range(G.D):
            m = rng.poisson(A[i, j] * (x if i == j else y))
            if m:
                for dl in G.lomax_delays(rng, spec["c"][j], spec["g"][j], m, G.D_CON if i == j else G.D_HET):
                    if tk + dl < G.T_END:
                        times.append(tk + dl); species.append(i); nxt.append(len(times) - 1); par.append(k); cause.append(2)
                        if i == j:
                            a += 1
                        else:
                            b += 1
        nc[k] = a; nh[k] = b
    frontier = nxt
t = np.asarray(times); sp = np.asarray(species)
keep = t < G.T_END - 600.0
c = np.array([nc[k] for k in range(len(t))])[keep]; h = np.array([nh[k] for k in range(len(t))])[keep]; s = sp[keep]
Mc = np.diag(A)[s]; Mh = (A.sum(0) - np.diag(A))[s]
vx = np.mean(c * (c - 1)) / np.mean(Mc ** 2) - 1; vy = np.mean(h * (h - 1)) / np.mean(Mh ** 2) - 1
cr = (np.mean(c * h) / np.mean(Mc * Mh) - 1) / np.sqrt(vx * vy)
m = G.salience_moments(spec["sal"])
print(f"{name} off {off} N {len(t)}: Vc {vx:.3f} ({m['var_con']:.3f}) Vh {vy:.3f} ({m['var_het']:.3f}) corr {cr:.3f} ({m['corr']:.3f})")

if len(sys.argv) > 5:          # save the true latent structure in the generator's sorted order
    tr = np.round(t, 3); order = np.lexsort((sp, tr)); pos = np.empty_like(order); pos[order] = np.arange(len(order))
    P = np.asarray(par); Cz = np.asarray(cause)
    np.savez(sys.argv[5], lab=Cz[order], parent=np.where(P[order] >= 0, pos[np.maximum(P[order], 0)], -1),
             x=np.array([salx[k] for k in range(len(t))])[order], y=np.array([saly[k] for k in range(len(t))])[order])
    print("saved", sys.argv[5])
