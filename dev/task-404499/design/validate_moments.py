"""Check the reference's exact binned moments against a long simulation of the shipped generator (no outages).
usage: python validate_moments.py <spec name> <n_sessions> <out.txt>"""
import os, sys
os.environ["OPENBLAS_NUM_THREADS"] = "1"
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
TASK = os.path.join(HERE, "..", "..", "..", "tasks", "task-404499")
sys.path.insert(0, os.path.join(TASK, "tests")); sys.path.insert(0, os.path.join(TASK, "solution"))
import generate_data as gd, estimate as E
name, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
spec = dict(gd.SPECS[name]); spec["outage_frac"] = 0.0
gd.N_DAYS = n
sim = gd.simulate(spec, np.random.default_rng(777))
y = sim["counts"].astype(float); mask = sim["mask"]
P = E.Problem(sim["counts"], mask)
vF, vM, vU = (np.exp(spec[k] ** 2) - 1 for k in ("day_sd", "traffic_sd", "lev_sd"))
x = E.pack(spec["A"], spec["c"], spec["g"], [np.log(vF), np.log(vM), np.log(spec["traffic_dwell"] - E.TAU_MIN),
                                            np.log(vU), np.log(spec["dwell"] - E.TAU_MIN)])
md = P.model(x)
Kc, Ko, _ = P.level_terms(x[15:])
cb = E.Cov(md["W"], md["Wbar"], md["B"], md["mean"], Kc, Ko)
lines = [f"{name}: {n} sessions without outages, seed 777; model at the true parameters (profile fitted by NNLS)"]
for b0 in (0, 90, 180, 345):
    C = cb.block(b0).reshape(E.BLK, E.D, E.BLK, E.D)
    yb = y[:, b0:b0 + E.BLK, :]
    r = yb - yb.mean(0)
    Ce = np.einsum("sbi,scj->bicj", r, r) / (n - 1)
    lines.append(f" block {b0}: mean model {np.round(md['mean'][b0 + 10], 3)} empirical {np.round(yb[:, 10].mean(0), 3)}")
    for lag in (0, 1, 2, 5, 15, 29):
        bb = np.arange(0, E.BLK - lag)
        m_ = np.mean([C[b, :, b + lag, :] for b in bb], 0); e_ = np.mean([Ce[b, :, b + lag, :] for b in bb], 0)
        se = np.sqrt(np.mean([np.outer(np.diag(C[b, :, b, :]), np.diag(C[b + lag, :, b + lag, :])) for b in bb], 0) / n / len(bb) * 3)
        lines.append(f"   lag {lag:2d}: model {np.round(m_, 2).tolist()}  empirical {np.round(e_, 2).tolist()}  ~se {np.round(se.max(), 2)}")
open(out, "w").write("\n".join(lines) + "\n"); print("\n".join(lines))
