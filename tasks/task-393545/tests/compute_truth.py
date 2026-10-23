"""Ground truth k_eff of every field of the additional datasets (offline; run from the task folder).

python3 tests/compute_truth.py <data dir> [workers]   ->  <data dir>/ground_truth.json

The answer is the solution of the system assembled by tests/composite_operator.py, an explicit list of directed COO
entries written from the instruction's entry list (no code shared with the reference solver). It is solved by
flexible conjugate gradients on the SPD form D A x = D b, with every residual and matvec computed by that
independent assembly; the multigrid of solution/amr_poisson3d.py (float64 variant) is used only as the
preconditioner, i.e. it changes how fast the iteration converges, not what it converges to. A field is accepted
only if the independently computed residual rho2 = ||b - A x||_V / ||b||_V is at most 2e-10 (the float64 evaluation floor of the 13.7 million-entry assembly is near 1e-10) and the fluxes through
x = 0 and x = 1 agree to 1e-9 (discrete conservation; the iteration continues until they agree to 1e-10). (scipy CG with pyamg smoothed aggregation, tried first, did
not converge within minutes per field at these contrasts.)
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _modules():
    import importlib.util
    mods = []
    for name, fn in (("geom3d", "problem_geom3d.py"), ("field3d", "problem_field3d.py")):
        spec = importlib.util.spec_from_file_location(name, HERE / fn)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
        mods.append(mod)
    sys.path.insert(0, str(HERE))
    return mods


def solve_field(args):
    path, j = args
    import importlib.util
    import time
    geom, field = _modules()
    from composite_operator import CompositeOperator
    spec = importlib.util.spec_from_file_location("ref_solver", HERE.parent / "solution" / "amr_poisson3d.py")
    S = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(S)
    t0 = time.time()
    boxes = field.read_fields(path)[j]
    op = CompositeOperator(geom, field, boxes)
    cfg = geom.BASE64
    hier = S.Hierarchy(cfg, boxes, precond_dtype="f64")
    act, n = op.active, cfg.base_n

    def unpack(v):
        c = np.zeros((1, n, n, n))
        c[0][act] = v[:op.n_c]
        return c, v[op.n_c:].reshape((1,) + cfg.patch_shape).copy()

    def pack(t):
        return np.concatenate([t[0][0][act], t[1][0].ravel()])

    f = op.dirichlet_rhs()
    bB = op.vol * f
    x = np.zeros_like(bB)
    r = bB.copy()
    z = pack(hier.precond(unpack(r)))
    p = z.copy()
    rz = r @ z
    r_old = r.copy()
    its, rho2 = 0, 1.0
    for its in range(1, 81):
        q = op.vol * op.apply(p)
        alpha = rz / (p @ q)
        x += alpha * p
        r_old[:] = r
        r -= alpha * q
        if its % 3 == 0 or its > 10:
            rho2 = op.rho2(f, x)
            k_in, k_out = op.k_eff(x)
            if rho2 <= 2e-10 and abs(k_out / k_in - 1.0) <= 1e-10:
                break
        z = pack(hier.precond(unpack(r)))
        beta = (z @ (r - r_old)) / rz          # flexible (Polak-Ribiere) CG
        rz = r @ z
        p = z + beta * p
    rho2 = op.rho2(f, x)
    k_in, k_out = op.k_eff(x)
    res = {"k_eff": k_in, "k_out": k_out, "rho2": rho2, "iterations": its, "seconds": round(time.time() - t0, 1)}
    print(Path(path).name, j, res, flush=True)
    return res


if __name__ == "__main__":
    data = Path(sys.argv[1])
    workers = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    _geom, _field = _modules()
    jobs = []
    for p in sorted(data.glob("hidden_fields_*.json")):
        for j in range(len(_field.read_fields(p))):
            jobs.append((str(p), j))
    with ProcessPoolExecutor(workers) as ex:
        res = list(ex.map(solve_field, jobs))
    truth = {}
    for (p, j), r in zip(jobs, res):
        ds = Path(p).stem[len("hidden_fields_"):]
        assert r["rho2"] <= 2e-10 and abs(r["k_out"] / r["k_eff"] - 1) <= 1e-9, (p, j, r)
        truth.setdefault(ds, []).append(r["k_eff"])
    (data / "ground_truth.json").write_text(json.dumps({k: truth[k] for k in sorted(truth)}, indent=1) + "\n",
                                           encoding="utf-8", newline="\n")
