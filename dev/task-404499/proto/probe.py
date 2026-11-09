"""Go/no-go probe driver for #404499 (one process; BLAS pinned to one thread).

usage: python probe.py <out.jsonl> <n_sess> <method,...> <spec,...> [replicate k] [rate multiplier]
methods: ref (moments reference), nolevel, inar, sm5, sm15, jitter381730, exact381730
Each line: spec, method, replicate, seconds, truth, estimate, errors (max |dA|, |drho|, max |df|).
"""
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import attacks  # noqa: E402
import gen  # noqa: E402
import moments  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
EST381730 = os.path.join(REPO, "tasks", "task-381730", "solution", "estimate.py")
VENV_PY = os.path.join(REPO, ".venv", "Scripts", "python.exe")   # has numba (the 381730 estimator needs it)


def errors(est, truth):
    A = np.array(est["branching_matrix"]); At = np.array(truth["A"])
    rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    return dict(dA=float(np.abs(A - At).max()), drho=rho - truth["rho"],
                df=float(np.abs(np.array(est["endogenous_fraction"]) - np.array(truth["f"])).max()),
                dA_entries=(A - At).round(3).tolist(),
                df_each=(np.array(est["endogenous_fraction"]) - np.array(truth["f"])).round(3).tolist())


def run_381730(sim, jitter):
    with tempfile.TemporaryDirectory() as td:
        if jitter:
            gen.write_events_format(sim, td, np.random.default_rng(1))
        else:
            gen.write_exact_events(sim, td)
        out = os.path.join(td, "out.json")
        env = dict(os.environ, NUMBA_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
        subprocess.run([VENV_PY, EST381730, "--data-dir", td, "--output", out], check=True, env=env,
                       stdout=subprocess.DEVNULL)
        return json.load(open(out))


def main():
    out, n_sess, methods, specs = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
    rep = int(sys.argv[5]) if len(sys.argv) > 5 else 0
    mult = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    for name in specs:
        spec = dict(gen.BENCH[name])
        spec["m"] = (np.asarray(spec["m"], float) * mult).tolist()
        sim = gen.simulate(spec, n_sess=n_sess, seed=spec["seed"] + 1000 * rep)
        for meth in methods:
            t0 = time.time()
            if meth == "ref":
                est = moments.estimate(sim["counts"], sim["mask"])
            elif meth == "nolevel":
                est = moments.estimate(sim["counts"], sim["mask"], fix_v=1e-6)
            elif meth == "inar":
                est = attacks.inar(sim["counts"], sim["mask"])
            elif meth.startswith("sm"):
                est = attacks.smoother_inar(sim["counts"], sim["mask"], float(meth[2:]))
            elif meth == "jitter381730":
                est = run_381730(sim, True)
            elif meth == "exact381730":
                est = run_381730(sim, False)
            else:
                raise SystemExit(f"unknown method {meth}")
            rec = dict(spec=name, method=meth, rep=rep, mult=mult, n_sess=n_sess, sec=round(time.time() - t0, 1),
                       truth=sim["truth"], est=est, err=errors(est, sim["truth"]))
            with open(out, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")
            e = rec["err"]
            print(f"{name} x{mult:g} {meth:13s} rep{rep} {rec['sec']:6.1f}s  dA {e['dA']:.3f}  drho {e['drho']:+.3f}  "
                  f"df {e['df']:.3f}", flush=True)


if __name__ == "__main__":
    main()
