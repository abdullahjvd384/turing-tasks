"""v3 bench (dev only): hidden specifications converted to the factor level and recognition errors.
usage: python bench.py gen NAME K EPS DELTA OUTDIR | fit DATA_DIR MODE LEVEL SWEEPS OUT_JSON"""
import copy, json, sys, time
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "tasks/task-404488/tests")); sys.path.insert(0, str(ROOT / "tasks/task-404488/solution"))
import generate_data as G


def v3(spec, eps, delta, share=0.6):
    s = copy.deepcopy(spec)
    lv = spec["level"]; sd = lv["sd"]
    s["level"] = dict(common=dict(lv, sd=round(sd * np.sqrt(share), 3)), idio=dict(lv, sd=round(sd * np.sqrt(1 - share), 3)))
    s["recog"] = dict(eps=eps, delta=delta)
    return s


if __name__ == "__main__" and sys.argv[1] == "gen":
    name, k, eps, delta, out = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]), sys.argv[6]
    G.SPECS["bench"] = v3(G.SHIP[name], eps, delta)
    rec = G.run_one("bench", out, k)
    print(out, rec["n_trades"], round(rec["spectral_radius"], 3), np.round(rec["endogenous_fraction"], 3),
          np.round(rec["abandoned_share"], 3), rec["misreads"])
elif __name__ == "__main__":
    import estimate as E
    data, mode, level, sweeps, out = sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]
    t0 = time.time()
    rf = None
    if mode.startswith("fixtrue"):
        tr0 = json.loads((Path(data) / "truth.json").read_text()); rf = (tr0["recognition"]["eps"], tr0["recognition"]["delta"])
        mode = "full"
    est = E.fit(data, mode=mode, level=level, sweeps=sweeps, verbose=True, recog_fixed=rf)
    mode = sys.argv[3]
    tr = json.loads((Path(data) / "truth.json").read_text())
    A = np.asarray(est["A"]); At = np.asarray(tr["branching_matrix"])
    res = dict(data=data, mode=mode, level=level, sweeps=sweeps, secs=round(time.time() - t0, 1),
               dA=round(float(np.abs(A - At).max()), 4), drho=round(est["rho"] - tr["spectral_radius"], 4),
               df=np.round(np.asarray(est["f"]) - tr["endogenous_fraction"], 4).tolist(),
               dq=np.round(np.asarray(est["q"]) - tr["abandoned_share"], 4).tolist(),
               eps=round(est["eps"], 4), delta=round(est["delta"], 4), truth_recog=tr["recognition"])
    Path(out).write_text(json.dumps(res, indent=1)); print(json.dumps(res))
