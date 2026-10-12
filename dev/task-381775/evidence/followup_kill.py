"""Kill test for a candidate hidden structure: unrecorded follow-up (step-out) sampling.

Round 1 is the stated model (Poisson process with log-intensity alpha + beta S + gamma d). In round 2 the
crews return to the round-1 samples with the highest values (top TOP fraction) and take Poisson(M) extra
samples within R km of each. The file does not record the round. A design that depends only on observed
values is ignorable when the rounds are known; without them a model that treats every location as a draw
from the stated Poisson process reads the follow-up clusters as stronger preferential sampling.

Runs the reference and the passing blind-trial program (blind_trials/careful_v4) on such sites and on the
same sites without round 2 (same field, same round-1 samples plus nothing).

usage: python followup_kill.py SPEC[,SPEC...] [TOP M R]       rows appended to followup_kill.jsonl
"""
import os

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "provenance"))
sys.path.insert(0, str(HERE))
import generate_data as G  # noqa: E402
import estimators as V  # noqa: E402

OUT = HERE / "followup_kill.jsonl"
TRIAL = HERE / "blind_trials" / "careful_v4" / "estimate.py"


class _CpuClock:
    time = staticmethod(time.process_time)


V.E.time = _CpuClock


def simulate(spec, top, m, r, n1_frac):
    rng = np.random.default_rng(spec["seed"])
    S = G.field(rng, spec["sig2"], spec["phi"])
    d = G.L / G.G
    g = (np.arange(G.G) + 0.5) * d
    gx, gy = np.meshgrid(g, g, indexing="ij")
    roads = G.random_roads(rng, spec["nroads"])
    dist = G.road_distance(np.c_[gx.ravel(), gy.ravel()], roads).reshape(G.G, G.G)
    eta = spec["beta"] * S + spec["gamma"] * dist
    alpha = np.log(n1_frac * spec["n_target"] / G.L ** 2) - np.log(np.mean(np.exp(eta)))
    cnt = rng.poisson(np.exp(alpha + eta) * d * d)
    ii, jj = np.nonzero(cnt)
    rep = cnt[ii, jj]
    ii, jj = np.repeat(ii, rep), np.repeat(jj, rep)
    x = (ii + rng.uniform(size=ii.size)) * d
    y = (jj + rng.uniform(size=jj.size)) * d
    val = spec["mu"] + S[ii, jj] + spec["tau"] * rng.normal(size=ii.size)
    # round 2: step-out samples around the highest round-1 values
    parents = np.nonzero(val >= np.quantile(val, 1.0 - top))[0]
    k = rng.poisson(m, parents.size)
    px, py = np.repeat(x[parents], k), np.repeat(y[parents], k)
    rad, ang = r * np.sqrt(rng.uniform(size=px.size)), rng.uniform(0, 2 * np.pi, px.size)
    fx, fy = px + rad * np.cos(ang), py + rad * np.sin(ang)
    ok = (fx > 0) & (fx < G.L) & (fy > 0) & (fy < G.L)
    fx, fy = fx[ok], fy[ok]
    fval = spec["mu"] + S[np.minimum((fx / d).astype(int), G.G - 1), np.minimum((fy / d).astype(int), G.G - 1)] \
        + spec["tau"] * rng.normal(size=fx.size)
    level = round(spec["mu"] + spec["c_level"] * np.sqrt(spec["sig2"]), 2)
    F = spec["mu"] + S
    both = (np.round(np.r_[x, fx], 4), np.round(np.r_[y, fy], 4), np.round(np.r_[val, fval], 3))
    first = (np.round(x, 4), np.round(y, 4), np.round(val, 3))
    return dict(both=both, first=first, roads=roads, level=level, truth=float(F.mean()),
                exceed=float((F > level).mean()), n1=int(x.size), n2=int(fx.size))


def run_trial(x, y, v, roads, level):
    work = Path(tempfile.mkdtemp(prefix="psfu_"))
    try:
        G.write(work / "data", dict(x=x, y=y, val=v, roads=roads, level=level))
        subprocess.run([sys.executable, str(TRIAL), "--data-dir", str(work / "data"), "--output", str(work / "o.json")],
                       cwd=work, capture_output=True, text=True, timeout=900)
        return json.loads((work / "o.json").read_text())
    except Exception as exc:  # noqa: BLE001
        return {"site_mean": float("nan"), "exceed_frac": float("nan"), "error": repr(exc)}
    finally:
        shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    top, m, r = (float(a) for a in sys.argv[2:5]) if len(sys.argv) > 4 else (0.15, 3.0, 0.2)
    for name in sys.argv[1].split(","):
        spec = dict(G.SPECS[f"hidden/{name}"])
        spec["seed"] = [spec["seed"], 71000]
        sim = simulate(spec, top, m, r, n1_frac=1.0 / (1.0 + top * m))
        for data in ("both", "first"):
            x, y, v = sim[data]
            for est in ("reference", "careful_v4"):
                out = V.reference(x, y, v, sim["roads"], sim["level"]) if est == "reference" \
                    else run_trial(x, y, v, sim["roads"], sim["level"])
                row = dict(spec=name, top=top, m=m, r=r, data=data, est=est, n1=sim["n1"], n2=sim["n2"], n=int(x.size),
                           err_mean=out["site_mean"] - sim["truth"], err_exceed=out["exceed_frac"] - sim["exceed"])
                with open(OUT, "a") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(json.dumps(row), flush=True)
