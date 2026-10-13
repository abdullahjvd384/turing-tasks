"""Selection against BIC-weighted averaging over the reference's fitted structures, on fresh
replicates of the hidden parameter sets (seeds 9,700,000 + ...; not the calibration seeds).
Usage: python dev_bma.py OUT.jsonl REP_FROM REP_TO [spec ...]
"""
import importlib.util
import json
import math
import multiprocessing as mp
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "dev/task-381775/provenance"))
import generate_data as GD  # noqa: E402


def job(a):
    name, rep = a
    spec = importlib.util.spec_from_file_location("oracle_core", ROOT / "tasks/task-381775/solution/estimate.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    y, s = GD.simulate(GD.SPECS[name], 9_700_000 + 1000 * list(GD.SPECS).index(name) + rep)
    est, rec = m.estimate(y, s)
    b0 = min(rec["searched"].values())
    w = {k: math.exp(-0.5 * (v - b0)) for k, v in rec["searched"].items()}
    bma = sum(w[k] * rec["means"][k] for k in w) / sum(w.values())
    tr = GD.truth(GD.SPECS[name])["mean_effect"]
    return dict(spec=name, rep=rep, sel=est - tr, bma=bma - tr, C=rec["C"], R=rec["R"],
                top={k: round(v - b0, 1) for k, v in sorted(rec["searched"].items(), key=lambda z: z[1])[:3]},
                means={k: round(rec["means"][k] - tr, 3) for k in sorted(rec["searched"], key=rec["searched"].get)[:3]},
                secs=rec["seconds"])


if __name__ == "__main__":
    out, r0, r1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    specs = sys.argv[4:] or [k for k in GD.SPECS if k.startswith("hidden_")]
    with mp.Pool(2) as pool, open(out, "a", encoding="utf-8", newline="\n") as fh:
        for r in pool.imap_unordered(job, [(s, i) for i in range(r0, r1) for s in specs]):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print("%s %2d sel %+.3f bma %+.3f (C=%d R=%d) dBIC %s errs %s %.0fs" % (
                r["spec"], r["rep"], r["sel"], r["bma"], r["C"], r["R"], r["top"], r["means"], r["secs"]), flush=True)
