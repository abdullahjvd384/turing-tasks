"""Replicates: regenerate a hidden spec with seed + 1000 r (optionally with spec overrides) and fit methods."""
import json, sys, time, tempfile, importlib.util
from multiprocessing import Pool
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
spec_ = importlib.util.spec_from_file_location("gen", HERE / sys.argv[1]); G = importlib.util.module_from_spec(spec_)
spec_.loader.exec_module(G)
import variants as V

def job(args):
    f, r, methods, over = args
    spec = dict(G.SPECS[f]); spec.update(over)
    truth = G.truth(spec)
    out = []
    with tempfile.TemporaryDirectory(dir=HERE) as td:
        G.write_dataset(Path(td), spec, spec["seed"] + 1000 * r)
        for m in methods:
            t0 = time.time()
            try:
                if m == "independent":
                    import independent
                    med, q = independent.estimate(td, "")
                else:
                    med, q = V.run(td, "", m)
                out.append(dict(file=f, rep=r, method=m, err_median=round(med - truth["median"], 3),
                                err_q95=round(q - truth["q95"], 3), sec=round(time.time() - t0, 1)))
            except Exception as e:
                out.append(dict(file=f, rep=r, method=m, error=repr(e)))
    return out

if __name__ == "__main__":
    files = sys.argv[2].split(","); reps = range(int(sys.argv[3]), int(sys.argv[4])); methods = sys.argv[5].split(",")
    over = json.loads(sys.argv[6]) if len(sys.argv) > 6 else {}
    over = {k: (dict(v) if isinstance(v, dict) else v) for k, v in over.items()}
    with Pool(4) as pool:
        for res in pool.imap_unordered(job, [(f, r, methods, over.get(f, {})) for r in reps for f in files]):
            for o in res:
                print(json.dumps(o), flush=True)
