import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import variants as V

ROOT = Path(sys.argv[1]); names = sys.argv[2].split(","); files = sys.argv[3].split(",")
gt = json.loads((ROOT / "hidden" / "ground_truth.json").read_text())

def job(args):
    f, n = args
    t0 = time.time()
    try:
        med, q = V.run(ROOT / "hidden" / f, "hidden_", n)
        return f, n, med - gt[f]["median"], q - gt[f]["q95"], time.time() - t0
    except Exception as e:
        return f, n, float("nan"), float("nan"), repr(e)

if __name__ == "__main__":
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 4) as pool:
        for f, n, em, eq, t in pool.imap_unordered(job, [(f, n) for n in names for f in files]):
            print(json.dumps({"file": f, "method": n, "err_median": round(em, 3), "err_q95": round(eq, 3),
                              "sec": t if isinstance(t, str) else round(t, 1)}), flush=True)
