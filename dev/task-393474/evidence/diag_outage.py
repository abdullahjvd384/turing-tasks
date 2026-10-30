"""Diagnostic (2026-10-27, Task Data Validation AR, Scientific validity 'Baselines'): which change made the draft hidden_5
(c = 12 s, gamma = 0.7, 13 % outage time) biased for the reference? Re-simulate the current hidden_5 spec with the draft's
kernel only, the draft's outage share only, and both, and fit both correct estimators (oracle, mmpp) on one fresh realisation
of each. usage: python diag_outage.py <task_dir> <out.jsonl> [n_procs]"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

sys.argv = [sys.argv[0], sys.argv[1]] + sys.argv[2:]
OUT = Path(sys.argv[2]); NPROC = int(sys.argv[3]) if len(sys.argv) > 3 else 3
import calibrate as CB  # noqa: E402  (reads sys.argv[1] = task dir)

base = dict(CB.G.SPECS["hidden/dataset_5"])
CB.G.SPECS["diag/kernel_only"] = dict(base, c=12, g=.7)
CB.G.SPECS["diag/outage_only"] = dict(base, outage_frac=.13)
CB.G.SPECS["diag/draft_both"] = dict(base, c=12, g=.7, outage_frac=.13)
jobs = [(name, 0, m) for name in ("diag/draft_both", "diag/outage_only", "diag/kernel_only") for m in ("oracle", "mmpp")]
if __name__ == "__main__":
    with Pool(NPROC) as pool, open(OUT, "a", encoding="utf-8") as fh:
        for row in pool.imap_unordered(CB.one, jobs):
            fh.write(json.dumps(row) + "\n"); fh.flush()
            print(f"{row['spec']:18s} {row['method']:7s} maxA {row['maxA']:.3f} rho {row['rho']:+.3f} maxf {row['maxf']:.3f} {row['seconds']}s", flush=True)
