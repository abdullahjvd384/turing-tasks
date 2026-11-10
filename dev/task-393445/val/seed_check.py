"""Diagnostic: chain (Monte Carlo) noise of the reference's beta on one file: rerun with another seed.
usage: python seed_check.py FOLDER SEED   (prints beta, V, sweeps)"""
import os
import sys
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393445" / "solution"))
import estimate as e  # noqa: E402

f = e.run(sys.argv[1], seed=int(sys.argv[2]))
print(Path(sys.argv[1]).name, "seed", sys.argv[2], "beta %.3f V %.3f sweeps %d sec %.0f" % (f["beta"], f["V"], f["sweeps"], f["seconds"]), flush=True)
