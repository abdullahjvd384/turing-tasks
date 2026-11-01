"""Control v393492: #393492's reference (unchanged, evidence/v393492.py): one burst probability for every
decision; its trade-level matrix's spectral radius reported as the reflexivity index, its decision matrix B,
its endogenous fractions."""
import argparse, json, os, sys
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v393492
ap = argparse.ArgumentParser(); ap.add_argument("--data-dir", required=True); ap.add_argument("--output", required=True)
a = ap.parse_args()
est = v393492.fit(a.data_dir)
B = np.where(np.asarray(est["B"]) < 1e-4, 0.0, np.asarray(est["B"]))
out = {"decision_matrix": B.round(6).tolist(), "reflexivity_index": round(float(est["rho"]), 6),
       "endogenous_fraction": np.clip(est["f"], 0, 1).round(6).tolist()}
json.dump(out, open(a.output, "w"), indent=1)
json.dump(est, open(a.output[:-5] + ".diag.json", "w"), indent=1)
