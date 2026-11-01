"""Control: #393492's reference (unchanged), reporting its B, rho of its trade-level matrix, f."""
import json, sys, os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import v393492
data, out = sys.argv[1], sys.argv[2]
est = v393492.fit(data)
res = {"decision_matrix": est["B"], "reflexivity_index": est["rho"], "endogenous_fraction": est["f"], "diag": est}
json.dump(res, open(out, "w"), indent=1)
