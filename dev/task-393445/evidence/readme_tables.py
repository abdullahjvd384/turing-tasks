"""README tables from the verifier's diagnostics.json: the reference against the truth (one determinism run) and the
correct alternatives' worst errors and largest distance from the reference. usage: python readme_tables.py [RUN_DIR]"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393445"
FINAL = HERE / "logs" / "final"
run = Path(sys.argv[1]) if len(sys.argv) > 1 else FINAL / "det_1"
gt = json.loads((TASK / "tests" / "data" / "ground_truth.json").read_text(encoding="utf-8"))


def load(p):
    d = json.loads((p / "diagnostics.json").read_text(encoding="utf-8"))
    out = {}
    for ds, r in d.items():
        o = r["output"]
        A = np.array([[float(x) for x in row] for row in o["response_matrix"]])
        out[ds] = (A, float(o["salience_variance"]), float(o["latency_exponent"]), r["abs_error"])
    return out


ref = load(run)
print("| Hidden set | calls | Var: estimate / truth | beta: estimate / truth | spectral radius: estimate / truth | largest matrix error |")
print("|---|---|---|---|---|---|")
for ds in sorted(ref):
    A, V, B, e = ref[ds]
    t = gt[ds]
    rho = float(max(abs(np.linalg.eigvals(A))))
    print(f"| {ds} | {t['n_calls']:,} | {V:.2f} / {t['salience_variance']:.2f} | {B:.2f} / {t['latency_exponent']:.2f} | "
          f"{rho:.3f} / {t['spectral_radius']:.3f} | {e['response_matrix_max']:.3f} |")
w = {k: max(ref[ds][3][k] for ds in ref) for k in ref["hidden_1"][3]}
print("\nreference worst:", {k: round(v, 4) for k, v in w.items()})
for alt in ("independent", "exact_variant"):
    p = FINAL / "controls" / alt
    if not (p / "diagnostics.json").exists():
        print(alt, "missing"); continue
    a = load(p)
    w = {k: max(a[ds][3][k] for ds in a) for k in a["hidden_1"][3]}
    dist = {"A": max(float(np.abs(a[ds][0] - ref[ds][0]).max()) for ds in a),
            "rho": max(abs(float(max(abs(np.linalg.eigvals(a[ds][0])))) - float(max(abs(np.linalg.eigvals(ref[ds][0]))))) for ds in a),
            "V_rel": max(abs(a[ds][1] - ref[ds][1]) / ref[ds][1] for ds in a),
            "beta": max(abs(a[ds][2] - ref[ds][2]) for ds in a)}
    print(alt, "worst:", {k: round(v, 4) for k, v in w.items()}, "| distance from the reference:", {k: round(v, 4) for k, v in dist.items()})
