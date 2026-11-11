"""Errors of every finished fit in cal/out against its truth; worst errors of the correct methods (ref, alt_a, alt_b)."""
import glob, json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
rows = []
for f in sorted(glob.glob(os.path.join(HERE, "cal", "out", "*.json"))):
    b = os.path.basename(f)[:-5]
    if b.endswith(".diag") or b.endswith(".noinherit") or b.startswith("fact_"):
        continue
    for m in ("smoother_s15", "smoother_s3", "alt_a", "alt_b", "v393492", "notimeout", "nolevel", "none", "const", "react", "ref"):
        if b.startswith(m + "_"):
            ds = b[len(m) + 1:]; break
    tr = json.load(open(os.path.join(HERE, "cal", "data", ds, "truth.json")))
    e = json.load(open(f))
    A = np.array(e["branching_matrix"]); rho = float(max(abs(np.linalg.eigvals(A))))
    eA = float(np.abs(A - np.array(tr["branching_matrix"])).max()); er = rho - tr["spectral_radius"]
    ef = float(np.abs(np.array(e["endogenous_fraction"]) - tr["endogenous_fraction"]).max())
    eR = float(np.abs(np.array(e["released_fraction"]) - tr["released_fraction"]).max())
    rows.append((m, ds, eA, er, ef, eR))
sel = sys.argv[1:] or None
for r in rows:
    if sel is None or r[0] in sel:
        print(f"{r[0]:13s} {r[1]:14s} A {r[2]:.4f}  rho {r[3]:+.4f}  f {r[4]:.4f}  r {r[5]:.4f}")
cor = [r for r in rows if r[0] in ("ref", "alt_a", "alt_b") and not r[1].startswith("edge")]
if cor:
    w = [max(cor, key=lambda r: abs(r[k])) for k in (2, 3, 4, 5)]
    print(f"correct fits: {len(cor)}; worst A {w[0][2]:.4f} ({w[0][0]} {w[0][1]}), rho {abs(w[1][3]):.4f} ({w[1][0]} {w[1][1]}), "
          f"f {w[2][4]:.4f} ({w[2][0]} {w[2][1]}), r {w[3][5]:.4f} ({w[3][0]} {w[3][1]})")
