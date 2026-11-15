"""One-off: README edge result (v2) and edge_stress.txt with the kappa = 0.9 edge."""
import glob
import json
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[2]
p = R / "tasks" / "task-392870" / "README.md"
s = p.read_text(encoding="utf-8")
a = "Results (`edge_stress.txt`, laptop fits): EDGE_RESULT."
assert s.count(a) == 1
s = s.replace(a, """Results (`edge_stress.txt`, laptop fits). edge_2 (no boost, slowest kernel): every correct method stays within
0.42 of every bound. edge_1 at the stated boost bound (`kappa = 0.9`) is the hardest corner, with every restriction
at its limit at once. alt_mmpp stays within 0.67 of every bound. The reference and alt_ar exceed the endogenous bound
on it: 0.076 (1.08 of `TOL_F`) for the reference and 0.074 / 0.081 (1.05 / 1.15) for alt_ar. The cause is the weakly
identified boost: the endogenous fraction rises with `kappa`, and the reference's `kappa` is too low. At `kappa = 1`
the miss was 1.17 / 1.15, and that is why the stated bound is 0.9, above the generated 0.80. `nonews` fails both edge
sets, by 1.6 to 4.1 times. On the hidden files every correct method stays within 0.78 of every bound.""")
p.write_text(s, encoding="utf-8", newline="\n")

tol = dict(A=0.070, rho=0.095, f=0.070, n=0.090)
lines = ["Class-edge attack (edge_specs.py; laptop fits of the dev runner, seed offsets 0 and 1). Absolute errors and the",
         "worst check over its bound (TOL_A 0.070, TOL_RHO 0.095, TOL_F 0.070, TOL_N 0.090). edge_1 at kappa = 0.9 (the",
         "stated bound; seed 9403) is the current specification; the edge_1 rows at kappa = 1.0 (seed 9401) are the first",
         "attack, which led to the stated bound 0.9.",
         "method    set              A entry  rho(A)   endogenous  news    worst / bound   kappa (true / est)"]
dev = R / "dev" / "task-392870"
for m in ("ref", "alt_ar", "alt_mmpp", "nonews"):
    for f in sorted(glob.glob(str(dev / "out_edge" / f"{m}_edge*.json"))):
        r = json.load(open(f)); a_ = r["answer"]; tr = json.load(open(dev / r["data"] / "truth.json"))
        A = np.asarray(a_["branching_matrix"]); At = np.asarray(tr["branching_matrix"])
        e = dict(A=float(np.abs(A - At).max()), rho=float(np.max(np.abs(np.linalg.eigvals(A)))) - tr["spectral_radius"],
                 f=float(np.abs(np.asarray(a_["endogenous_fraction"]) - tr["endogenous_fraction"]).max()),
                 n=float(np.abs(np.asarray(a_["news_fraction"]) - tr["news_fraction"]).max()))
        w = max(e["A"] / tol["A"], abs(e["rho"]) / tol["rho"], e["f"] / tol["f"], e["n"] / tol["n"])
        name = Path(f).name[len(m) + 1:-5].replace("edge09_1", "edge_1 (k .9)").replace("edge_1_", "edge_1 (k 1) ")
        lines.append(f"{m:9s} {name:16s} {e['A']:.4f}   {e['rho']:+.4f}  {e['f']:.4f}      {e['n']:.4f}  {w:.2f}"
                     f"            {tr['news_boost']} / {r['diag'].get('kappa', '-')}")
(R / "tasks" / "task-392870" / "solution" / "evidence" / "edge_stress.txt").write_text("\n".join(lines) + "\n",
                                                                                         encoding="utf-8", newline="\n")
print("\n".join(lines))
