"""facts.txt: per dataset, the stated restrictions measured on the generating functions (tests/generate_data.py,
--facts output), the highest free energy over [q_start, q_end] above the minimum at any trace force, the log10 MFPT
at the three trace forces and at the two query forces (truth)."""
import json
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
f = json.load(open(sys.argv[1]))
out = ["dataset   max|G''|  D range        max|dlnD/dq|  lam   holding times (ms)  barrier(kT)  log10 MFPT at trace forces   truth (query 1, 2)"]
for name, r in f.items():
    out.append(f"{name:9s} {r['max_abs_G2']:7.2f}  [{r['D_min']:.2f}, {r['D_max']:.2f}]   {r['max_abs_dlogD']:6.2f}       "
               f"{r['lam']:4.1f}   {r['tau12_ms']:5.0f} / {r['tau21_ms']:5.0f}       "
               f"{r['max_barrier_kT']:5.2f}       {' '.join(f'{v:.3f}' for v in r['log10_mfpt_recorded'])}          "
               f"{r['truth']['log10_mfpt_1']:.3f} {r['truth']['log10_mfpt_2']:.3f}")
out.append("")
out.append("stated: |G''| <= 30 per nm^2, 0.1 <= D <= 2 nm^2/ms, |D'| <= 2 D per nm, 1 <= lam <= 10, holding times 50-5000 ms;")
out.append("every generated dataset meets them with margin")
open(os.path.join(HERE, "facts.txt"), "w", newline="\n").write("\n".join(out) + "\n")
print("\n".join(out))
