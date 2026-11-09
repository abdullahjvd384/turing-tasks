"""Conditioning of the spectral radius of every shipped spec (tests/generate_data.py SPECS): gap to the second
eigenvalue, eigenvalue condition number |u| |v| / |u.v| (left / right Perron vectors), and the error of a constant
answer (0.15 everywhere) on the matrix and the spectral radius.
usage: python spec_check.py <task_dir> > spec_check.txt"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(sys.argv[1], "tests"))
import generate_data as gd  # noqa: E402

for name, spec in gd.SPECS.items():
    A = np.array(spec["A"]); w, V = np.linalg.eig(A); o = np.argsort(-np.abs(w)); w = w[o]; V = V[:, o]
    wl, U = np.linalg.eig(A.T); U = U[:, np.argsort(-np.abs(wl))]
    v = np.real(V[:, 0]); u = np.real(U[:, 0])
    kappa = np.linalg.norm(u) * np.linalg.norm(v) / abs(u @ v)
    rho = abs(w[0])
    print(f"{name:17s} rho {rho:.3f}  gap {rho - abs(w[1]):.3f}  kappa {kappa:.2f}  max entry {A.max():.2f}  "
          f"constant answer: max entry error {np.abs(A - 0.15).max():.2f}, radius error {abs(rho - 0.45):.3f}")
