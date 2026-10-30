"""Build tasks/task-392739/solution/estimate.py from proto/sem_s2.py (full model only, modes stripped)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = (HERE / "sem_s2.py").read_text(encoding="utf-8")
body = s[s.index("D = 3\n"):s.index("def fit(")]
R = [
    ("def dfac(l, k, t, lab, logpsi, se, lamG, logPhiG, NG, only_exo):", "def dfac(l, k, t, lab, logpsi, se, lamG, logPhiG, NG):"),
    ("        if u > 0.0 and m != k and ((lab[m] == 0) if only_exo else (lab[m] != 1)):\n", "        if u > 0.0 and m != k and lab[m] != 1:\n"),
    ("def psi_stats(t, lab, isdist, lamG, logPhiG, se, NG, only_exo):", "def psi_stats(t, lab, isdist, lamG, logPhiG, se, NG):"),
    ("            if u > 0.0 and ((lab[m] == 0) if only_exo else (lab[m] != 1)):\n", "            if u > 0.0 and lab[m] != 1:\n"),
    ("pchild, logpsi, se, logPhiC, logPhiG, lamG, NG, use_sil, dyn, allow_fol, only_exo):", "pchild, logpsi, se, logPhiC, logPhiG, lamG, NG):"),
    ("            if dyn and nfol[l0] == 0:", "            if nfol[l0] == 0:"),
    ("        Pk = np.exp(logPhiC[k]) if use_sil else 1.0\n", "        Pk = np.exp(logPhiC[k])\n"),
    ("            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * (1.0 if only_exo else Pk)\n", "            v = A[i, j] * gdens(lag[pp], cpar[j], gpar[j]) * Pk\n"),
    ("            if allow_fol and lag[pp] <= W", "            if lag[pp] <= W"),
    ("                if dyn and nfol[l] == 0:", "                if nfol[l] == 0:"),
    ("dfac(l, k, t, lab, logpsi, se, lamG, logPhiG, NG, only_exo), 50.0)", "dfac(l, k, t, lab, logpsi, se, lamG, logPhiG, NG), 50.0)"),
    ("            if dyn and nfol[l1] == 1:", "            if nfol[l1] == 1:"),
    ("                    lp += psi_log_at(u, logpsi, se)", "                    lp += logpsi[sbin(u, se)]"),
    ("C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9\n", "C_LO, C_HI, G_LO, G_HI = 2.0, 20.0, 0.4, 0.9\nSWEEPS = 300\n"),
]
for a, b in R:
    assert a in body, a
    body = body.replace(a, b)
i0 = body.index("@njit(cache=False)\ndef psi_log_at"); i1 = body.index("def pava_nondec")
body = body[:i0] + body[i1:]
for bad in ("mode", "only_exo", "use_sil", "allow_fol", "dyn"):
    assert bad not in body, bad
parts = [(HERE / "est_header.txt").read_text(encoding="utf-8"), body, (HERE / "est_fit.txt").read_text(encoding="utf-8")]
out = HERE.parents[2] / "tasks" / "task-392739" / "solution" / "estimate.py"
out.write_text("".join(parts), encoding="utf-8", newline="\n")
print("wrote", out)
