"""Fill the v2 README placeholders from the evidence files (dev only). Run after every result is in."""
import glob
import json
import math
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-393492"
KEYS = ("q12", "q21", "q23", "q32")
tol = json.load(open(HERE / "tolerances.json"))
TQ, T23 = tol["TOL_Q"], tol["TOL_Q23"]

readme = TASK / "README.md"
s = readme.read_text(encoding="utf-8")
s = s.replace("TOLQ23", f"{T23:.2f}").replace("TOLQ", f"{TQ:.2f}")

# calibration table
cal = (HERE / "calibration_table.txt").read_text(encoding="utf-8").splitlines()
rows = [l.split("|") for l in cal[3:7]]
n_fits = cal[0].split()[1]
table = "| Intensity | worst error of the correct estimators | 1.25 × worst | identifiability need | tolerance |\n|---|---|---|---|---|\n"
table += "\n".join(f"| `{r[0].strip()}` | {float(r[1]):.4f} | {float(r[2]):.4f} | {float(r[3]):.4f} | "
                   f"{T23 if r[0].strip() == 'q23' else TQ:.2f} |" for r in rows)
need = {r[0].strip(): (float(r[2]), float(r[3])) for r in rows}
binding = [k for k in KEYS if need[k][1] >= need[k][0]]
worst = max(float(r[1]) for r in rows)
cal_text = (f"Each hidden parameter set was re-simulated with fresh seeds (seed + 1000 r, with new factors, paths, visits "
            f"and assessments drawn exactly as in the hidden files) and fitted by both correct estimators: the reference "
            f"on r = 1 and 2 and on the shipped file (r = 0), the structurally independent comparator on r = 0 "
            f"({n_fits} fits; `calibration_runs.jsonl`, `calibration_table.txt`). **Tolerance rule:** for each intensity, "
            f"the tolerance is the smallest multiple of 0.01 that is at least the larger of (a) 1.25 × the worst error of "
            f"the two correct estimators over all {n_fits} fits and (b) the identifiability requirement on the shipped "
            f"files, $ \\max_{{\\mathrm{{file}}}} (|\\ln(\\hat q / q)| + \\sqrt{{6}}\\, \\mathrm{{se}}) $ (observed information of "
            f"the reference; the quadratic profile is 3.0 units below its maximum at $ \\sqrt{{6}}\\, \\mathrm{{se}} $); "
            f"$ q_{{12}} $, $ q_{{21}} $, $ q_{{32}} $ share the largest of their three values.\n\n" + table +
            f"\n\nThe identifiability term binds for {', '.join('`' + k + '`' for k in binding)}. Both correct estimators "
            f"stay within the tolerances on every fit (worst error {worst:.3f}).")
s = s.replace("CAL_TEXT", cal_text)

# profile text
prof = [json.loads(l) for l in open(HERE / "profile_scan.jsonl")]
pt = (HERE / "profile_table.txt").read_text(encoding="utf-8").splitlines()[1:]
pred = []
for l in pt:
    a = l.split("|")
    near, far = (float(x) for x in a[3].split("/"))
    refit = a[4].strip()
    pred.append((a[0].strip(), near, far, None if refit == "-" else float(refit)))
refits = sorted([p for p in pred if p[3] is not None], key=lambda p: p[3])
others = [p for p in pred if p[3] is None]
maxdev = max(abs(p[3] - p[1]) for p in refits)
prof_text = (f"**Profile-likelihood evidence on every shipped hidden file**: for each intensity, the reference was "
             f"refitted with $ \\ln q $ held at the tolerance boundary nearer its estimate ($ \\ln q_{{\\mathrm{{true}}}} "
             f"\\pm {TQ:.2f} $, or $ \\pm {T23:.2f} $ for $ q_{{23}} $), every other parameter (the factor distribution "
             f"and all pieces of $ g $ included) maximised. The {len(refits)} near-side boundaries with the smallest "
             f"predicted margins were refitted: the drop from the maximum is "
             + ", ".join(f"{p[3]:.2f} ({p[0].split()[0]} $ q_{{{p[0].split()[1][1:]}}} $)" for p in refits)
             + f". Each is within {maxdev:.2f} of the observed-information prediction; the other {len(others)} near-side "
             f"points are predicted at {min(p[1] for p in others):.1f} or more and every far-side point at "
             f"{min(p[2] for p in pred):.1f} or more (`profile_table.txt`). Both boundaries are therefore at least 3.0 "
             f"log-likelihood units below the maximum (the reviewers' 2-df 95 % threshold) for every file and intensity "
             f"(`profile_scan.jsonl`, `se_scan.jsonl`). The likelihood includes the reference's weak smoothness prior "
             f"on $ \\ln g $.")
s = s.replace("PROFILE_TEXT", prof_text)
readme.write_text(s, encoding="utf-8", newline="\n")
print("filled CAL_TEXT, PROFILE_TEXT, TOLQ")
