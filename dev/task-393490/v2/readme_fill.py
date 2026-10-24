"""Fill the README markers that are known before the final verifier runs (task 393490 v2)."""
from pathlib import Path

R = Path(__file__).resolve().parents[3] / "tasks" / "task-393490" / "README.md"
s = R.read_text(encoding="utf-8")
rep = {
    "TOLAB": "0.30", "TOLBA": "0.21",
    "«RICH»": "2.0e-3", "«G2MAX»": "5.91", "«CONF»": "6.7", "«DRANGE»": "3.50-16.20", "«DLMAX»": "0.17",
}
for k, v in rep.items():
    s = s.replace(k, v)

# no profile-likelihood scan in this version (author's decision): drop its marker and evidence bullet
s = s.replace("«PROFILE»\n\n", "")
s = s.replace("- the profile-likelihood scan (`profile_scan.jsonl`, `profile_table.txt`);\n", "")

i = s.index("**Calibration and tolerance rule.**")
j = s.index("«TOLTABLE»")
s = s[:i] + r'''**Calibration and tolerance rule.** The reference was fitted to each shipped hidden file with its own stopping rule,
once continued by 400 further L-BFGS iterations (hidden_4: the path profiles have weakly determined directions along
which the optimiser keeps creeping, moving the answer by up to 0.06), on a fresh replicate (seed + 1000) of hidden_1
and hidden_3, and the structurally independent comparator on every shipped file (`calibration_runs.jsonl`,
`calibration_table.txt`). The tolerance for each time is the smallest multiple of 0.01 that is at least 1.5 × the worst
error of all these correct fits; the factor 1.5 covers the spread between stopping points of the optimiser.

''' + s[j:]
s = s.replace("«TOLTABLE»", r'''| Time | worst error of the correct fits | 1.5 × worst | tolerance |
|---|---|---|---|
| `tau_ab_ms` | 0.1999 (reference, hidden_1) | 0.2998 | 0.30 |
| `tau_ba_ms` | 0.1365 (reference, hidden_5) | 0.2047 | 0.21 |

Both correct estimators agree on the hardest file: on hidden_1 the reference misses `tau_ab_ms` by -0.200 and the
comparator by -0.185, so the miss belongs to that data set, not to a method.''')
R.write_text(s, encoding="utf-8", newline="\n")
print("remaining markers:", [m for m in ("«TIMING»", "«REGEN»", "«CONTROLS»", "TOLAB", "«") if m in s])
