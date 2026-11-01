"""Fill README.md placeholders: --draft inserts readme_verification.txt and the fixed numbers; --controls fills the
reward / failed-check cells from control_results.json (and the oracle row from the five determinism runs).
usage: python fill_readme.py --draft | --controls"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
README = HERE.parents[2] / "tasks" / "task-404444" / "README.md"
s = README.read_text(encoding="utf-8")
if "--draft" in sys.argv:
    rep = {
        "@V393534@": "by 0.056 to 0.156 on the worst matrix entry of every hidden file (spectral radius +0.034 to "
                     "+0.143; 1.8 to 5.7 times the tolerance)",
        "@NOLEVEL@": "0.12 to 0.22 (4.5 to 8.3 times)",
        "@PLUGIN@": "Gaussian widths 30, 45 and 60 minutes each pass 2 of the 6 hidden files and miss the other 4 by up "
                    "to 3.1 times the tolerance",
        "@SMOOTHER@": "0.23 to 0.35 at both widths tried (6 and 30 minutes)",
        "@NOCOC@": "0.09 to 0.30 on the matrix and 0.15 to 0.35 on the fractions (6 to 13 times)",
        "@RUNTIME@": "127 to 184 s per file on this laptop with four fits at once, @IMGTIME@ in the verifier image "
                     "(limit 600 s). `solution/solve.sh` installs it and runs it on the development data.",
        "@VERIFICATION@": (HERE / "readme_verification.txt").read_text(encoding="utf-8").rstrip("\n"),
    }
else:
    res = json.load(open(HERE / "control_results.json"))
    rep = {}
    for name, r in res.items():
        total = r["n_passed"] + r["n_failed"]
        rep[f"@R:{name}@"] = str(r["reward"])
        rep[f"@F:{name}@"] = f"{r['n_failed']} of {total}"
for a, b in rep.items():
    s = s.replace(a, b)
README.write_text(s, encoding="utf-8", newline="\n")
left = sorted({w for w in s.split("@") if w and (w.startswith("R:") or w.startswith("F:") or w.isupper())})
print("placeholders left:", left)
