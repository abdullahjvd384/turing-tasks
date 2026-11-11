"""Fill the README slots from the evidence files (dev helper). Slots: PREMISE_ROWS, SEET_IN_BAND, SYNTH_PLOTS,
REF_VS_TRUTH, REF_TIMING, VERIFICATION_TEXT (the last from verification_text.md written after the Docker phase)."""
import json
from pathlib import Path

import numpy as np

root = Path(__file__).resolve().parents[2]
task = root / "tasks" / "task-393448"
ev = task / "solution" / "evidence"
dev = Path(__file__).parent
r = (task / "README.md").read_text(encoding="utf-8")

r = r.replace("PREMISE_ROWS", (dev / "readme_premise_rows.txt").read_text(encoding="utf-8").strip())
r = r.replace("SEET_IN_BAND", "11-32 %")

plots = (ev / "synthetic_plots.txt").read_text(encoding="utf-8").splitlines()
i2 = next(i for i, l in enumerate(plots) if l.startswith("2."))
i4 = next(i for i, l in enumerate(plots) if l.startswith("4."))
body = [l for l in plots[i2:i4] if l.strip()]
q = [l for l in plots if l.startswith("  calls between")]
synth = ("Plot 1 (calls per 15 min of the day) shows calling only between about 07:15 and 16:45 with a morning peak; "
         + q[0].strip() + ". Plots 2 and 3:\n\n```\n" + "\n".join(body) + "\n```\n\n"
         "Plot 2 shows the low contact-call modes and one high band in which seet calls and high contact calls are mixed "
         "with the same flat form; plot 3 shows that the calls in the shared band are followed by only a mild average "
         "dip, because most of them are contact calls: the record shows no directly visible seet class.")
r = r.replace("SYNTH_PLOTS", synth)

truth = json.loads((task / "tests" / "data" / "ground_truth.json").read_text())
fits = root / "dev" / "task-393448" / "fits" / "main"
rows = ["**Reference against the truth** on the six hidden files (host fits of `solution/estimate.py`, "
        "`dev/task-393448/fits/main/ref_hidden_k`; the in-image values of the graded runs are under Verification):", "",
        "| file | max abs error A | spectral radius est / true | max abs error f | alarm share est / true |",
        "|---|---|---|---|---|"]
for k in range(1, 7):
    o = json.loads((fits / f"ref_hidden_{k}.output.json").read_text())
    t = truth[f"hidden_{k}"]
    A = np.asarray(o["response_matrix"])
    rho = float(max(abs(np.linalg.eigvals(A))))
    rows.append(f"| hidden_{k} | {np.abs(A - np.asarray(t['response_matrix'])).max():.3f} | {rho:.3f} / "
                f"{t['spectral_radius']:.3f} | {np.abs(np.asarray(o['response_fraction']) - t['response_fraction']).max():.3f} | "
                f"{o['alarm_share']:.4f} / {t['alarm_share']:.4f} |")
r = r.replace("REF_VS_TRUTH", "\n".join(rows))
secs = [json.loads((fits / f"ref_hidden_{k}.json").read_text())["secs"] for k in range(1, 7)]
import re as _re
_osec = _re.search(r"exit 0, ([0-9.]+) s", (ev / "offline_oracle.txt").read_text()).group(1)
r = r.replace("REF_TIMING", f"{min(secs):.0f} to {max(secs):.0f} s per hidden file on this laptop with ten fits at "
              f"once; in the agent image the three development files took {float(_osec):.0f} s together (offline oracle run).")
vt = dev / "verification_filled.md"
if vt.exists():
    r = r.replace("VERIFICATION_TEXT", vt.read_text(encoding="utf-8").strip())
r = r.replace("Kondo, N. and Watanabe, S. (2009).",
              "Cramp, S. and Perrins, C. M. (eds.) (1993). Handbook of the Birds of Europe, the Middle East and North "
              "Africa, Vol. VII. Oxford University Press. Kondo, N. and Watanabe, S. (2009).")
(task / "README.md").write_text(r, encoding="utf-8", newline="\n")
left = [s for s in ("PREMISE_ROWS", "SEET_IN_BAND", "SYNTH_PLOTS", "REF_VS_TRUTH", "REF_TIMING", "VERIFICATION_TEXT") if s in r]
print("remaining slots:", left)
