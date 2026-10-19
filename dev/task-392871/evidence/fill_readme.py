"""Fill readme_v2_template.md with the v2 records and write tasks/task-392871/README.md.
usage: python fill_readme.py   (values marked PENDING are filled once their runs finish)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-392871"
t = (HERE / "readme_v2_template.md").read_text(encoding="utf-8")
cal = (HERE / "calibration_table.md").read_text(encoding="utf-8").strip()
ctl = (HERE / "controls_table.md").read_text(encoding="utf-8").strip() if (HERE / "controls_table.md").exists() else "(pending)"
runs = (HERE / "runs_v2_summary.txt").read_text(encoding="utf-8").strip() if (HERE / "runs_v2_summary.txt").exists() else "(pending)"
res = json.loads((HERE / "control_results.json").read_text()) if (HERE / "control_results.json").exists() else {}
V = {
    "UNIFORM_DAY": "Run on the real hidden files without a time limit, that method (everything else right) is off by "
                   "-0.47 days on hidden_1 and +0.33 to +0.43 days on the other five on the median, outside the "
                   "tolerance on all six, and it scores 0 in the real verifier.",
    "EDGE_ONLY": "With the fluid-service timing and everything else right, check-in-day and check-out-day factors only "
                 "are off by +0.64 (hidden_6), +0.46 (hidden_4) and -0.32 (hidden_1) days on the median and score 0 in "
                 "the real verifier.",
    "STAND_INS": "the GPT estimator is off on the median by -0.74, +1.27, +0.57, +0.82, +0.67 and +1.02 days "
                 "(hidden_1 to hidden_6), and the Opus estimator by -0.75, +0.21, +0.55, +0.86, +0.65 and +0.99 days: "
                 "both fail (the median tolerance is 0.30), the GPT one on all six files and the Opus one on five. "
                 + ("Graded by the real verifier both score 0 (controls `model_gpt`, `model_opus` below)."
                    if "model_opus" in res and "model_gpt" in res else
                    "Graded by the real verifier the GPT one scores 0 (control `model_gpt` below)."),
    "ORACLE_TIME": "The oracle control graded all six final hidden files in 553 s in total in the verifier image (2 CPUs, "
                   "while five other verifier jobs shared the machine), far below the 600 s limit per file.",
    "TM": "0.30", "TQ": "0.50",
    "REGEN": "Running `python3 /tests/generate_data.py /tmp/regen` reproduces all six hidden files, the three development "
             "files and `ground_truth.json` byte for byte (checked 2026-10-19 with `cmp`, numpy 1.26.4 and scipy 1.13.1; "
             "sha256 of `ground_truth.json`: `8dce1529…356c`, unchanged from the previous version because the latency "
             "distributions did not change).",
    "ONE_DAY": "260–1725", "PQ_MIN": "4.14",
    "GAP_M": "0.188", "GAP_Q": "0.395",
    "GAP_DETAIL": "(window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00; medians below 2 days: 0.089 and 0.070), so "
                  "each tolerance is at least 1.2 times the gap (0.30 = 1.60 x 0.188; 0.50 = 1.27 x 0.395)",
    "REF_REAL": "0.098 (median) and 0.175 (95th percentile)",
    "CAL_INTRO": "Every hidden parameter set was re-simulated with fresh seeds (base 9,000,000) and fitted by the "
                 "reference: 5 replicates per set (30 fits). hidden_3 is calibrated on its final specification (12,000 "
                 "vehicles, more one-day stays), adopted after the finite-sample check above found its median and 95th "
                 "percentile too weakly determined at 10,000 vehicles (rows of the earlier specification are not used). "
                 "The structurally independent method was calibrated on one replicate of every set. The trap methods "
                 "were not calibrated by simulation; their binding evidence is the real-file controls below and their "
                 "real-file errors in `controls_real_errors.txt`.",
    "CAL_TABLE": cal, "CONTROLS_TABLE": ctl, "RUNS": runs,
}
for k, v in V.items():
    t = t.replace("{" + k + "}", v)
left = [w for w in ("{UNIFORM_DAY}", "{EDGE_ONLY}", "{STAND_INS}", "{CAL_TABLE}", "{CONTROLS_TABLE}", "{RUNS}", "{PQ_MIN}") if w in t]
assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")
pending = [w for w in ("PENDING", "(pending)") if w in t]
print("README written;", "pending: " + ", ".join(sorted({l.split()[0] for l in t.split() if "PENDING" in l})) if pending else "complete")
