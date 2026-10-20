"""Fill readme_v2_template.md with the v6 records and write tasks/task-382838/README.md.
usage: python fill_readme.py   (values marked PENDING are filled once their runs finish)"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-382838"
t = (HERE / "readme_v2_template.md").read_text(encoding="utf-8")
cal = (HERE / "calibration_table.md").read_text(encoding="utf-8").strip()
ctl = (HERE / "controls_table.md").read_text(encoding="utf-8").strip() if (HERE / "controls_table.md").exists() else "(pending)"
runs = (HERE / "runs_v6_summary.txt").read_text(encoding="utf-8").strip() if (HERE / "runs_v6_summary.txt").exists() else "(pending)"
res = json.loads((HERE / "control_results.json").read_text()) if (HERE / "control_results.json").exists() else {}
V = {
    "UNIFORM_DAY": ("Ignoring the washdown hours (contamination spread uniformly over the day, everything else as "
                    "the reference) fails the median on all six hidden files in the real verifier (control "
                    "`uniform_day`); on the four files probed without a time limit its median errors are "
                    "−0.36, +0.36, +0.45 and +0.43 days."),
    "EDGE_ONLY": ("Fitting only an intake-day and a dispatch-day factor (the earlier class), with the washdown "
                  "timing right, misses the median of hidden_6 by 0.36 days and scores 0 (control `edge_only`); on "
                  "its own this layer is the smallest of the seven; with no position profile at all (control `flat_risk`) four checks fail."),
    "STAND_INS": ("the GPT-6 estimator misses the median on every one of the six files, by 0.49 to 0.99 days "
                  "(−0.99, +0.73, +0.49, −0.68, +0.70, +0.61; `controls_real_errors.txt`), against a tolerance of 0.30. "
                  + ("Graded by the real verifier both stand-ins score 0 (controls `model_gpt`, `model_opus` below; "
                     f"the Opus one fails {res['model_opus']['n_failed']} of {res['model_opus']['n_failed'] + res['model_opus']['n_passed']} checks)."
                     if "model_opus" in res and res["model_opus"]["reward"] == "0" else
                     "STAND_INS_PENDING")),
    "ORACLE_TIME": ("On the six hidden files the reference takes 87–183 s per file on a 4-core laptop shared with other "
                    "jobs (`controls_real_errors.txt`), well inside the 600 s limit per run; the real verifier image "
                    "graded it at reward 1 (control `oracle`)."),
    "COND_AIC": ("Graded by the real verifier, that control (`cond_aic`) scores 0: it fails the 95th percentile of "
                 "hidden_1, whose estimate is 1.43 days low (11.83 against 13.26 days; `controls_real_errors.txt`), "
                 "almost three times the tolerance."),
    "TM": "0.30", "TQ": "0.50",
    "REGEN": ("Regenerating every file from `tests/generate_data.py` (numpy 1.26.4, scipy 1.13.1) reproduces the "
              "twelve hidden files, the six development files and `ground_truth.json` byte for byte (`runs.txt`)."),
    "ONE_DAY": "671–1815", "ROUTE_MIN": "706", "PQ_MIN": "3.70",
    "GAP_M": "0.188", "GAP_Q": "0.395",
    "GAP_DETAIL": "(window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00; medians below 2 days: 0.089 and 0.070), so "
                  "each tolerance is at least 1.2 times the gap (0.30 = 1.60 x 0.188; 0.50 = 1.27 x 0.395)",
    "REF_REAL": "0.089 (median) and 0.126 (95th percentile)",
    "CAL_INTRO": "Every hidden parameter set was re-simulated with fresh seeds and fitted by the reference: 5 "
                 "replicates per set (30 fits). The structurally independent method was calibrated on one replicate "
                 "of every set. The trap methods were not calibrated by simulation; their binding evidence is the "
                 "real-file controls below and their real-file errors in `controls_real_errors.txt`.",
    "CAL_TABLE": cal, "CONTROLS_TABLE": ctl, "RUNS": runs,
}
for k, v in V.items():
    t = t.replace("{" + k + "}", v)
left = [w for w in ("{UNIFORM_DAY}", "{EDGE_ONLY}", "{STAND_INS}", "{CAL_TABLE}", "{CONTROLS_TABLE}", "{RUNS}", "{PQ_MIN}",
                    "{ROUTE_MIN}") if w in t]
assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")
pend = sorted({w for w in t.replace(".", " ").replace(",", " ").split() if "PENDING" in w})
print("README written;", ("pending: " + ", ".join(pend)) if pend or "(pending)" in t else "complete")
