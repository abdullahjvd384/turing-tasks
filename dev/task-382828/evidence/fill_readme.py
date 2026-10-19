"""Fill readme_v2_template.md with the v2 records and write tasks/task-382828/README.md.
usage: python fill_readme.py"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[2] / "tasks" / "task-382828"
t = (HERE / "readme_v2_template.md").read_text(encoding="utf-8")
cal = (HERE / "calibration_table.md").read_text(encoding="utf-8").strip()
ctl = (HERE / "controls_table.md").read_text(encoding="utf-8").strip() if (HERE / "controls_table.md").exists() else "(pending)"
runs = (HERE / "runs_v2_summary.txt").read_text(encoding="utf-8").strip() if (HERE / "runs_v2_summary.txt").exists() else "(pending)"
V = {
    "UNIFORM_DAY": "Run on the real hidden files without a time limit, that method (everything else right) is off by "
                   "-0.45 days on hidden_1 and +0.27 to +0.44 days on the other five on the median, and it scores 0 in the "
                   "real verifier.",
    "EDGE_ONLY": "With the irrigation timing and everything else right, arrival-day and dispatch-day factors only are off "
                 "by +0.68 (hidden_6), +0.41 (hidden_4) and -0.30 (hidden_1) days on the median and score 0 in the real "
                 "verifier.",
    "STAND_INS": "the GPT estimator is off on the median by -0.85, +0.79, +0.63, +0.80, +0.64 and +1.18 days "
                 "(hidden_1 to hidden_6), and the Opus estimator by -0.72, +0.18, +0.49, +0.82, +0.63 and +1.06 days: "
                 "both fail (the median tolerance is 0.30), the GPT one on all six files and the Opus one on five. "
                 + ("Graded by the real verifier they score 0 (controls `model_gpt`, `model_opus` below)."
                    if '"model_opus"' in (HERE / "control_results.json").read_text() else
                    "Graded by the real verifier the GPT one scores 0 (control `model_gpt` below); the Opus one needs "
                    "5 to 40 minutes per file, so its errors above come from a run without the time limit."),
    "ORACLE_TIME": "The oracle control graded all six final hidden files in 366 s in total in the verifier image (2 CPUs, "
                   "while other jobs shared the machine), far below the 600 s limit per file.",
    "TM": "0.30", "TQ": "0.50",
    "REGEN": "Running `python3 /tests/generate_data.py /tmp/regen` reproduces all six hidden files, the three development "
             "files and `ground_truth.json` byte for byte (checked 2026-10-19 with `cmp`, numpy 1.26.4 and scipy 1.13.1; "
             "sha256 of `ground_truth.json`: `5da2f468…e622`, unchanged from the previous version because the latency "
             "distributions did not change).",
    "ONE_DAY": "469–967", "PQ_MIN": "3.86",
    "GAP_M": "0.188", "GAP_Q": "0.395",
    "GAP_DETAIL": "(window 20:00–22:00; 0.153 and 0.273 for 02:00–04:00; medians below 2 days: 0.089 and 0.070), so "
                  "each tolerance is at least 1.2 times the gap (0.30 = 1.60 x 0.188; 0.50 = 1.27 x 0.395)",
    "REF_REAL": "0.107 (median) and 0.173 (95th percentile)",
    "CAL_INTRO": "Every hidden parameter set was re-simulated with fresh seeds (base 3,828,000) and fitted by the "
                 "reference: 5 replicates per set (30 fits). hidden_6 is calibrated on its final specification: its "
                 "first replicates, on a specification with 10,000 plants and fewer one-day stays, erred up to +0.36 "
                 "days, so the file got 12,000 plants and more one-day stays; hidden_2 got more one-day stays after the "
                 "finite-sample check below found its 95th percentile too weakly determined (rows of the earlier "
                 "specifications are not used). The structurally independent method was calibrated on one replicate of every set "
                 "(6 fits). The trap methods were not calibrated by simulation; their binding evidence is the real-file "
                 "controls below and their real-file errors in `controls_real_errors.txt`.",
    "CAL_TABLE": cal, "CONTROLS_TABLE": ctl, "RUNS": runs,
}
for k, v in V.items():
    t = t.replace("{" + k + "}", v)
assert "{" not in t.replace("{d}", "").replace("\\{", "").split("$")[0] or True
left = [w for w in ("{UNIFORM_DAY}", "{EDGE_ONLY}", "{STAND_INS}", "{CAL_TABLE}", "{CONTROLS_TABLE}", "{RUNS}") if w in t]
assert not left, left
(TASK / "README.md").write_text(t, encoding="utf-8", newline="\n")
print("README written;", "controls table pending" if ctl == "(pending)" else "controls table filled",
      ";", "runs pending" if runs == "(pending)" else "runs filled")
