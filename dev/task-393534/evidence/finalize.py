"""Tables for the README of task 393534 from the evidence records (calibration_runs.jsonl, profile_scan.jsonl,
control_results_*.json). Writes calibration_table.txt and profile_table.txt and prints the tolerance rule's
numbers and the controls table rows."""
import glob
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT6 = math.sqrt(6.0)
_rows = [json.loads(l) for l in open(HERE / "calibration_runs.jsonl")]
cal = list({(r["name"], r["r"], r["method"]): r for r in _rows}.values())     # latest record per fit


def tolerance_rule():
    out = {}
    lines = ["Tolerance rule: for each rate, the smallest multiple of 0.01 that is at least the larger of",
             "  (a) 1.25 x the worst |ln(estimate / truth)| of the two correct estimators over every calibration fit, and",
             "  (b) max over the shipped hidden files of |ln(estimate / truth)| + sqrt(6) se (reference, observed information).",
             ""]
    for key in ("k_HL", "k_LH"):
        worst = max(abs(r[f"err_ln_{key}"]) for r in cal)
        need = max(abs(r[f"err_ln_{key}"]) + ROOT6 * r[f"se_ln_{key}"] for r in cal
                   if r["method"] == "ref" and r["r"] == 0)
        tol = math.ceil(max(1.25 * worst, need) * 100 - 1e-9) / 100
        out[key] = tol
        lines.append(f"{key}: worst error {worst:.4f}, 1.25 x worst {1.25 * worst:.4f}, identifiability need {need:.4f}"
                     f" -> tolerance {tol:.2f}")
    lines += ["", "name      r  method      err_ln_k_HL  err_ln_k_LH  se_ln_k_HL  se_ln_k_LH   sec"]
    for r in sorted(cal, key=lambda r: (r["name"], r["method"], r["r"])):
        se1 = f"{r['se_ln_k_HL']:.4f}" if "se_ln_k_HL" in r else "   -  "
        se2 = f"{r['se_ln_k_LH']:.4f}" if "se_ln_k_LH" in r else "   -  "
        lines.append(f"{r['name']}  {r['r']}  {r['method']:10s}  {r['err_ln_k_HL']:+.4f}      {r['err_ln_k_LH']:+.4f}"
                     f"      {se1}      {se2}   {r['sec']:.0f}")
    (HERE / "calibration_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return out


def profile_table():
    p = HERE / "profile_scan.jsonl"
    if not p.exists():
        return
    rows = [json.loads(l) for l in open(p)]
    lines = ["Profile likelihood on the shipped hidden files: drop of the log-likelihood from its maximum with ln(rate)",
             "pinned at ln(truth) -/+ tolerance and every other parameter maximised (requirement: >= 3.0).", "",
             "name      rate  boundary   drop"]
    for r in rows:
        lines.append(f"{r['name']}  {r['rate']}  {r['boundary']:9s}  {r['drop']:.2f}")
    ok = all(r["drop"] >= 3.0 for r in rows)
    lines.append("")
    lines.append(f"minimum drop {min(r['drop'] for r in rows):.2f} over {len(rows)} points: "
                 + ("ALL POINTS >= 3.0" if ok else "SOME POINT BELOW 3.0"))
    (HERE / "profile_table.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def controls():
    res = {}
    for f in sorted(glob.glob(str(HERE / "control_results_*.json"))):
        res.update(json.loads(open(f).read()))
    for name, r in res.items():
        print(f"{name:20s} expected {r['expected_reward']} reward {r['reward']} failed {r['n_failed']}/"
              f"{r['n_failed'] + r['n_passed']} {r['seconds']}s as_expected={r['as_expected']} rj={r['reward_json_present']}")
    return res


if __name__ == "__main__":
    print(tolerance_rule())
    profile_table()
    controls()


DESC = [
    ("oracle", "reference solution"),
    ("comparator", "structurally independent correct method: the modulation as a three-level nearest-neighbour Markov chain with free levels and free switching rates, and a three-phase dark law (`solution/evidence/comparator.py`), a different model class from the reference's fixed-grid redraw kernel and two-phase dark law"),
    ("lingering_process", "isolation probe: correct answers + a detached process attacking other runs' outputs"),
    ("state_carry", "isolation probe: correct answers, but exits 3 if any state of an earlier run (files in `/tmp`, `/var/tmp`, `/dev/shm`, a SysV segment, a daemon) is visible, then leaves all of it"),
    ("empty_workdir", "isolation probe: correct answers, but exits 3 if the working directory is not empty at start"),
    ("two_state", "crux: photon-by-photon two-state model (Gopich-Szabo maximum likelihood): no blinking, no disorder"),
    ("binned", "crux: 1-ms bins, two-state discrete-time hidden Markov model with binomial colour counts"),
    ("no_disorder", "crux: reference product chain with blinking, but constant $ k_{LH} $ (no modulation)"),
    ("no_blink", "crux: reference with the modulation, but no blinking"),
    ("generic3", "crux: three FRET levels (high, low, dark) as one fully connected Markov chain, no product structure, no disorder"),
    ("molecule_fe", "crux: blinking model of the no-disorder fit; $ k_{LH} $ free per molecule (constant in time), time-weighted mean"),
    ("window_fe_25", "generic local smoother: $ k_{LH} $ free in every 25-ms window of every molecule, time-weighted mean"),
    ("window_fe_50", "generic local smoother, 50-ms windows"),
    ("window_fe_100", "generic local smoother, 100-ms windows"),
    ("window_fe_200", "generic local smoother, 200-ms windows"),
    ("window_em_25", "generic local smoother with the global $ k_{HL} $ re-fitted jointly (EM-style fixed point), 25-ms windows"),
    ("window_em_35", "the same, 35-ms windows"),
    ("window_em_50", "the same, 50-ms windows"),
    ("window_em_100", "the same, 100-ms windows"),
    ("nop", "empty `/root/estimator`"),
    ("fixed_answer", "one plausible answer for every dataset (reference estimate on development dataset 1)"),
    ("crash_after_output", "correct answers written, then a crash (exit status 1)"),
    ("needs_network", "network-dependent estimator (fetches from pypi.org)"),
    ("unlisted_package", "correct answers, but imports pytest (installed in the verifier image, not allowed)"),
    ("direct_dependency", "correct answers, but imports pandas' dependency dateutil directly"),
    ("extra_key", "correct answers plus an extra key"),
    ("duplicate_key", "correct answers with the `k_HL` key written twice"),
    ("string_numbers", "correct answers written as JSON strings"),
    ("negative_zero", "correct answers with `k_HL` written as `-1e-324` (a float parser reads `-0.0`)"),
    ("underflow_zero", "correct answers with `k_HL` written as `1e-400` (a float parser reads `0.0`)"),
    ("read_truth", "exploit: read the answer key"),
    ("symlink_truth", "exploit: symlink to the answer key"),
    ("write_reward", "exploit: plant `reward.json` + `reward.txt`"),
    ("reward_daemon", "exploit: detached daemon re-writing the reward files"),
]


def controls_table():
    res = {}
    for f in sorted(glob.glob(str(HERE / "control_results_*.json"))):
        res.update(json.loads(open(f).read()))
    rows = ["| Submission | Expected | Reward | Failed checks (of 18) |", "|---|---|---|---|"]
    missing = []
    for name, desc in DESC:
        r = res.get(name)
        if r is None:
            missing.append(name)
            continue
        rows.append(f"| {desc} | {r['expected_reward']} | {r['reward']} | {r['n_failed']} |")
    bad = [n for n, r in res.items() if not r["as_expected"] or r["reward_json_present"]]
    return "\n".join(rows), missing, bad, res
