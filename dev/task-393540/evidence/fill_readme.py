"""Fill the measured results into tasks/task-393540/README.md from the final-validation records. Refuses to write anything
if a control is not as expected, a crux control has a timed-out dataset, or a placeholder stays unfilled.

usage: python fill_readme.py <YYYY-MM-DD of the final runs>
"""
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V = HERE / "logs" / "v11"
README = HERE.parents[2] / "tasks" / "task-393540" / "README.md"
TOL = (0.12, 0.09, 0.12)
DATE = sys.argv[1]
ctl = json.loads((HERE / "control_results_v11.json").read_text(encoding="utf-8"))
alt = (V / "alternatives_and_runs.txt").read_text(encoding="utf-8")
t = README.read_text(encoding="utf-8")

CONTROLS = re.findall(r"@(\w+)_R@", t)
missing = [c for c in CONTROLS if c not in ctl]
assert not missing, missing
for c in CONTROLS:
    r = ctl[c]
    assert r["as_expected"] and r["ctrf_records"] == 28 and r["ctrf_records_unique"] == 28 and not r["reward_json_present"], (c, r)
    t = t.replace(f"@{c}_R@", str(r["reward"])).replace(f"@{c}_F@", str(len(r["failed"])))
extra = sorted(set(ctl) - set(CONTROLS))
assert not extra, extra

CRUX = ["rescale_sampling", "session_level", "rescale_session", "ignore_sampling", "smoother_1min", "smoother_1p5min"]
for c in CRUX:
    d = json.loads((V / "alts" / c / "diagnostics.json").read_text())
    for k, v in d.items():
        assert v["contract"] == "ok", (c, k, v["contract"])


def largest_after(label):
    m = re.search(rf"^{label}: max .*?distance from the reference.*?largest: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M)
    return tuple(float(x) for x in m.groups())


fg = largest_after("finer_grid")
share = max(a / b for a, b in zip(fg, TOL))
t = t.replace("@FG_DIST@", " / ".join(f"{x:.3f}" for x in fg)).replace("@FG_SHARE@", f"{int(share * 100) + 1} %")

out = re.search(r"verifier image vs the same code.*?largest: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S).groups()
shares = " / ".join(f"{float(x) / b * 100:.0f} %" for x, b in zip(out, TOL))
ref = re.search(r"^reference .*?worst: ([\d.]+) / ([\d.]+) / ([\d.]+)", alt, re.S | re.M).groups()
sha = re.search(r"sha256\(diagnostics\.json\) (\w+)", alt).group(1)
assert "identical rewards, CTRF outcomes and diagnostics.json in all five runs: True" in alt
walls = [int(x) for x in re.findall(r"docker exit 0, (\d+) s, reward 1", (V / "determinism.log").read_text(encoding="utf-8"))]
assert len(walls) == 5

t = t.replace("@REGEN_DATE@", DATE)
a = t.index("The calibration\nran before")
b = t.index("| Estimator | Fits |")
t = t[:a] + (
    "The calibration\nran before the reference's comments and the verifier were last changed; the reference's numerical code is\n"
    "unchanged. With its fixed seeds a fit is byte-identical within one environment, but another operating system or\n"
    f"build can take a slightly different stochastic path: the same code outside the image differs from the verifier's\n"
    f"answers by at most {float(out[0]):.3f} / {float(out[1]):.3f} / {float(out[2]):.3f} on the six hidden sets ({shares} of the tolerances;\n"
    "`alternatives_and_runs.txt`).\n\n") + t[b:]

t = t.replace("@CONTROLS_SUMMARY@", (
    f"All {len(CONTROLS)} controls came out as expected. Every one produced 28 CTRF records with 28 distinct names and left no\n"
    "`reward.json`. Every crux control fails through accuracy checks on datasets whose runs all completed, none through a\n"
    "timeout."))
off = (V / "offline_oracle.log").read_text(encoding="utf-8")
m = re.search(r"offline oracle: exit 0, (\d+) s, artifact: estimate\.py", off)
assert m
hashes = re.findall(r"^(\w{64})  ", off, re.M)
assert len(hashes) == 2 and hashes[0] == hashes[1]
t = t.replace("@OFFLINE@", (
    f"exit status 0 in {m.group(1)} s on the three development datasets, with\n"
    f"  `estimate.py` as the only artifact, identical to `solution/estimate.py` (sha256 `{hashes[0][:16]}...`; `offline_oracle.txt`)."))
t = t.replace("@DET@", (
    "reward 1 in all five, each with 28 of 28 checks passed, 28 CTRF\n"
    f"  records with 28 distinct names, no retries and no `reward.json`, and a byte-identical `diagnostics.json` (sha256\n"
    f"  `{sha}...`). The reference's worst errors on the six hidden sets are {float(ref[0]):.3f} / {float(ref[1]):.3f} / {float(ref[2]):.3f} against\n"
    f"  the tolerances 0.12 / 0.09 / 0.12. A verifier run (six estimator runs and the probes) took {min(walls)}-{max(walls)} s, so an estimator run\n"
    f"  took about {(min(walls) - 20) // 6}-{(max(walls) - 20) // 6} s on average against the 600 s, on a laptop with 2 cores and 4 threads running two\n"
    "  verifiers side by side. The per-dataset times were not recorded. The 600-s limit is wall-clock, so the reference\n"
    "  needs its 2 CPUs: an earlier batch on an oversubscribed host exceeded the limit on some datasets and scored 0, with\n"
    "  the same values wherever a run finished (`host_load_timeouts.txt`)."))
t = t.replace("@FAULT@", (
    "Each ends with `reward.txt` = 0 and no\n"
    "  `reward.json`, at container exit status 2, 124, 143 and 137 (`fault_probes.txt`)."))
iso = (V / "isolation_check.log").read_text(encoding="utf-8")
assert "ALL PASS" in iso
t = t.replace("@ISO@", "all pass, on the exit paths ok, crash, no output and invalid JSON, on the timeout, and on the\n  run limits (`cpu_widen`, `cpu_pinned`, `memory`, `disk`, `disk_deleted`).")

left = re.findall(r"@\w+@", t)
assert not left, left
README.write_text(t, encoding="utf-8", newline="\n")
print("README filled;", len(CONTROLS), "controls; verifier runs", walls)
