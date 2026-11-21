"""Collect stored estimates for the replay controls from the laptop / container fits of dev/task-381775/v2 (runfit.py):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of events.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  approximation_answers.json  the same for approximations of the stated model that stay within the bounds
                       (reported by control_margins.py, never graded as controls); see APPROX
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs: v2/out/<method>_h<h>_k0.json (k0 = the shipped file, staged byte for byte as v2/cal/k0/hidden_dataset_<h>/
events.csv; its SHA-256 is checked against tests/data/hidden_<h>/hidden_events.csv); fixed_answer from
v2/out/ref_dev1.json. A control with a missing fit is dropped (and reported), never stored for only some files.
usage: python collect_answers.py [--approx indep,...]   (writes into tasks/task-381775/solution/evidence/)
"""
import hashlib
import json
import sys
from pathlib import Path

DEV = Path(__file__).resolve().parents[1]
TASK = DEV.parents[1] / "tasks" / "task-381775"
EVID = TASK / "solution" / "evidence"
OUT = DEV / "v2" / "out"
KEYS = ("cascade_matrix", "caused_fraction")
CONTROLS = {"naive": "naive", "iid_delay": "iid", "busy_start": "busystart", "nolevel": "nolevel", "indep": "indep",
            "smoother_5": "smooth5", "smoother_15": "smooth15", "smoother_45": "smooth45"}
APPROX = set(sys.argv[sys.argv.index("--approx") + 1].split(",")) if "--approx" in sys.argv else set()


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    r = json.loads(Path(p).read_text())
    return {k: r[k] for k in KEYS}


oracle, replay, missing = {}, {}, {}
for h in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{h}" / "hidden_events.csv")
    assert sha(DEV / "v2" / "cal" / "k0" / f"hidden_dataset_{h}" / "events.csv") == s, \
        f"staged hidden_{h} k0 differs from the shipped hidden_{h}"
    oracle[s] = dict(load(OUT / f"ref_h{h}_k0.json"), order=h)
    for name, m in CONTROLS.items():
        p = OUT / f"{m}_h{h}_k0.json"
        if p.exists():
            replay.setdefault(name, {})[s] = load(p)
        else:
            missing.setdefault(name, []).append(h)
for m in missing:
    replay.pop(m, None)
approx = {m: replay.pop(m) for m in sorted(APPROX) if m in replay}
fixed = load(OUT / "ref_dev1.json")
print("replay controls:", sorted(replay), "| approximations:", sorted(approx),
      "| dropped (missing hidden files):", missing or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay),
                  ("approximation_answers.json", approx), ("fixed_answer.json", fixed)):
    if name == "approximation_answers.json" and not obj:
        continue
    with open(EVID / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
