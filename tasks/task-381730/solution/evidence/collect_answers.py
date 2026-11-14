"""Collect stored estimates for the replay controls of task 381730 from the fits of dev/task-381730/v110/fits/
(campaign.sh: agent image, 2 CPUs, no network; runfit.py):
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of events.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for every negative science control that has an estimate of
                       every shipped hidden file (the correct alternatives are NOT stored: they run live)
  fixed_answer.json    the reference's estimate of development dataset 1
Fit outputs: fits/<method>/hidden_<h>.json, fitted on stage/data/hidden_<h>/events.csv (a byte copy of
tests/data/hidden_<h>/hidden_events.csv: its SHA-256 is checked here), for <method> in ref (the reference) and the
negative science controls
  blocks_re15     iid lognormal random-effect levels on fixed 15-minute blocks (the v4 reference), integrated out
  blocks_re5      the same on 5-minute blocks
  fixed_effects   a free level per (session, 15-minute block, instrument): Neyman-Scott
  session_level   one free level per session and instrument times a shared profile
  shared_profile  one profile for all sessions, no levels
  const           constant background per instrument
  smoother_s3     GPT-6's pooled level smoother (smoother_gpt.py), Gaussian width 3 x 120 s
  smoother_s15    the same at width 15 x 120 s (30 minutes)
(the first six from science_controls.py and v4_core.py, unchanged since v1.0.0).
A control with a missing fit is dropped (and reported), never stored for only some files.
usage: python collect_answers.py [fits_dir]   (default: dev/task-381730/v110/fits of this repository)
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TASK = HERE.parents[1]
V110 = TASK.parents[1] / "dev" / "task-381730" / "v110"
FITS = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else V110 / "fits"
KEYS = ("branching_matrix", "endogenous_fraction")
NEGATIVE = ("blocks_re15", "blocks_re5", "fixed_effects", "session_level", "shared_profile", "const", "smoother_s3",
            "smoother_s15")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    r = json.loads(Path(p).read_text())
    return {k: r[k] for k in KEYS}


oracle, replay, missing = {}, {}, {}
for h in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{h}" / "hidden_events.csv")
    assert sha(V110 / "stage" / "data" / f"hidden_{h}" / "events.csv") == s, f"stage hidden_{h} differs from the shipped file"
    oracle[s] = dict(load(FITS / "ref" / f"hidden_{h}.json"), order=h)
    for m in NEGATIVE:
        p = FITS / m / f"hidden_{h}.json"
        if p.exists():
            replay.setdefault(m, {})[s] = load(p)
        else:
            missing.setdefault(m, []).append(h)
for m in missing:
    replay.pop(m, None)
assert len(oracle) == 6, "two shipped hidden files have the same events.csv"
fixed = load(FITS / "ref" / "dev_1.json")
print("replay controls:", sorted(replay), "| dropped (missing hidden files):", missing or "none")
for name, obj in (("oracle_answers.json", oracle), ("replay_answers.json", replay), ("fixed_answer.json", fixed)):
    with open(HERE / name, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(obj, indent=1))
