"""Collect stored estimates for the controls of task 404510 (stdlib only):
  oracle_answers.json  the reference's estimates of the six shipped hidden files, keyed by SHA-256 of catalog.csv
                       (each with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the negative science controls (graded by replay)
  fixed_answer.json    the reference's estimate of development dataset 1

Input layout (the one dev/task-404510/evidence/lane.sh and runq.sh write), in one or more VALDIRs:
  <valdir>/d_<name>/catalog.csv, record.csv   the files the run used (name = hidden_1..hidden_6 or dataset_1..3)
  <valdir>/<tag>_<name>.json                  the estimator's output on them (tag = control name; the reference's
                                              tag is --oracle-tag, default "oracle")
The fingerprint is the SHA-256 of <valdir>/d_<name>/catalog.csv. Every such copy is checked byte for byte (catalog.csv
and record.csv) against the shipped file (tests/data/hidden_k/hidden_{catalog,record}.csv, or
environment/data/dataset_k/{catalog,record}.csv); a mismatch (e.g. a calibration replicate) is an error, since its
key would never match in the verifier. Every output must hold exactly the five keys, each a finite number.
If a (tag, name) result exists in several VALDIRs, the first VALDIR given wins (a note is printed).

usage: python collect_answers.py VALDIR [VALDIR ...] [--task DIR] [--oracle-tag oracle]
           [--controls naive thinned nolevel smoother_w2 smoother_w20 highcut] [--fixed-name dataset_1]
           [--out DIR] [--allow-missing]
Exit 1 if anything is missing (nothing is written unless --allow-missing) or any check fails.
"""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
KEYS = ("alpha", "b_value", "triggered_fraction", "missed_events", "hidden_parent_fraction")
HIDDEN = [f"hidden_{k}" for k in range(1, 7)]
CONTROLS = ("naive", "thinned", "nolevel", "smoother_w2", "smoother_w20", "highcut")


def shipped(task, name):
    if name.startswith("hidden_"):
        d = task / "tests" / "data" / name
        return d / "hidden_catalog.csv", d / "hidden_record.csv"
    d = task / "environment" / "data" / name
    return d / "catalog.csv", d / "record.csv"


def find(valdirs, tag, name):
    hits = [v for v in valdirs if (v / f"{tag}_{name}.json").is_file()]
    if len(hits) > 1:
        print(f"note: {tag}_{name}.json in {len(hits)} directories; using {hits[0]}")
    return hits[0] if hits else None


def load(valdir, tag, name, task, errors):
    """(sha256, estimate) of one run, or None after recording the error."""
    res = valdir / f"{tag}_{name}.json"
    cat, rec = valdir / f"d_{name}" / "catalog.csv", valdir / f"d_{name}" / "record.csv"
    if not cat.is_file():
        errors.append(f"{res}: the data the run used ({cat}) is missing")
        return None
    raw = cat.read_bytes()
    s_cat, s_rec = shipped(task, name)
    if not s_cat.is_file():
        errors.append(f"{name}: shipped file {s_cat} missing (generate the data first)")
        return None
    if raw != s_cat.read_bytes() or not rec.is_file() or rec.read_bytes() != s_rec.read_bytes():
        errors.append(f"{res}: {cat.parent} differs from the shipped {s_cat.parent} (not the graded file)")
        return None
    try:
        est = json.loads(res.read_text())
    except ValueError as exc:
        errors.append(f"{res}: not valid JSON ({exc})")
        return None
    if not isinstance(est, dict) or set(est) != set(KEYS) or not all(
            isinstance(est[k], (int, float)) and not isinstance(est[k], bool) and math.isfinite(est[k]) for k in KEYS):
        errors.append(f"{res}: must hold exactly the keys {KEYS}, each a finite number; got {est}")
        return None
    return hashlib.sha256(raw).hexdigest(), {k: float(est[k]) for k in KEYS}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("valdirs", nargs="+", type=Path)
    ap.add_argument("--task", type=Path, default=HERE.parents[2] / "tasks" / "task-404510")
    ap.add_argument("--oracle-tag", default="oracle")
    ap.add_argument("--controls", nargs="*", default=list(CONTROLS))
    ap.add_argument("--fixed-name", default="dataset_1")
    ap.add_argument("--out", type=Path, default=HERE)
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args()
    task = a.task.resolve()
    valdirs = [v.resolve() for v in a.valdirs]
    errors, missing = [], []
    oracle, replay, fixed = {}, {c: {} for c in a.controls}, None
    for tag, names in [(a.oracle_tag, HIDDEN + [a.fixed_name])] + [(c, HIDDEN) for c in a.controls]:
        for name in names:
            v = find(valdirs, tag, name)
            if v is None:
                missing.append(f"{tag}_{name}")
                continue
            got = load(v, tag, name, task, errors)
            if got is None:
                continue
            sha, est = got
            if tag == a.oracle_tag and name == a.fixed_name:
                fixed = est
            elif tag == a.oracle_tag:
                oracle[sha] = dict(est, order=int(name.split("_")[1]))
            else:
                replay[tag][sha] = est
    shas = {}
    for name in HIDDEN:
        p = shipped(task, name)[0]
        if p.is_file():
            shas.setdefault(hashlib.sha256(p.read_bytes()).hexdigest(), []).append(name)
    dup = [v for v in shas.values() if len(v) > 1]
    if dup:
        errors.append(f"identical hidden catalogs (fingerprints collide): {dup}")
    print("missing:", missing or "none")
    for e in errors:
        print("ERROR:", e)
    if errors or (missing and not a.allow_missing):
        print("nothing written")
        sys.exit(1)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "oracle_answers.json").write_text(json.dumps(oracle, indent=1))
    (a.out / "replay_answers.json").write_text(json.dumps(replay, indent=1))
    if fixed is not None:
        (a.out / "fixed_answer.json").write_text(json.dumps(fixed, indent=1))
    print("written to", a.out, ": oracle", len(oracle), {c: len(v) for c, v in replay.items()},
          "fixed" if fixed else "no fixed answer")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
