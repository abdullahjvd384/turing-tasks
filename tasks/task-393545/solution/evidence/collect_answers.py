"""Collect stored estimates from the fit outputs (cal/<method>_k0_hidden_<i>.json, run_queue.sh) for the replay
controls:
  oracle_answers.json  reference estimates of the six shipped hidden files, keyed by SHA-256 of spikes.csv
                       (with "order" = hidden index, for the permuted control)
  replay_answers.json  {control: {sha256: estimate}} for the science controls and the correct alternatives
  fixed_answer.json    the reference's estimate of development dataset 1
rho_capped is computed here from the reference's own fit: its matrix scaled by 0.99 / rho when rho > 0.99 (the
usual stationarity projection of Hawkes fitting), fractions unchanged.
The staged files the fits read (stage/k0/hidden_<i>/spikes.csv) are checked byte for byte against the shipped
tests/data/hidden_<i>/hidden_spikes.csv, which the verifier hands to the program as spikes.csv.
usage: python collect_answers.py <dev_task_dir> <task_dir>
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

DEV = Path(sys.argv[1]).resolve(); TASK = Path(sys.argv[2]).resolve()
OUT = Path(__file__).resolve().parent
ALIAS = {"comp": "independent", "arlevel": "ar_level", "noeff": "noeff", "nolevel": "nolevel", "tm": "tm",
         "renewal": "renewal", "smoothdiag": "smoother_diag", "smooth2": "smoother_s2", "smooth8": "smoother_s8"}
KEYS = ("coupling_matrix", "evoked_fraction")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def load(p):
    o = json.loads(Path(p).read_text())
    return {k: o[k] for k in KEYS}


oracle, replay = {}, {v: {} for v in ALIAS.values()}
replay["rho_capped"] = {}
for i in range(1, 7):
    s = sha(TASK / "tests" / "data" / f"hidden_{i}" / "hidden_spikes.csv")
    assert sha(DEV / "stage" / "k0" / f"hidden_{i}" / "spikes.csv") == s, f"staged hidden_{i} differs from the shipped file"
    ref = DEV / "cal" / f"ref_k0_hidden_{i}.json"
    oracle[s] = dict(load(ref), order=i)
    A = np.asarray(oracle[s]["coupling_matrix"]); rho = float(np.max(np.abs(np.linalg.eigvals(A))))
    capped = A * min(1.0, 0.99 / rho) if rho > 0 else A
    replay["rho_capped"][s] = {"coupling_matrix": np.round(capped, 6).tolist(), "evoked_fraction": oracle[s]["evoked_fraction"]}
    for m, name in ALIAS.items():
        p = DEV / "cal" / f"{m}_k0_hidden_{i}.json"
        if p.exists():
            replay[name][s] = load(p)
missing = {c: 6 - len(v) for c, v in replay.items() if len(v) < 6}
print("missing:", missing or "none")
(OUT / "oracle_answers.json").write_text(json.dumps(oracle, indent=1), encoding="utf-8")
(OUT / "replay_answers.json").write_text(json.dumps({k: v for k, v in replay.items() if v}, indent=1), encoding="utf-8")
fx = DEV / "cal" / "ref_kdev_dataset_1.json"
assert sha(DEV / "stage" / "dev" / "dataset_1" / "spikes.csv") == sha(TASK / "environment" / "data" / "dataset_1" / "spikes.csv")
(OUT / "fixed_answer.json").write_text(json.dumps(load(fx), indent=1), encoding="utf-8")
print("written", len(oracle), {c: len(v) for c, v in replay.items()})
