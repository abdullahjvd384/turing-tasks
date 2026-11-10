"""Errors of fit outputs against their truth. usage: evalcal.py cal/<stem>.json ... (truth from the data dir in the
log name convention: <method>_k<k>_hidden_<i> -> val/hidden_<i>_k<k>/truth.json, k0 -> shipped ground truth)."""
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GT = HERE.parents[1] / "tasks/task-382876/tests/data/ground_truth.json"


def truth_for(stem):
    m = re.search(r"_k(\d+)_(hidden|dev|edge)_(\d+)$", stem)
    k, kind, i = int(m.group(1)), m.group(2), m.group(3)
    if kind == "hidden" and k == 0:
        return json.loads(GT.read_text())[f"hidden_{i}"]
    return json.loads((HERE / "val" / f"{kind}_{i}_k{k}" / "truth.json").read_text())


def errors(stem):
    r = json.loads((HERE / "cal" / f"{stem}.json").read_text())
    t = truth_for(stem)
    g = lambda d, a, b: d.get(a, d.get(b))
    e0 = np.abs(np.asarray(g(r, "exogenous_response", "exogenous_impact")) - np.asarray(g(t, "exogenous_response", "exogenous_impact"))).max()
    e1 = np.abs(np.asarray(g(r, "endogenous_response", "endogenous_impact")) - np.asarray(g(t, "endogenous_response", "endogenous_impact"))).max()
    er = r["reflexivity"] - t["reflexivity"]
    ef = np.abs(np.asarray(r["endogenous_fraction"]) - np.asarray(t["endogenous_fraction"])).max()
    return e0, e1, er, ef


if __name__ == "__main__":
    for f in sys.argv[1:]:
        stem = Path(f).stem
        try:
            e0, e1, er, ef = errors(stem)
            print(f"{stem:32s} B0 {e0:.4f}  B1 {e1:.4f}  R {er:+.4f}  f {ef:.4f}")
        except Exception as exc:  # noqa
            print(f"{stem:32s} ERROR {exc}")
