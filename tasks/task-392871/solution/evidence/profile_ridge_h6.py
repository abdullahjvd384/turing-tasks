"""hidden_6 follow-up to profile_day_effects.py: the reference's free fits (no day factors; free check-in and
check-out factors) with their BIC, and fixed-factor fits along the ridge from the truth (1, 1) to (2, 0.25)
in log space, to read the one-dimensional profile likelihood of the median.
usage: python profile_ridge_h6.py   (writes logs/profile_ridge_hidden_6.jsonl)"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import profile_day_effects as P  # noqa: E402

E = P.E
name = "hidden_6"
d, TB = P.load(name)
truth = P.GT[name]
(HERE / "logs").mkdir(exist_ok=True)
out = open(HERE / "logs" / f"profile_ridge_{name}.jsonl", "w")


def emit(rec):
    out.write(json.dumps(rec) + "\n"); out.flush(); print(rec, flush=True)


for struct in ((), (0, 2)):
    bic, med, q95, state = E.fit_structure(d, TB, struct)
    theta = np.exp(np.asarray(list(state["theta"].values()), float)).round(4).tolist()
    emit({"fit": f"reference structure {struct}", "bic": bic, "factors": theta,
          "err_median": med - truth["median"], "err_q95": q95 - truth["q95"]})
_, _, _, st = E.fit_structure(d, TB, (0, 2))
start = np.concatenate([st["a"], st["beta"]])
for t in (0.0, 0.25, 0.5, 0.75, 1.0):
    ci, co = 2.0 ** t, 0.25 ** t
    pen, nll, med, q95, _ = P.fixed_fit(d, TB, (np.log(ci), np.log(co)), start)
    emit({"c_in": ci, "c_out": co, "pen_obj": pen, "nll": nll,
          "err_median": med - truth["median"], "err_q95": q95 - truth["q95"]})
