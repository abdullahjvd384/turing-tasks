"""Development helper: fit one dataset with the reference (or a control variant) and print its errors.
usage: quick_eval.py DATA_DIR TRUTH_JSON [KEY] [--fert damped|shared|firstgen] [--nobursts] [--noinherit]
       [--sweeps N] [--level factor|indep|flat]
TRUTH_JSON is a truth.json (KEY omitted) or ground_truth.json / dev_truth.json with KEY (hidden_1, dataset_2)."""
import json
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "tasks", "task-380007", "solution"))
import numpy as np  # noqa: E402

import estimate as ref  # noqa: E402


class IndepLevel(ref.FactorLevel):
    name = "indep"

    def __init__(self, nst):
        self.own = ref.Refresh(ref.D, nst)

    def path(self):
        return self.own.values()

    def update(self, cnt, phi, sbin, rng):
        return self.own.sample(cnt, phi[:, sbin] * ref.DT, rng)

    def summary(self):
        return self.own.summary()


class FlatLevel:
    name = "flat"

    def __init__(self, nst):
        self.nst = nst

    def path(self):
        return np.ones((ref.D, self.nst))

    def update(self, cnt, phi, sbin, rng):
        return self.path()

    def summary(self):
        return {}


def errors(ans, tr):
    A = np.asarray(ans["response_matrix"]); k = ans["damping"]
    eA = float(np.abs(A - np.asarray(tr["response_matrix"])).max())
    ek = k - tr["damping"]
    er = float(np.max(np.abs(np.linalg.eigvals(k * A)))) - tr["feedback_radius"]
    ef = float(np.abs(np.asarray(ans["endogenous_fraction"]) - np.asarray(tr["endogenous_fraction"])).max())
    return dict(errA=round(eA, 4), dkappa=round(ek, 4), drhoN=round(er, 4), errf=round(ef, 4))


if __name__ == "__main__":
    a = sys.argv[1:]
    opts = dict(fert="damped", bursts=True, inherit=True, sweeps=ref.SWEEPS, level_model=ref.FactorLevel)
    if "--fert" in a:
        k = a.index("--fert"); opts["fert"] = a[k + 1]; del a[k:k + 2]
    if "--sweeps" in a:
        k = a.index("--sweeps"); opts["sweeps"] = int(a[k + 1]); del a[k:k + 2]
    if "--level" in a:
        k = a.index("--level"); opts["level_model"] = {"factor": ref.FactorLevel, "indep": IndepLevel,
                                                       "flat": FlatLevel}[a[k + 1]]; del a[k:k + 2]
    if "--nobursts" in a:
        a.remove("--nobursts"); opts["bursts"] = False
    if "--noinherit" in a:
        a.remove("--noinherit"); opts["inherit"] = False
    data, tpath = a[0], a[1]
    tr = json.load(open(tpath))
    if len(a) > 2:
        tr = tr[a[2]]
    t0 = time.time()
    est, diag = ref.fit(data, **opts)
    ans = ref.answer(est)
    out = dict(data=data, secs=round(time.time() - t0), **errors(ans, tr),
               opts={k: (v if not isinstance(v, type) else v.__name__) for k, v in opts.items()},
               ans=ans, truth={k: tr[k] for k in ("response_matrix", "damping", "feedback_radius",
                                                  "endogenous_fraction")}, diag=diag)
    print(json.dumps(out))
