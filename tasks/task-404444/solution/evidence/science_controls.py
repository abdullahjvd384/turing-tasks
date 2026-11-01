"""Science negative controls (estimates computed here once, graded later in the verifier image by replay).

usage: python science_controls.py --data-dir DIR --output FILE.json --variant NAME
variants
  v393534        #393534's reference, unchanged: exact co-evoked clusters and a latent level that scales only the
                 exogenous calls; constant responses (the new crux omitted)            [control_v393534.py]
  nococ          the reference's model (latent level scaling exogenous calls and responses) without a
                 co-evoked term: every call is exogenous or a response (co-evoked crux omitted)
  nolevel        the reference's model with the level fixed at 1 (daily profile only; level crux omitted)
  plugin<W>      the reference's model with the level fixed to a Gaussian smoother of the species' own call
                 counts over the daily profile (sd W minutes), normalised to average 1: a plug-in level
                 instead of a latent one
control_em.py is the kill-test prototype of the reference with these switches (dev/task-404444/proto/ref.py).
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def emit(A, f):
    A = np.where(np.asarray(A) < 1e-4, 0.0, np.asarray(A, float))
    return {"response_matrix": [[float(x) for x in r] for r in A.round(6)],
            "response_fraction": [float(x) for x in np.clip(np.asarray(f, float), 0, 1).round(6)]}


def main():
    a = sys.argv[1:]
    variant = a[a.index("--variant") + 1]
    d = a[a.index("--data-dir") + 1]; o = a[a.index("--output") + 1]
    if variant == "v393534":
        import control_v393534 as V
        res = V.estimate(d)
    else:
        import control_em as C
        if variant == "nococ":
            r = C.fit(d, level="ffbs", nococ=True)
        elif variant == "nolevel":
            r = C.fit(d, level="one")
        elif variant.startswith("plugin"):
            r = C.fit(d, level="plugin:" + variant[len("plugin"):])
        else:
            sys.exit(f"unknown variant {variant}")
        res = emit(r["A"], r["f"])
    json.dump(res, open(o, "w"), indent=1)


if __name__ == "__main__":
    main()
