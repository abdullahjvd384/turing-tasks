"""Science controls of fleet-tyre-replacement-counterfactual-schemes: each one is the stated model with one crux
switched off (or a generic reduced-form method). Computed once per hidden dataset outside the verifier; the
estimates are stored by the SHA-256 of the dataset's log and graded in the verifier image by replay
(make_answers.py writes answers.json; the replay program prints the stored answer for the dataset it is given).

  myopic          operators ignore the future (discount factor fixed at 1e-6): no anticipation, no waiting
  surprise        programme treated as unannounced: operators learn of it in its first bonus month
  one_cost        a single replacement cost for every van (no heterogeneity)
  beta_095/099    discount factor fixed at a conventional value (0.95 / 0.99) instead of estimated
  quadratic_cost  keep cost restricted to a + b x^2 form (a x + b x^2)
  reduced_form_6 / reduced_form_10   strongest generic method: flexible logit of replacement on tread splines
                  (6 / 10 knots), bonus-eligibility interactions and programme-timing terms, extrapolated to the
                  permanent scheme through the implied stationary tread chain (no optimisation model)
usage: python3 science_controls.py <control> <data dir>   -> prints the JSON answer
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, ".."))
import estimate as ref                          # noqa: E402  (I/O and wear law of the reference)
from ddc_variants import Model, Fit             # noqa: E402
from reduced_form import fit_predict            # noqa: E402

GRID = np.exp(np.linspace(np.log(300.0), np.log(1500.0), 32))   # the reference's grid: each control differs only by its crux
OPTS = {"myopic": dict(Rgrid=GRID, beta=1e-6, blo=0.0, bhi=1.0), "surprise": dict(Rgrid=GRID, anticip="surprise"),
        "one_cost": dict(homog=True), "beta_095": dict(Rgrid=GRID, beta=0.95), "beta_099": dict(Rgrid=GRID, beta=0.99),
        "quadratic_cost": dict(Rgrid=GRID, cform="quad")}


def run(control, data_dir):
    x, d, prog, schemes = ref.read(data_dir)
    F = ref.keep_trans(ref.wear_law(x, d))
    p0 = dict(A=prog["announced_month"] - 1, S=prog["first_month"] - 1, E=prog["last_month"] - 1,
              amount=float(prog["bonus_eur"]), max_tread=float(prog["max_tread_mm"]))
    sc = [dict(amount=float(s["bonus_eur"]), max_tread=float(s["max_tread_mm"])) for s in schemes]
    if control.startswith("reduced_form_"):
        r0, _, outs = fit_predict(x, d, p0, sc, ref.X, F, df=int(control.rsplit("_", 1)[1]))
        return {f"change_{i}": float(r / r0 - 1) for i, (r, _) in enumerate(outs, 1)}
    m = Model(ref.X, F, blo=OPTS[control].pop("blo", 0.90), bhi=OPTS[control].pop("bhi", 0.995), **OPTS[control])
    f = Fit(m, x, d, p0)
    best = None
    for b0 in ((0.0,) if m.beta_fixed is not None else (-1.0, 1.5)):
        th0 = m.init_theta()
        if m.beta_fixed is None:
            th0[0] = b0
        f._V0 = None
        f.fit(th0)
        if best is None or f.nll < best[0]:
            best = (f.nll, f.theta.copy())
    f.theta = best[1]
    f._V0 = None
    f.value_and_grad(f.theta)
    _, ch = f.predict(sc)
    return {f"change_{i}": float(v) for i, v in enumerate(ch, 1)}


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])))
