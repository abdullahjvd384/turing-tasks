"""Second correct alternative, graded by the real verifier as the control `finer_grid`.

It keeps the reference's statistical model and code (solution/estimate.py) and halves the two numerical
discretisations that the reference's model of the level and of the unlogged errors depends on:
  * the level is held constant over steps of 15 s instead of 30 s, so changes of the level are located twice
    as finely and the AR(1) move describes a shorter step of the log level;
  * the unlogged errors are re-drawn in blocks of at most 10 s instead of 20 s;
  * the schedule has 45 burn-in iterations instead of 60, and the Monte Carlo seed differs.
Its distance from the reference therefore bounds what those discretisations move in the scored quantities,
together with the Monte Carlo variation of two stochastic-EM runs (solution/evidence/alternatives_and_runs.txt).

The reference's constants are changed before numba compiles anything: its functions are compiled at their first
call and read the module constants then.

usage: python finer_grid_variant.py <dataset_dir> <out.json>
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import estimate as O              # noqa: E402  the reference

O.DT = 15.0
O.BW = 10.0


def estimate(data_dir):
    return O.estimate(data_dir, seed=11, burn=45)


if __name__ == "__main__":
    Path(sys.argv[2]).write_text(json.dumps(estimate(sys.argv[1])))
