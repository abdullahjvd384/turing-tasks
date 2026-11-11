"""Drift test of the seet-label move: start at the true roles (seet calls as encounter openers), psi fixed at the
truth, and print the seet count after each sweep. Uses est_oracle_psi.py with a true-label start.

usage: python drift_test.py DATA_DIR SWEEPS
"""
import sys
from pathlib import Path

import numpy as np

here = Path(__file__).parent
src = (here / "est_oracle_psi.py").read_text(encoding="utf-8")
a = "    is_alarm = (may_alarm & (khz >= start_khz)) | ~may_reg\n"
b = ("    _cz0 = np.load(os.path.join(data_dir, \"cause.npy\"))[order]\n"
     "    is_alarm = (_cz0 == 1) | ~may_reg\n")
assert a in src
src = src.replace(a, b)
a = "        if sweep >= keep_from:\n"
b = ("        print('sweep', sweep, 'seet', int(seet.sum()), 'events', int((role == 1).sum()), 'relays', int((role == 3).sum()),\n"
     "              'mu %.2f' % mu, 'false', int((seet & (_cz0 != 1)).sum()), 'missed', int((~seet & (_cz0 == 1)).sum()), flush=True)\n"
     "        if sweep >= keep_from:\n")
assert a in src
src = src.replace(a, b)
(here / "est_drift.py").write_text(src, encoding="utf-8", newline="\n")
sys.path.insert(0, str(here))
import est_drift as D  # noqa: E402

r = D.fit(sys.argv[1], sweeps=int(sys.argv[2]))
print("true seet", int((np.load(Path(sys.argv[1]) / "cause.npy") == 1).sum()))
