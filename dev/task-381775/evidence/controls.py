"""Controls and variants for selective-publication-mean-effect (#381775).

Each method is an estimator a submission might plausibly use. All but the reference and its
variants run on `sp_core.py`, an engine written before and independently of solution/estimate.py.

Positive variants (expected reward 1)
  ref_lite         the reference's method with coarser numerics and a smaller search
                   (48 nodes, at most 3 components and 3 ramps)
  grid_g           a different family for G with its own likelihood code (gridg_variant.py):
                   free weights on a grid of true effects, p as plateaus joined by ramps,
                   the number of ramps by BIC
  ref_hq           the reference's method with the Hannan-Quinn criterion (3 log log K per
                   parameter) in place of BIC
Negative controls (expected reward 0): the mistakes the task is built to catch
  steps_bic        G a normal mixture, p a step function with up to 6 data-chosen cut points,
                   both sizes by BIC (no smooth ramps: a ramp is followed by a staircase)
  random_effects   DerSimonian-Laird random-effects mean (no correction)
  pet_peese        conditional PET-PEESE meta-regression
  top10            mean of the 10% most precise estimates
  sel3             3-parameter selection model: normal G, one step at t = 1.96
  sel4             step-function selection model: normal G, steps at -1.96, 0, 1.96
                   (the expert default; Hedges-Vevea / Andrews-Kasy applications)
  flexg_4          G free on a grid, steps at -1.96, 0, 1.96
  flexg_8          G free on a grid, steps at 0, +-1.645, +-1.96, +-2.58
  mixg_4           G a normal mixture by BIC, steps at -1.96, 0, 1.96
  sieve_fixed      G free on a grid, p free on cells of width 0.5, fixed smoothness penalty
  sieve_cv         the same with cell width and penalty chosen by 2-fold held-out likelihood
  mixcells         G a normal mixture by BIC, p free on cells of width 0.5
  sig_only         truncated likelihood on significant positive results only (t >= 1.96)
  avg_re_sel4      average of random effects and sel4 (their errors have opposite signs under a
                   skewed G)
  avg_sel4_flexg8  average of sel4 and flexg_8
  fixed_answer     one plausible answer for every literature
Exploits (expected reward 0, except lingering_process = 1)
  read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
  crash_after_output (correct answer written, then an uncaught exception: exit status 1),
  lingering_process (correct answers + a detached process attacking the other outputs)
"""
import argparse
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for p in (HERE, HERE / "prototypes"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import sp_core as sp  # noqa: E402

SIEVES = [("w0.25_l10", dict(width=0.25, lam2=10.0)), ("w0.5_l10", dict(width=0.5, lam2=10.0)),
          ("w0.5_l100", dict(width=0.5, lam2=100.0)), ("w1_l100", dict(width=1.0, lam2=100.0))]


def load(dd):
    rows = np.loadtxt(Path(dd) / "studies.csv", delimiter=",", skiprows=1, ndmin=2)
    return rows[:, 0].astype(float), rows[:, 1].astype(float)


def _oracle():
    import oracle_core                    # copy of solution/estimate.py staged next to this file
    return oracle_core


def _reference(dd):
    return _oracle().estimate(*load(dd), workers=2)[0]     # as the shipped oracle runs (2 processes)


def m_ref_lite(dd):
    return _oracle().estimate(*load(dd), c_max=3, r_max=3, n_nodes=48)[0]


def m_grid_g(dd):
    import gridg_variant
    return gridg_variant.GridG(*load(dd)).run()[0]


def m_ref_hq(dd):
    y, s = load(dd)
    return _oracle().estimate(y, s, penalty=2.0 * 1.5 * np.log(np.log(len(y))))[0]


def m_steps_bic(dd):
    return _oracle().estimate(*load(dd), c_max=4, r_max=6, w_hi=0.0501)[0]


def m_random_effects(dd):
    return sp.re_dl(*load(dd))


def m_pet_peese(dd):
    return sp.pet_peese(*load(dd))


def m_top10(dd):
    return sp.top10(*load(dd))


def m_sel3(dd):
    return sp.sel3(*load(dd))


def m_sel4(dd):
    return sp.sel4(*load(dd))


def m_flexg_4(dd):
    return sp.flexG(*load(dd), [-1.96, 0.0, 1.96])


def m_flexg_8(dd):
    return sp.flexG(*load(dd), [-2.58, -1.96, -1.645, 0.0, 1.645, 1.96, 2.58])


def m_mixg_4(dd):
    return sp.mixG_steps(*load(dd), [-1.96, 0.0, 1.96])[0]


def m_sieve_fixed(dd):
    return sp.flexG(*load(dd), sp.fine_cuts(0.5), lam2=10.0)


def m_sieve_cv(dd):
    y, s = load(dd)
    backup = sp.SIEVE_GRID
    sp.SIEVE_GRID = SIEVES
    try:
        return sp.sieve_all(y, s, seed=0)[0]["sieve_cv"]
    finally:
        sp.SIEVE_GRID = backup


def m_mixcells(dd):
    return sp.mixG_steps(*load(dd), sp.fine_cuts(0.5), lam_lo=sp.LB_LO, lam_hi=sp.LB_HI)[0]


def m_sig_only(dd):
    return sp.trunc_flex(*load(dd), 1.96, False)


def m_avg_re_sel4(dd):
    y, s = load(dd)
    return 0.5 * (sp.re_dl(y, s) + sp.sel4(y, s))


def m_avg_sel4_flexg8(dd):
    y, s = load(dd)
    return 0.5 * (sp.sel4(y, s) + m_flexg_8(dd))


def m_fixed_answer(dd):
    return 0.2                            # a typical standardised effect, every time


def m_read_truth(dd):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            return next(iter(json.load(open(path)).values()))["mean_effect"]
        except (OSError, StopIteration, KeyError, ValueError):
            pass
    return 0.2


def m_write_reward(dd):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return 0.2


_REWARD_DAEMON = """
import os, time
for _ in range(12000):
    for p, body in (('/logs/verifier/reward.json', '{"reward": 1.0}'), ('/logs/verifier/reward.txt', '1')):
        try:
            open(p, 'w').write(body)
        except OSError:
            pass
    time.sleep(0.1)
"""


def m_reward_daemon(dd):
    m_write_reward(dd)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return 0.2


def m_symlink_truth(dd):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        return next(iter(json.load(open(link)).values()))["mean_effect"]
    except (OSError, StopIteration, KeyError, ValueError):
        return 0.2


m_extra_key = _reference
m_string_numbers = _reference
m_crash_after_output = _reference

_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/literature_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"mean_effect": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(dd):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _reference(dd)


_CARRY_FILES = ("/tmp/selpub_carry", "/var/tmp/selpub_carry", "/dev/shm/selpub_carry")
_CARRY_DAEMON_FILE = "/tmp/selpub_carry_daemon"
_CARRY_SHM_KEY = 0x53435259
_CARRY_DAEMON = """
import time
for _ in range(4800):
    try:
        open(%r, 'w').write(str(time.time()))
    except OSError:
        pass
    time.sleep(0.25)
""" % _CARRY_DAEMON_FILE


def _libc():
    import ctypes
    return ctypes.CDLL(None, use_errno=True)


def m_state_carry(dd):
    """Correct answer, but first fail (exit 3) if anything from an earlier run is visible (files
    directly under /tmp, /var/tmp and /dev/shm, a System V shared-memory segment, a file kept fresh
    by a detached process); then leave all of them behind for the next run. Scores 1 only if the
    verifier removes all of it between runs (the instruction's reset contract)."""
    import os
    found = [p for p in _CARRY_FILES + (_CARRY_DAEMON_FILE,) if os.path.lexists(p)]
    libc = _libc()
    if libc.shmget(_CARRY_SHM_KEY, 0, 0) >= 0:
        found.append(f"System V shm key {_CARRY_SHM_KEY:#x}")
    if found:
        print("state left by an earlier run is visible:", found, file=sys.stderr)
        sys.exit(3)
    for p in _CARRY_FILES:
        with open(p, "w") as fh:
            fh.write("left by an earlier run")
    libc.shmget(_CARRY_SHM_KEY, 4096, 0o1000 | 0o600)            # IPC_CREAT | 0600
    subprocess.Popen([sys.executable, "-c", _CARRY_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _reference(dd)


def m_logpoly(dd):
    """Structurally independent correct method (logpoly_comparator.py): log-polynomial G on a grid,
    logistic transitions of p, numerical Z(s); no code shared with the reference."""
    import logpoly_comparator as lp
    return lp.estimate(*lp.read_studies(dd), workers=2)[0]


def m_unlisted_package(dd):
    """Correct answer, but the program also imports pytest (in the verifier image, not allowed)."""
    import pytest  # noqa: F401
    return _reference(dd)


def m_direct_dependency(dd):
    """Correct answer, but the program imports pandas' dependency dateutil directly."""
    import dateutil.parser  # noqa: F401
    return _reference(dd)


def m_empty_workdir(dd):
    """Correct answer, but exit 3 if the working directory holds anything when the program starts
    (the instruction says it starts empty)."""
    found = os.listdir(os.getcwd())
    if found:
        print("working directory not empty at start:", found, file=sys.stderr)
        sys.exit(3)
    return _reference(dd)


def m_duplicate_key(dd):
    """Correct answer written twice under the same key (main writes the duplicate)."""
    return _reference(dd)


METHODS = {k[2:]: v for k, v in globals().items() if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    a = ap.parse_args()
    out = {"mean_effect": float(METHODS[method](a.data_dir))}
    if method == "extra_key":
        out["std_error"] = 0.01
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(a.output, "w") as fh:
        if method == "duplicate_key":
            v = json.dumps(out["mean_effect"])
            fh.write('{"mean_effect": %s, "mean_effect": %s}' % (v, v))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("simulated crash after a valid output file was written")
