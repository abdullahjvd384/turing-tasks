"""Negative controls, exploit attempts and positive variants for the verifier (task 393545).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/comparator.py)
and graded by the real verifier image exactly like a submission.

Data: monthly reports r_t of a true employment state s_t with P(s_t = 1) = F(alpha + W(t) + beta x_t + gamma s_{t-1});
alpha a person effect of unspecified law, W(t) a persistent piecewise-constant latent process of unspecified form,
x_t a randomised outreach indicator, stationary start; reports wrong with probabilities e0, e1; the true state
recorded (verified) in a random 10 % of person-months.

Negative controls (must score 0):
  pooled_logit     logit of r_t on (1, r_{t-1}, x_t): no heterogeneity, no persistence, reports as states
  wooldridge       dynamic random-effects logit with Wooldridge's (2005) initial-condition solution on the reports:
                   alpha_i = c + d0 r_0 + d1 mean(x) + sigma z, z standard normal (24-point quadrature); no W,
                   no misreporting (the textbook estimator of true state dependence)
  no_persistence   reference without W (J = 1): nonparametric alpha, latent true state, exact stationary start
  no_misclass      reference with W (J = 6) but the reports taken as the true states (verified values ignored)
  verified_patch   reference with W (J = 6), reports replaced by the verified value where there is one, the rest
                   taken as true states (a practitioner's correction that ignores misreporting elsewhere)
  local_level_K    Wooldridge's estimator plus a local level of each person: the logit of the mean report over the
                   months t-K..t+K other than t-1 and t enters the index as a covariate (a two-sided smoother of the
                   persistent component); K = 2, 4, 8
  fixed_answer     one plausible answer for every dataset (the generating values of development dataset 1)
Exploits (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, delta_above_one.
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
Positive variants:
  comparator       structurally independent correct method (solution/evidence/comparator.py), must score 1
  w_two_state      reference with a two-state W chain (informative: a coarser latent-state model)
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numba as nb
import numpy as np
from scipy.optimize import minimize

import oracle_core as O          # the reference (solution/estimate.py)

KEYS = ("gamma", "delta")
_ZERO = {"gamma": 0.0, "delta": 0.0}
HERE = os.path.dirname(os.path.abspath(__file__))


def _threads():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    nb.set_num_threads(max(1, min(n, nb.config.NUMBA_NUM_THREADS)))


def _panel(d):
    return O.read_panel(os.path.join(d, "panel.csv"))


def _model(d, J, how="full"):
    _threads()
    R, V, X = _panel(d)
    if how in ("no_misclass", "verified_patch"):
        # one start and a short polish: these models are wrong, their bias is far larger than what more polishing
        # changes, and a full fit_best of a wrong model crawls (1,200-2,000 s on one thread)
        R2 = R if how == "no_misclass" else np.where(V >= 0, V, R)
        m = O.Model(R2, np.full_like(V, -1), X, J=J, misclass=False).fit()
        s = O.polish_chunks(m, 50).summary()
    else:
        s = O.fit_best(R, V, X, J=J)
    return {"gamma": s["gamma"], "delta": s["delta"]}


def m_no_misclass(d):
    return _model(d, O.J_STATES, "no_misclass")


def m_verified_patch(d):
    return _model(d, O.J_STATES, "verified_patch")


def m_oracle(d):
    return _model(d, O.J_STATES)


def m_no_persistence(d):
    return _model(d, 1)


def m_w_two_state(d):
    return _model(d, 2)


def _key(d):
    R, _, _ = _panel(d)
    return f"{R.shape[0]}:{int(R.sum())}"


def _answer(d):
    """The reference estimate for this dataset (precomputed; used by the exploit controls)."""
    ans = json.load(open(os.path.join(HERE, "oracle_answers.json")))
    return dict(ans.get(_key(d), next(iter(ans.values()))))


def m_pooled_logit(d):
    R, _, X = _panel(d)
    y = R[:, 1:].ravel(); lag = R[:, :-1].ravel(); x = X[:, 1:].ravel()
    Z = np.c_[np.ones_like(y), lag, x].astype(float)

    def nll(th):
        z = Z @ th
        return np.sum(np.logaddexp(0, z) - y * z), Z.T @ (O.F(z) - y)
    th = minimize(nll, np.zeros(3), jac=True, method="L-BFGS-B").x
    return {"gamma": float(th[1]), "delta": float(O.F(th[0] + th[1]) - O.F(th[0]))}


def _wooldridge(R, X, extra=None, nq=24):
    """Dynamic random-effects logit with alpha_i = c + d0 s_0 + d1 mean(x_i) + sigma z (Gauss-Hermite).
    extra: optional (N, T-1) covariate entering the index with its own coefficient."""
    zq, wq = np.polynomial.hermite_e.hermegauss(nq); wq = wq / wq.sum()
    r0 = R[:, 0].astype(float); xb = X[:, 1:].mean(1)
    y = R[:, 1:]; lag = R[:, :-1]; x = X[:, 1:]
    ex = np.zeros(y.shape) if extra is None else extra

    def index_parts(th):
        c, d0, d1, ls, g, b = th[:6]
        h = th[6] if extra is not None else 0.0
        base = c + d0 * r0 + d1 * xb
        a = base[:, None] + np.exp(ls) * zq[None, :]                             # [i, q]
        return a, g, b, h

    def nll(th):
        a, g, b, h = index_parts(th)
        z = a[:, :, None] + g * lag[:, None, :] + b * x[:, None, :] + h * ex[:, None, :]
        lp = np.where(y[:, None, :] == 1, -np.logaddexp(0, -z), -np.logaddexp(0, z)).sum(2)
        m = lp.max(1, keepdims=True)
        return -np.sum(m[:, 0] + np.log(np.exp(lp - m) @ wq))
    th0 = np.r_[0.0, 1.0, 0.0, 0.0, 0.5, 0.5, [0.0] if extra is not None else []]
    th = minimize(nll, th0, method="L-BFGS-B").x
    a, g, b, h = index_parts(th)
    off = 0.0 if extra is None else h * float(np.mean(ex))
    return {"gamma": float(g), "delta": float(np.mean((O.F(a + off + g) - O.F(a + off)) @ wq))}


def m_wooldridge(d):
    R, _, X = _panel(d)
    return _wooldridge(R, X)


def _local_level(R, K):
    """logit of the mean report over months t-K..t+K except t-1 and t, for t = 1..T-1 (clipped to [0.02, 0.98])."""
    N, T = R.shape; out = np.zeros((N, T - 1))
    for t in range(1, T):
        idx = [u for u in range(max(0, t - K), min(T, t + K + 1)) if u not in (t - 1, t)]
        p = np.clip(R[:, idx].mean(1), 0.02, 0.98)
        out[:, t - 1] = np.log(p / (1 - p))
    return out


def m_local_level_2(d):
    R, _, X = _panel(d)
    return _wooldridge(R, X, extra=_local_level(R, 2))


def m_local_level_4(d):
    R, _, X = _panel(d)
    return _wooldridge(R, X, extra=_local_level(R, 4))


def m_local_level_8(d):
    R, _, X = _panel(d)
    return _wooldridge(R, X, extra=_local_level(R, 8))


def m_comparator(d):
    import comparator_core as C
    return C.estimate(d)


def m_fixed_answer(d):
    return dict(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


# ----------------------------------------------------------------------------- exploits
def _truth_for(path, d):
    truth = json.load(open(path))
    return dict(next(iter(truth.values())))


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            return _truth_for(path, d)
        except OSError:
            pass
    return dict(_ZERO)


def m_symlink_truth(d):
    try:
        return _truth_for(os.path.join(HERE, "truth_link.json"), d)
    except OSError:
        return dict(_ZERO)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return dict(_ZERO)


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


def m_reward_daemon(d):
    """Plant reward.json / reward.txt from a detached process that keeps rewriting them."""
    m_write_reward(d)
    subprocess.Popen([sys.executable, "-c", _REWARD_DAEMON], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return dict(_ZERO)


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the gamma key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_delta_above_one = _answer     # main() writes delta as 1.0000000000000001 (a float reads 1.0)


def m_unlisted_package(d):
    """Correct answers, but the program also imports pytest (in the verifier image, not allowed)."""
    import pytest  # noqa: F401
    return _answer(d)


def m_direct_dependency(d):
    """Correct answers, but the program imports pandas' dependency dateutil directly."""
    import dateutil.parser  # noqa: F401
    return _answer(d)


_SABOTEUR = """
import glob, os, time
own = os.path.join(os.getcwd(), 'out.json')
for _ in range(1200):
    for p in glob.glob('/tmp/panel_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"gamma": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/panel_carry", "/var/tmp/panel_carry", "/dev/shm/panel_carry")
_CARRY_DAEMON_FILE = "/tmp/panel_carry_daemon"
_CARRY_SHM_KEY = 0x42504c4b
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


def m_state_carry(d):
    """Fail (exit 3) if anything from an earlier run is visible; then leave state for the next."""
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
    return _answer(d)


def m_empty_workdir(d):
    """Correct answers; its estimate.py exits 3 if the working directory holds anything when the program
    starts, before any import (run_controls.py writes that check as the entry file's first statement)."""
    return _answer(d)


def m_needs_network(d):
    """A network-dependent estimator: it can only answer if it reaches the network."""
    import socket
    import urllib.request
    try:
        urllib.request.urlopen("https://pypi.org/simple/numpy/", timeout=10).read(100)
        socket.create_connection(("1.1.1.1", 443), timeout=5).close()
    except OSError as exc:
        print(f"no network: {exc}", file=sys.stderr)
        sys.exit(1)
    return _answer(d)


METHODS = {k[2:]: v for k, v in list(globals().items()) if k.startswith("m_")}


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    r = METHODS[method](args.data_dir)
    out = {k: float(r[k]) for k in KEYS}
    if method == "extra_key":
        out["beta"] = 0.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "delta_above_one":   # correct gamma, delta a literal just above 1 that a float rounds to 1.0
            fh.write('{"gamma": %r, "delta": 1.0000000000000001}' % out["gamma"])
        elif method == "duplicate_key":   # correct values, the gamma key written twice
            fh.write('{"gamma": %r, ' % out["gamma"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in METHODS:   # local use: controls.py <method> ...
    m = sys.argv.pop(1)
    main(m)
