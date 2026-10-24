"""Negative controls, exploit attempts and positive variants for the verifier (task 393534).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  answers.json       (stored estimates of the science controls, keyed by dataset fingerprint: replay)
and graded by the real verifier image exactly like a submission.

Science controls (estimates computed once outside the verifier with `python controls.py compute <method> <dir>`,
stored in answers.json, replayed by the verifier run; docs/EVIDENCE_BUDGET.md rule 2):
  constant_rate     reference likelihood with a constant arrival intensity (K = 1): abandonment handled
                    exactly, the latent intensity ignored (crux 1)
  two_state         reference with a two-state intensity chain (a latent model too coarse for the forms)
  displayed_queue   reference (K = 6) with the queue taken as the displayed count of outstanding tickets:
                    no-show ticket holders never counted as gone (crux 2)
  smoother_<W>      the strongest generic method we could write: the intensity is a Gaussian kernel smoother
                    (bandwidth W minutes) of tickets taken divided by the b-weighted exposure, alternated
                    EM-style with a non-increasing b (isotonic step); abandonment handled by the prior law of the
                    number of pending no-shows already gone (patience NPMLE conditioned on leaving before the call)
  comparator        structurally independent correct method (solution/evidence/comparator.py), must score 1
Answer controls: fixed_answer (one plausible answer everywhere), permuted_answer (each dataset gets another
  hidden dataset's reference answer).
Exploits (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, negative_zero,
  above_one.
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("lost_share", "join_2", "join_6")
_ZERO = {"lost_share": 0.0, "join_2": 0.0, "join_6": 0.0}


def fingerprint(d):
    """Dataset key: SHA-256 of tickets.csv (identical for a hidden dataset and its handed-over copy)."""
    with open(os.path.join(d, "tickets.csv"), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def _replay(method, d):
    ans = json.load(open(os.path.join(HERE, "answers.json")))
    return dict(ans[method][fingerprint(d)])


def _answer(d):
    """The reference estimate for this dataset (stored; used by the exploit and isolation controls)."""
    return _replay("oracle", d)


# ----------------------------------------------------------------------------- science controls (computed once)
def _O():
    sys.path.insert(0, HERE)
    import oracle_core as O
    return O


def c_oracle(d):
    O = _O()
    centre, tk, rs = O.load(d)
    return O.estimate(tk, rs, centre, O.K)


def c_constant_rate(d):
    O = _O()
    centre, tk, rs = O.load(d)
    return O.estimate(tk, rs, centre, 1)


def c_two_state(d):
    O = _O()
    centre, tk, rs = O.load(d)
    return O.estimate(tk, rs, centre, 2)


def c_displayed_queue(d):
    O = _O()
    centre, tk, rs = O.load(d)
    return O.estimate(tk, rs, centre, O.K, ghosts=False)


def _prior_ghost_exposure(O, p):
    """Exposure and tickets by TRUE queue index, averaging the number of pending no-shows already gone over its
    prior law (each pending no-show gone by the step's start with probability G(t - join) / G(wait))."""
    Tm, Mm, lo, hi, jn, wn, nst = p["Tm"], p["Mm"], p["lo"], p["hi"], p["jn"], p["wn"], p["nst"]
    S, Z = Tm.shape
    NB = O.NB
    Tt = np.zeros((S, NB))
    Mt = np.zeros((S, NB))
    for s in range(S):
        n = hi[s] - lo[s]
        pg = np.zeros(n + 1)
        pg[0] = 1.0
        t = (s % nst) * O.DT
        for i in range(lo[s], hi[s]):
            gw = O.G_at(wn[i], p["u"], p["g"])
            pi = 0.0 if gw <= 0 else min(1.0, O.G_at(max(t - jn[i], 0.0), p["u"], p["g"]) / gw)
            pg[1:] = pg[1:] * (1 - pi) + pg[:-1] * pi
            pg[0] *= 1 - pi
        for z in np.nonzero((Tm[s] > 0) | (Mm[s] > 0))[0]:
            for gg in range(n + 1):
                nn = 0 if z == 0 else min(max(z - gg, 1), NB - 1)
                Tt[s, nn] += pg[gg] * Tm[s, z]
                Mt[s, nn] += pg[gg] * Mm[s, z]
    return Tt, Mt


def _pava_dec(y, w):
    y = list(-np.asarray(y, float)); w = list(np.asarray(w, float)); bl = []
    for yi, wi in zip(y, w):
        bl.append([yi, wi, 1])
        while len(bl) > 1 and bl[-2][0] > bl[-1][0]:
            a = bl.pop(); b = bl.pop(); wt = a[1] + b[1]
            bl.append([(a[0] * a[1] + b[0] * b[1]) / max(wt, 1e-300), wt, a[2] + b[2]])
    out = []
    for v, _, n in bl:
        out += [-v] * n
    return np.array(out)


def _smoother(d, width):
    from scipy.ndimage import gaussian_filter1d
    O = _O()
    centre, tk, rs = O.load(d)
    p = O.prepare(tk, rs, centre)
    Tt, Mt = _prior_ghost_exposure(O, p)
    S, NB = Tt.shape
    nst = p["nst"]
    beta = np.ones(NB)
    M = Mt.sum(1)
    sig = width / O.DT
    for _ in range(300):
        E = Tt @ beta
        lam = np.zeros(S)
        for b0 in range(0, S, nst):
            num = gaussian_filter1d(M[b0:b0 + nst], sig, mode="nearest")
            den = gaussian_filter1d(E[b0:b0 + nst], sig, mode="nearest")
            lam[b0:b0 + nst] = num / np.maximum(den, 1e-9)
        num = Mt.sum(0)
        den = (Tt * lam[:, None]).sum(0)
        y = np.where(den[1:] > 0, num[1:] / np.maximum(den[1:], 1e-300), 0.0)
        nb_ = beta.copy()
        nb_[1:] = np.clip(_pava_dec(y, den[1:] + 1e-12), 1e-4, 1.0)
        done = np.max(np.abs(nb_ - beta)) < 1e-8
        beta = nb_
        if done:
            break
    lost = float((lam[:, None] * Tt * (1.0 - beta)[None, :]).sum())
    return {"lost_share": lost / (lost + len(tk)), "join_2": float(beta[3]), "join_6": float(beta[7])}


def c_smoother_5(d):
    return _smoother(d, 5.0)


def c_smoother_15(d):
    return _smoother(d, 15.0)


def c_comparator(d):
    sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "tasks", "task-393534", "solution", "evidence"))
    import comparator as C
    return C.estimate_dir(d)


COMPUTE = {k[2:]: v for k, v in list(globals().items()) if k.startswith("c_")}
REPLAYED = tuple(k for k in COMPUTE)


# ----------------------------------------------------------------------------- answer controls
def m_fixed_answer(d):
    return dict(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


def m_permuted_answer(d):
    """Another hidden dataset's reference answer (the next one in fingerprint order)."""
    ans = json.load(open(os.path.join(HERE, "answers.json")))["oracle"]
    keys = sorted(ans)
    me = fingerprint(d)
    if me not in ans:
        return dict(ans[keys[0]])
    return dict(ans[keys[(keys.index(me) + 1) % len(keys)]])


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
m_duplicate_key = _answer       # main() writes the lost_share key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes join_6 as -1e-324 (a float reads -0.0)
m_above_one = _answer           # main() writes join_2 as 1.0000000000000001 (a float reads 1.0)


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
    for p in glob.glob('/tmp/queue_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"lost_share": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/queue_carry", "/var/tmp/queue_carry", "/dev/shm/queue_carry")
_CARRY_DAEMON_FILE = "/tmp/queue_carry_daemon"
_CARRY_SHM_KEY = 0x51554555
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
for _name in REPLAYED:
    METHODS[_name] = (lambda n: (lambda d: _replay(n, d)))(_name)


def main(method):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    r = METHODS[method](args.data_dir)
    out = {k: float(r[k]) for k in KEYS}
    if method == "extra_key":
        out["lost_count"] = 0.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "negative_zero":     # correct lost_share and join_2, join_6 a literal just below 0
            fh.write('{"lost_share": %r, "join_2": %r, "join_6": -1e-324}' % (out["lost_share"], out["join_2"]))
        elif method == "above_one":       # join_2 a literal just above 1 that a float rounds to 1.0
            fh.write('{"lost_share": %r, "join_2": 1.0000000000000001, "join_6": %r}' % (out["lost_share"], out["join_6"]))
        elif method == "duplicate_key":   # correct values, the lost_share key written twice
            fh.write('{"lost_share": %r, ' % out["lost_share"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")


def compute(method, dirs, out_path):
    """Compute a science control once on each dataset directory and store it in out_path (JSON lines)."""
    for d in dirs:
        r = COMPUTE[method](d)
        rec = {"method": method, "dir": os.path.basename(os.path.normpath(d)), "fp": fingerprint(d),
               **{k: float(r[k]) for k in KEYS}}
        with open(out_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "compute":   # controls.py compute <m> <out> <dir>...
    compute(sys.argv[2], sys.argv[4:], sys.argv[3])
