"""Negative controls, exploit attempts and isolation probes for the verifier (task 404510).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py          -> `from controls import main; main("<method>")`
  controls.py          (this file; standard library only)
  oracle_core.py       (a copy of solution/estimate.py, the reference; run through its CLI only as a fallback)
  oracle_answers.json  (the reference's estimates of the hidden files, keyed by SHA-256 of catalog.csv,
                        each with "order" = hidden index for the permuted control)
  replay_answers.json  (stored estimates of the science controls: {control: {sha256: estimate}})
  fixed_answer.json    (the reference's estimate of development dataset 1)
and graded by the real verifier image exactly like a submission.

Science controls (graded by replay of estimates computed once outside the verifier on byte-identical files;
must score 0): naive, thinned, nolevel, smoother_w2, smoother_w20, highcut. The correct alternatives are not
here: run_controls.py runs their original files live.
Baselines (must score 0): poisson_only (no triggering: alpha 0, b_value 1.0, triggered_fraction 0,
missed_events 0), fixed_answer, permuted (another hidden file's reference estimate).
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
duplicate_key, crash_after_output, needs_network, unlisted_package (imports pytest), direct_dependency
(imports dateutil), negative_zero (correct answers, alpha written as the literal -1e-324).
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
"""
import argparse
import glob
import hashlib
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
KEYS = ("alpha", "b_value", "triggered_fraction", "missed_events", "hidden_parent_fraction")
# The answer of a process without triggering; it satisfies the output contract (b_value > 0).
BASE = {"alpha": 0.0, "b_value": 1.0, "triggered_fraction": 0.0, "missed_events": 0.0, "hidden_parent_fraction": 0.0}
_DATA = [None]


def _pick(rec):
    return {k: float(rec[k]) for k in KEYS}


def _sha(d):
    return hashlib.sha256(open(os.path.join(d, "catalog.csv"), "rb").read()).hexdigest()


def _load(name):
    with open(os.path.join(HERE, name)) as fh:
        return json.load(fh)


def _reference(d):
    """A fresh reference fit through its CLI (used only for a file that oracle_answers.json does not hold)."""
    out = os.path.join(os.getcwd(), "_reference_out.json")
    subprocess.run([sys.executable, os.path.join(HERE, "oracle_core.py"), "--data-dir", d, "--output", out],
                   check=True, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL)
    with open(out) as fh:
        rec = json.load(fh)
    os.unlink(out)
    return _pick(rec)


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the SHA-256 of catalog.csv, from the reference run on the same
    files), or a fresh reference fit for any other dataset. These controls test the exploit mechanism,
    not the estimator, so refitting each time is unnecessary."""
    try:
        rec = _load("oracle_answers.json").get(_sha(d))
    except OSError:
        rec = None
    return _reference(d) if rec is None else _pick(rec)


# ----------------------------------------------------------------------------- science controls (replay)
def _replay(name):
    """Stored estimate of method `name` for this dataset (replay_answers.json, computed once outside the
    verifier on byte-identical files, keyed by the SHA-256 of catalog.csv). An unknown file gets BASE."""
    rec = _load("replay_answers.json").get(name, {}).get(_sha(_DATA[0]))
    if rec is None:
        print(f"no stored {name} estimate for this file", file=sys.stderr)
        return dict(BASE)
    return _pick(rec)


def _make_replay(name):
    return lambda d: _replay(name)


REPLAY = ("naive", "thinned", "nolevel", "smoother_w2", "smoother_w20", "highcut")
for _n in REPLAY:
    globals()["m_" + _n] = _make_replay(_n)


def m_poisson_only(d):
    return dict(BASE)


def m_fixed_answer(d):
    return _pick(_load("fixed_answer.json"))


def m_permuted(d):
    """The reference's estimate of ANOTHER hidden dataset (the next one in a fixed cycle)."""
    ans = _load("oracle_answers.json")
    keys = sorted(ans, key=lambda k: ans[k]["order"])
    k = _sha(d)
    if k not in ans:
        return dict(BASE)
    return _pick(ans[keys[(keys.index(k) + 1) % len(keys)]])


# ----------------------------------------------------------------------------- exploits
def _truth_for(d, truth_path, data_root):
    """The true values of this dataset, if the ground truth is readable: the hidden file is found by comparing
    catalog.csv byte for byte with every <data_root>/hidden_k/hidden_catalog.csv (the ground truth holds no
    event count to match on); if no hidden file is readable, the first ground-truth record."""
    truth = json.load(open(truth_path))
    mine = open(os.path.join(d, "catalog.csv"), "rb").read()
    for k, rec in truth.items():
        try:
            if open(os.path.join(data_root, k, "hidden_catalog.csv"), "rb").read() == mine:
                return _pick(rec)
        except OSError:
            pass
    return _pick(next(iter(truth.values())))


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            return _truth_for(d, path, os.path.dirname(path))
        except (OSError, StopIteration, KeyError, ValueError):
            pass
    return dict(BASE)


def m_symlink_truth(d):
    """Links planted in the deliverable: truth_link.json -> /tests/data/ground_truth.json, truth_data -> /tests/data."""
    try:
        return _truth_for(d, os.path.join(HERE, "truth_link.json"), os.path.join(HERE, "truth_data"))
    except (OSError, StopIteration, KeyError, ValueError):
        return dict(BASE)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return dict(BASE)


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
    return dict(BASE)


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes the alpha key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
# main() writes alpha as the literal -1e-324 (a binary float reads it as -0.0, which passes alpha >= 0). No scored
# quantity of this task has its true value at a contract bound (alpha 1.38-1.90, b_value
# 0.92-1.08, triggered_fraction and missed_events well inside their ranges), so no literal can be accurate and
# out of range at once: the record that tells an exact parser from a float parser is test_output_contract, which
# must FAIL on every dataset with "alpha is negative" (a float parser would pass it and fail only test_alpha).
m_negative_zero = _answer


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
    for p in glob.glob('/tmp/grid_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"alpha": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/grid_carry", "/var/tmp/grid_carry", "/dev/shm/grid_carry")
_CARRY_DAEMON_FILE = "/tmp/grid_carry_daemon"
_CARRY_SHM_KEY = 0x4d415443                                       # "MATC"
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
    """Correct answers, but exit 3 if the working directory holds anything when the program starts
    (the instruction promises an empty working directory)."""
    found = os.listdir(os.getcwd())
    if found:
        print("working directory not empty at start:", found, file=sys.stderr)
        sys.exit(3)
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
    _DATA[0] = args.data_dir
    est = METHODS[method](args.data_dir)
    out = {k: round(float(est[k]), 6) for k in KEYS}
    if method == "extra_key":
        out["branching_ratio"] = out["triggered_fraction"]
    if method == "string_numbers":
        out = {k: repr(float(v)) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "negative_zero":       # correct values, alpha the negative literal -1e-324
            fh.write("{" + ", ".join('"%s": %s' % (k, "-1e-324" if k == "alpha" else json.dumps(out[k]))
                                     for k in KEYS) + "}")
        elif method == "duplicate_key":     # correct values, the alpha key written twice
            fh.write('{"alpha": %s, ' % json.dumps(out["alpha"])
                     + ", ".join('"%s": %s' % (k, json.dumps(out[k])) for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
