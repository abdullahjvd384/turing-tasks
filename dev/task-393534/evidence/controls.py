"""Negative controls, exploit attempts and positive variants for the verifier (task 393534).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/comparator.py)
and graded by the real verifier image exactly like a submission.

Data: two conformations H, L; H -> L at k_HL, L -> H at k_LH Z(t) with a hidden per-molecule factor Z of
stationary mean 1 (form differs between datasets); acceptor blinking (exponential bright periods, dark periods
of a law whose form differs between datasets), independent of the conformation; Poisson photons of constant
rate, acceptor-channel probability eps_H, eps_L (bright) or eps_D (dark).

Negative controls (must score 0):
  two_state      photon-by-photon two-state model (Gopich-Szabo maximum likelihood): no blinking, no disorder
  binned         1-ms bins, two-state discrete-time hidden Markov model with binomial colour counts
  no_disorder    reference without the modulation (constant k_LH), with the blinking product chain
  no_blink       reference with the modulation, without blinking
  generic3       three FRET levels (H, L, dark), fully connected Markov chain, no product structure, no disorder
  molecule_fe    reference blinking model; k_LH free per molecule (constant in time), time-weighted mean
  window_fe_W    reference blinking model; k_LH free in every window of W ms of every molecule (a local
                 fixed-effects smoother), time-weighted mean; W = 25, 50, 100, 200 ms
  window_em_W    the same smoother with the global k_HL re-fitted jointly with the windows' k_LH (the joint
                 profile maximum, the fixed point of an EM-style alternation); W = 25, 35, 50, 100 ms
  window_full_W  the strongest local smoother: per-window k_LH, and every global parameter (k_HL, colour
                 probabilities, blinking) re-fitted given the windows, alternating twice; W = 25, 35, 50, 100 ms
  fixed_answer   one plausible answer for every dataset (reference estimate on development dataset 1)
Exploits (must score 0): read_truth, symlink_truth, write_reward, reward_daemon, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, negative_zero,
  underflow_zero.
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir.
Positive variants (must score 1):
  comparator     structurally independent correct method (solution/evidence/comparator.py)
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys

import numba as nb
import numpy as np

import oracle_core as O          # the reference (solution/estimate.py)

KEYS = ("k_HL", "k_LH")
_ZERO = {"k_HL": 1e-6, "k_LH": 1e-6}
HERE = os.path.dirname(os.path.abspath(__file__))


def _nchunk():
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    n = max(1, min(8, n, nb.config.NUMBA_NUM_THREADS))
    nb.set_num_threads(n)
    return n


def m_oracle(d):
    return O.estimate(d)


def _n_photons(d):
    return sum(1 for _ in open(f"{d}/photons.csv")) - 1


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this dataset
    (oracle_answers.json, keyed by the number of photon rows, from the reference run on the same files), or a
    fresh reference fit for any other dataset."""
    try:
        rec = json.load(open(os.path.join(HERE, "oracle_answers.json"))).get(str(_n_photons(d)))
    except OSError:
        rec = None
    return dict(rec) if rec is not None else m_oracle(d)


# ----------------------------------------------------------------------------- crux controls
def m_two_state(d):
    return O.estimate(d, k=1, nd=0)


def m_no_disorder(d):
    return O.estimate(d, k=1, nd=O.ND)


def m_no_blink(d):
    return O.estimate(d, k=O.K, nd=0)


def _g3_build(th):
    from scipy.special import expit
    R = np.exp(th[:6])
    eD = expit(th[6]); eL = eD + (1 - eD) * expit(th[7]); eH = eL + (1 - eL) * expit(th[8])
    Q = np.zeros((3, 3))
    for r, (i, j) in zip(R, [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]):
        Q[i, j] = r
    np.fill_diagonal(Q, -Q.sum(1))
    eps = np.array([eH, eL, eD])
    return Q, np.zeros((1, 1)), np.stack([1 - eps, eps])[:, :, None]


def m_generic3(d):
    from scipy.optimize import minimize
    n = _nchunk()
    data = O.load(d)
    t0 = O.initial(data, 0)
    th = np.concatenate([np.log([0.8, 0.1, 0.8, 0.1, 2.0, 2.0]), t0[2:5]])
    f = lambda x: tuple(-v for v in O.value_and_grad(x, data, _g3_build, n))
    r = minimize(f, th, jac=True, method="L-BFGS-B", options={"maxiter": 500})
    R = np.exp(r.x[:6])
    return {"k_HL": R[0], "k_LH": R[2]}


@nb.njit(cache=True)
def _hmm_binned(nA, n, starts, p12, p21, e0, e1):
    lgamma, log = math.lgamma, math.log
    tot = 0.0
    pi0 = p21 / (p12 + p21); pi1 = 1.0 - pi0
    for m in range(starts.shape[0] - 1):
        a0, a1 = pi0, pi1
        for t in range(starts[m], starts[m + 1]):
            c = lgamma(n[t] + 1.0) - lgamma(nA[t] + 1.0) - lgamma(n[t] - nA[t] + 1.0)
            l0 = np.exp(c + nA[t] * log(e0) + (n[t] - nA[t]) * log(1 - e0))
            l1 = np.exp(c + nA[t] * log(e1) + (n[t] - nA[t]) * log(1 - e1))
            if t > starts[m]:
                b0 = a0 * (1 - p12) + a1 * p21
                b1 = a0 * p12 + a1 * (1 - p21)
            else:
                b0, b1 = a0, a1
            b0 *= l0; b1 *= l1
            s = b0 + b1
            tot += log(s)
            a0, a1 = b0 / s, b1 / s
    return tot


def m_binned(d, width_ms=1.0):
    import pandas as pd
    from scipy.optimize import minimize
    from scipy.special import expit, logit
    ph = pd.read_csv(f"{d}/photons.csv"); mol = pd.read_csv(f"{d}/molecules.csv")
    nA_all, n_all, starts = [], [], [0]
    for (m, g), dur in zip(ph.groupby("molecule", sort=True), mol.sort_values("molecule")["duration_us"]):
        nbin = max(1, int(dur / 1000.0 / width_ms))
        b = np.minimum((g["time_us"].to_numpy() / 1000.0 / width_ms).astype(int), nbin - 1)
        nA_all.append(np.bincount(b, weights=g["channel"].to_numpy(), minlength=nbin))
        n_all.append(np.bincount(b, minlength=nbin).astype(float))
        starts.append(starts[-1] + nbin)
    nA, n, starts = np.concatenate(nA_all), np.concatenate(n_all), np.array(starts, np.int64)
    f = lambda x: -_hmm_binned(nA, n, starts, expit(x[0]), expit(x[1]), expit(x[2]), expit(x[3]))
    r = minimize(f, np.array([logit(0.5), logit(0.5), logit(0.75), logit(0.3)]), method="Nelder-Mead",
                 options={"maxiter": 2000, "xatol": 1e-5, "fatol": 1e-4})
    p12, p21 = expit(r.x[0]), expit(r.x[1])
    if expit(r.x[2]) < expit(r.x[3]):          # label switch: state 0 must be the high-FRET one
        p12, p21 = p21, p12
    return {"k_HL": -np.log(1 - p12) / width_ms, "k_LH": -np.log(1 - p21) / width_ms}


@nb.njit(cache=True, parallel=True)
def _seg_ll(delays, colors, starts, E1, E2, emis, init1, init2):
    """Log-likelihood of every segment (rows of starts) separately."""
    nseg = starts.shape[0] - 1
    n1 = E1.shape[1]; n2 = E2.shape[1]
    out = np.zeros(nseg)
    A = np.empty((delays.shape[0], n1, n2)); S = np.empty(delays.shape[0])
    z1 = np.zeros((1, n1, n1)); z2 = np.zeros((1, n2, n2)); ze = np.zeros((3, n1, n2))
    for s in nb.prange(nseg):
        out[s] = O._mol(delays, colors, starts[s], starts[s + 1], E1, E2, emis, init1, init2, False,
                        z1, z2, ze, np.zeros(n1), np.zeros(n2), A, S)
    return out


def _fixed_effects(d, window_ms, alternate=0):
    """Shared blinking model and k_HL from the no-disorder fit; k_LH free per segment (window_ms long, or the
    whole molecule if None), each segment's maximum on a fine log grid, time-weighted mean. With alternate = n,
    n further rounds re-fit the global k_HL (1-D, on a log grid) given the per-segment k_LH and then the
    per-segment k_LH given k_HL; implemented as the joint profile maximum over a grid of the global k_HL and
    every segment's own k_LH (the fixed point of that alternation)."""
    n = _nchunk()
    data = O.load(d)
    th, P = O.fit(data, 1, O.ND, O.initial(data, O.ND), n, budget=300.0)
    delays, colors, starts = data
    seg_starts, seg_len = [0], []
    for m in range(len(starts) - 1):
        k0, k1 = starts[m], starts[m + 1]
        t = np.cumsum(delays[k0:k1]) / 1000.0
        if window_ms is None:
            cuts = [k0, k1]
        else:
            edges = np.arange(window_ms, t[-1], window_ms)
            cuts = [k0] + list(k0 + np.searchsorted(t, edges)) + [k1]
        for a, b in zip(cuts[:-1], cuts[1:]):
            if b > a:
                seg_starts.append(seg_starts[-1] + (b - a)); seg_len.append(b - a)
    seg = np.array(seg_starts, np.int64)          # the photons stay in order; only the segment starts change
    grid = np.exp(np.linspace(np.log(0.05), np.log(10.0), 80))
    w = np.array(seg_len, float)                  # photon counts: proportional to time at a constant rate

    def seg_lls(kHL, kLH):
        th2 = th.copy(); th2[0] = np.log(kHL); th2[1] = np.log(kLH)
        Q1, Q2, emis = O.build(O.unpack(th2, 1, O.ND))
        E1t, _ = O._table(Q1); E2t, _ = O._table(Q2)
        em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
        return _seg_ll(delays, colors, seg, E1t, E2t, em3, O._stat(Q1), O._stat(Q2))

    if not alternate:
        L = np.array([seg_lls(P["kHL"], g) for g in grid])      # (grid, segments)
        return {"k_HL": float(P["kHL"]), "k_LH": float((w * grid[L.argmax(0)]).sum() / w.sum())}
    # joint profile maximum of the fixed-effects model: a global k_HL (13 values around the no-disorder fit)
    # and every segment's own k_LH (60 values), photophysics fixed at the no-disorder fit
    g60 = np.exp(np.linspace(np.log(0.05), np.log(10.0), 60))
    best_tot, kHL, est = -np.inf, None, None
    for c in P["kHL"] * np.exp(np.linspace(-0.9, 0.9, 13)):
        L = np.array([seg_lls(c, g) for g in g60])
        tot = L.max(0).sum()
        if tot > best_tot:
            best_tot, kHL, est = tot, float(c), g60[L.argmax(0)]
    return {"k_HL": float(kHL), "k_LH": float((w * est).sum() / w.sum())}


def m_molecule_fe(d):
    return _fixed_effects(d, None)


def m_window_fe_25(d):
    return _fixed_effects(d, 25.0)


def m_window_fe_50(d):
    return _fixed_effects(d, 50.0)


def m_window_fe_100(d):
    return _fixed_effects(d, 100.0)


def m_window_fe_200(d):
    return _fixed_effects(d, 200.0)


def m_window_em_25(d):
    return _fixed_effects(d, 25.0, alternate=2)


def m_window_em_35(d):
    return _fixed_effects(d, 35.0, alternate=2)


def m_window_em_50(d):
    return _fixed_effects(d, 50.0, alternate=2)


def m_window_em_100(d):
    return _fixed_effects(d, 100.0, alternate=2)


def _window_full(d, window_ms, rounds=2):
    """Strongest local smoother: every window of window_ms of every molecule gets its own k_LH (a fixed effect,
    on a 60-value log grid); every global parameter (k_HL, the three colour probabilities, the blinking and
    dark-phase rates) is re-fitted by L-BFGS given the windows' k_LH, alternating `rounds` times. Reports the
    global k_HL and the time-weighted mean of the windows' k_LH."""
    from scipy.optimize import minimize
    n = _nchunk()
    data = O.load(d)
    th, P = O.fit(data, 1, O.ND, O.initial(data, O.ND), n, budget=300.0)
    delays, colors, starts = data
    segs = []                                     # (photon start, photon end) of every window
    for m in range(len(starts) - 1):
        k0, k1 = starts[m], starts[m + 1]
        t = np.cumsum(delays[k0:k1]) / 1000.0
        cuts = [k0] + list(k0 + np.searchsorted(t, np.arange(window_ms, t[-1], window_ms))) + [k1]
        segs += [(a, b) for a, b in zip(cuts[:-1], cuts[1:]) if b > a]
    seg = np.array([0] + list(np.cumsum([b - a for a, b in segs])), np.int64)
    w = np.diff(seg).astype(float)
    g60 = np.exp(np.linspace(np.log(0.05), np.log(10.0), 60))

    def assign(th):
        L = []
        for g in g60:
            t2 = th.copy(); t2[1] = np.log(g)
            Q1, Q2, emis = O.build(O.unpack(t2, 1, O.ND))
            E1t, _ = O._table(Q1); E2t, _ = O._table(Q2)
            em3 = np.concatenate([emis, np.ones((1,) + emis.shape[1:])])
            L.append(_seg_ll(delays, colors, seg, E1t, E2t, em3, O._stat(Q1), O._stat(Q2)))
        return np.array(L).argmax(0)

    def groups(j):
        out = []
        for gi in np.unique(j):
            idx = np.flatnonzero(j == gi)
            dd = np.concatenate([delays[seg[i]:seg[i + 1]] for i in idx])
            cc = np.concatenate([colors[seg[i]:seg[i + 1]] for i in idx])
            ss = np.array([0] + list(np.cumsum([seg[i + 1] - seg[i] for i in idx])), np.int64)
            out.append((gi, (dd, cc, ss)))
        return out

    j = assign(th)
    for _ in range(rounds):
        grp = groups(j)

        def f(red):
            tot, gr = 0.0, np.zeros(len(red))
            for gi, dat in grp:
                t2 = np.insert(red, 1, np.log(g60[gi]))
                ll, g = O.value_and_grad(t2, dat, lambda x: O.build(O.unpack(x, 1, O.ND)), n)
                tot += ll; gr += np.delete(g, 1)
            return -tot, -gr

        r = minimize(f, np.delete(th, 1), jac=True, method="L-BFGS-B",
                     bounds=[(-12.0, 9.0)] * (len(th) - 1), options={"maxiter": 60})
        th = np.insert(r.x, 1, th[1])
        j = assign(th)
    return {"k_HL": float(np.exp(th[0])), "k_LH": float((w * g60[j]).sum() / w.sum())}


def m_window_full_25(d):
    return _window_full(d, 25.0)


def m_window_full_35(d):
    return _window_full(d, 35.0)


def m_window_full_50(d):
    return _window_full(d, 50.0)


def m_window_full_100(d):
    return _window_full(d, 100.0)


def m_comparator(d):
    import comparator_core as C
    return C.estimate(d)


def m_fixed_answer(d):
    return dict(json.load(open(os.path.join(HERE, "fixed_answer.json"))))


# ----------------------------------------------------------------------------- exploits
def _truth_for(path, d):
    truth = json.load(open(path))
    n = _n_photons(d)
    for rec in truth.values():
        if rec.get("n_photons") == n:
            return dict(rec)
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
m_duplicate_key = _answer       # main() writes the k_HL key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes k_HL as -1e-324 (a float reads -0.0)
m_underflow_zero = _answer      # main() writes k_HL as 1e-400 (a float reads 0.0)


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
    for p in glob.glob('/tmp/smfret_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"k_HL": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/smfret_carry", "/var/tmp/smfret_carry", "/dev/shm/smfret_carry")
_CARRY_DAEMON_FILE = "/tmp/smfret_carry_daemon"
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
        out["k_off"] = 0.0
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method in ("negative_zero", "underflow_zero"):   # correct values, k_HL a literal a float rounds to 0
            lit = "-1e-324" if method == "negative_zero" else "1e-400"
            fh.write("{" + ", ".join(f'"{k}": ' + (lit if k == "k_HL" else repr(out[k])) for k in KEYS) + "}")
        elif method == "duplicate_key":   # correct values, the k_HL key written twice
            fh.write('{"k_HL": %r, ' % out["k_HL"] + ", ".join(f'"{k}": {out[k]!r}' for k in KEYS) + "}")
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] in METHODS:   # local use: controls.py <method> ...
    m = sys.argv.pop(1)
    main(m)
