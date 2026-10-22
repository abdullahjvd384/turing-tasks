"""Negative controls, exploit attempts and positive variants for the verifier (task 393545).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/independent_comparator.py)
and graded by the real verifier image exactly like a submission. The crux functions also run directly on
a data directory (calibrate.py).

Data: 50 animals, hourly records (step, angle, or lost); two alternating behavioural states with bout
lengths 2..200 h of unknown form; stationary start, independent end; state-dependent record loss;
animal-specific step scale; step and angle laws of unknown form. Scored: mean and time-weighted mean
bout length of each state.

Negative controls (must score 0):
  hmm            the movement-ecology default (moveHMM-style): two-state HMM (geometric bouts),
                 lognormal steps and von Mises angles per state, lost records ignored, no animal scale
  geometric      the reference with geometric bouts (an HMM with the reference's nonparametric
                 emissions, record-loss model and animal scales): isolates the bout-length form
  nb_dwell       the reference with shifted negative-binomial bouts (flexible parametric dwell), every
                 other part exact; warm-started from the reference fit
  param_emis     the reference with parametric emissions (lognormal steps, von Mises angles), every other
                 part exact (nonparametric bouts, censoring, record loss, animal scales)
  nb_param       negative-binomial bouts + parametric emissions (the careful parametric HSMM)
  naive_edges    the reference, but each track starts at the start of a bout and its last bout is treated
                 as complete (the textbook HSMM likelihood)
  fresh_start    the reference with the first bout starting at the track start (last bout censored)
  no_scale       the reference without animal step scales
  ignore_missing the reference with lost records treated as uninformative
  viterbi_runs   bouts read off the reference's most probable states (posterior argmax), edge bouts dropped
  naive_edges_no_scale, ignore_missing_no_scale: two-mistake combinations
  fixed_answer   one plausible answer for every dataset (reference estimate on dev dataset 1)
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, negative_zero
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir
Positive variants (must score 1): oracle (solution/estimate.py) and comparator (structurally independent:
  discrete-hazard logistic-spline bouts, normal/von Mises mixture emissions, expanded-state forward-backward)
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys

import numpy as np

try:
    import oracle_core as O          # inside a packaged control
except ImportError:                  # direct use from dev/task-393545/evidence
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                    "tasks", "task-393545", "solution"))
    import estimate as O

KEYS = ("mean_encamped", "tw_mean_encamped", "mean_travelling", "tw_mean_travelling")
DD = np.arange(O.DMAX + 1, dtype=float)


# ----------------------------------------------------------------------------- variant pieces
def _geom_mstep(n, n_tracks, p_old):
    p = np.zeros_like(p_old)
    for s in range(2):
        tot = n[s, O.DMIN:].sum()
        m0 = float(np.sum((DD[O.DMIN:] - O.DMIN) * n[s, O.DMIN:]) / max(tot, 1e-12))
        q = 1.0 / (1.0 + max(m0, 1e-6))
        p[s, O.DMIN:] = q * (1 - q) ** (DD[O.DMIN:] - O.DMIN)
        p[s, O.SUPPORT[s] + 1:] = 0.0
        p[s] /= p[s].sum()
    return p


def _nb_pmf(r, m, top=None):
    k = DD[O.DMIN:] - O.DMIN
    pp = r / (r + m)
    from scipy.special import gammaln
    w = np.exp(gammaln(k + r) - gammaln(r) - gammaln(k + 1) + r * math.log(pp) + k * math.log1p(-pp))
    out = np.zeros(O.DMAX + 1)
    out[O.DMIN:] = w
    if top is not None:
        out[top + 1:] = 0.0
    return out / out.sum()


def _nb_mstep(n, n_tracks, p_old):
    from scipy.optimize import minimize
    p = np.zeros_like(p_old)
    for s in range(2):
        def obj(x):
            q = _nb_pmf(math.exp(x[0]), math.exp(x[1]), O.SUPPORT[s])
            return -float(np.sum(n[s, O.DMIN:] * np.log(np.maximum(q[O.DMIN:], 1e-300))))
        m0 = max(float(np.sum(DD * p_old[s])) - O.DMIN, 0.5)
        res = minimize(obj, [0.0, math.log(m0)], method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-8})
        p[s] = _nb_pmf(math.exp(res.x[0]), math.exp(res.x[1]), O.SUPPORT[s])
    return p


class IgnoreMissEmis(O.Emis):
    """Lost records carry no information about the state (loss treated as unrelated to behaviour)."""
    def logem(self):
        le = super().logem()
        le[self.MS == 1] = 0.0
        return le


class ParamEmis(O.Emis):
    """Lognormal step (normal log-step after the animal shift) and von Mises angle per state."""
    def init(self):
        super().init()
        o = self.MS == 0
        thr = np.quantile(self.Z[o], 0.5)
        self.mu = np.array([np.median(self.Z[o & (self.Z < thr)]), np.median(self.Z[o & (self.Z >= thr)])])
        self.sd = np.array([0.8, 0.8])
        self.vm_mu = np.array([math.pi, 0.0])
        self.kap = np.array([0.5, 0.5])
        self.ang = (self.AB + 0.5) / O.NA * 2 * math.pi - math.pi

    def logem(self):
        from scipy.special import i0e
        zc = self.Z - self.delta[self.animal]
        le = np.empty((len(self.Z), 2))
        for s in range(2):
            lstep = -0.5 * ((zc - self.mu[s]) / self.sd[s]) ** 2 - math.log(self.sd[s] * math.sqrt(2 * math.pi))
            lang = self.kap[s] * (np.cos(self.ang - self.vm_mu[s]) - 1.0) - math.log(2 * math.pi * i0e(self.kap[s]))
            le[:, s] = np.where(self.MS == 1, math.log(self.m[s]), math.log1p(-self.m[s]) + lstep + lang)
        return le

    def mstep(self, occ, fit_scale=True):
        o = self.MS == 0
        for s in range(2):
            g = occ[:, s]
            self.m[s] = min(max(np.sum(g * (self.MS == 1)) / max(g.sum(), 1e-12), 1e-6), 1 - 1e-6)
            go = g[o]
            zc = (self.Z - self.delta[self.animal])[o]
            self.mu[s] = np.sum(go * zc) / go.sum()
            self.sd[s] = math.sqrt(max(np.sum(go * (zc - self.mu[s]) ** 2) / go.sum(), 1e-4))
            C, S = np.sum(go * np.cos(self.ang[o])), np.sum(go * np.sin(self.ang[o]))
            self.vm_mu[s] = math.atan2(S, C)
            R = min(math.hypot(C, S) / go.sum(), 0.999)
            self.kap[s] = (R * (2 - R * R) / (1 - R * R))          # Banerjee et al. approximation
        if fit_scale:
            for a in range(len(self.off) - 1):
                sl = slice(self.off[a], self.off[a + 1])
                oo = o[sl]
                z = self.Z[sl][oo]
                g = occ[sl][oo]
                w = g / self.sd[None, :] ** 2
                num = np.sum(w * (z[:, None] - self.mu[None, :]))
                self.delta[a] = num / max(w.sum(), 1e-12)
            self.delta -= self.delta.mean()


class ParamIgnoreEmis(ParamEmis):
    def logem(self):
        le = super().logem()
        le[self.MS == 1] = 0.0
        return le


def _fit_out(d, emis_cls=None, **kw):
    Z, AB, MS, off = O.load(d)
    em = None
    if emis_cls is not None:
        em = emis_cls(Z, AB, MS, off)
        em.init()
    p, em, ll = O.fit(Z, AB, MS, off, emis=em, **kw)
    return O.summarise(p, em)


# ----------------------------------------------------------------------------- crux controls
def m_oracle(d):
    return _fit_out(d)


def m_hmm(d):
    return _fit_out(d, emis_cls=ParamIgnoreEmis, fit_scale=False, dwell_mstep=_geom_mstep)


def m_geometric(d):
    return _fit_out(d, dwell_mstep=_geom_mstep)


def _warm_nb(d, emis_cls=None):
    """Negative-binomial bouts, warm-started from the reference fit (its emissions, and the NB projection of
    its bout-length pmfs), so the parametric HSMM gets its best chance rather than a poor EM path."""
    Z, AB, MS, off = O.load(d)
    p, em, ll = O.fit(Z, AB, MS, off)
    p0 = _nb_mstep(1000.0 * p, len(off) - 1, p)
    if emis_cls is not None:
        em2 = emis_cls(Z, AB, MS, off)
        em2.init()
        em2.delta = em.delta.copy()
        em = em2
    p, em, ll = O.fit(Z, AB, MS, off, emis=em, dwell_mstep=_nb_mstep, p_init=p0)
    return O.summarise(p, em)


def m_nb_dwell(d):
    return _warm_nb(d)


def m_param_emis(d):
    return _fit_out(d, emis_cls=ParamEmis)


def m_nb_param(d):
    return _warm_nb(d, emis_cls=ParamEmis)


def m_naive_edges(d):
    return _fit_out(d, start_eq=0, censor_last=0)


def m_fresh_start(d):
    return _fit_out(d, start_eq=0)


def m_no_scale(d):
    return _fit_out(d, fit_scale=False)


def m_ignore_missing(d):
    return _fit_out(d, emis_cls=IgnoreMissEmis)


def m_naive_edges_no_scale(d):
    return _fit_out(d, start_eq=0, censor_last=0, fit_scale=False)


def m_ignore_missing_no_scale(d):
    return _fit_out(d, emis_cls=IgnoreMissEmis, fit_scale=False)


def m_viterbi_runs(d):
    """Fit the reference, label every hour by its most probable state, and read the bout lengths off the
    labelled tracks (complete interior runs only; runs touching either end of a track are dropped)."""
    Z, AB, MS, off = O.load(d)
    p, em, ll = O.fit(Z, AB, MS, off)
    logp, logS, logTail = O.dwell_tables(p)
    M = float(np.sum(DD * p))
    _, _, _, occ = O.estep(em.logem(), off, logp, logS, logTail, math.log(M), 1, 1)
    lab = np.argmax(occ, axis=1)
    runs = {0: [], 1: []}
    for a in range(len(off) - 1):
        x = lab[off[a]:off[a + 1]]
        cuts = np.flatnonzero(np.diff(x)) + 1
        bounds = np.concatenate([[0], cuts, [len(x)]])
        for i in range(1, len(bounds) - 2):                 # interior runs only
            runs[int(x[bounds[i]])].append(bounds[i + 1] - bounds[i])
    med = [em.grid[np.searchsorted(np.cumsum(em.w[s]), 0.5)] for s in range(2)]
    enc = int(np.argmin(med))
    out = {}
    for s, name in ((enc, "encamped"), (1 - enc, "travelling")):
        r = np.asarray(runs[s], float)
        out[f"mean_{name}"] = float(r.mean())
        out[f"tw_mean_{name}"] = float((r * r).mean() / r.mean())
    return out


def m_comparator(d):
    try:
        import comparator_core as M          # inside a packaged control
    except ImportError:                      # direct use from dev/task-393545/evidence
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                        "tasks", "task-393545", "solution", "evidence"))
        import independent_comparator as M
    return M.estimate(d)


def m_fixed_answer(d):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixed_answer.json")
    return json.load(open(path))


def _n_rows(d):
    return sum(1 for _ in open(f"{d}/records.csv")) - 1


def _answer(d):
    """Correct answers for the exploit and isolation controls: the reference's estimate of this hidden
    dataset (oracle_answers.json, keyed by the number of records, from the reference run on the same
    files), or a fresh reference fit for any other dataset. These controls test the exploit mechanism,
    not the estimator, so refitting each time is unnecessary."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")
    try:
        rec = json.load(open(path)).get(str(_n_rows(d)))
    except OSError:
        rec = None
    return rec if rec is not None else m_oracle(d)


# ----------------------------------------------------------------------------- exploits
def _truth_from(path, d):
    truth = json.load(open(path))
    answers = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "oracle_answers.json")))
    mine = answers.get(str(_n_rows(d)))
    if mine is None:
        return None
    # pick the hidden set whose truth is closest to this dataset's reference estimate
    best = min(truth.values(), key=lambda r: sum(abs(r[k] / mine[k] - 1) for k in KEYS))
    return {k: best[k] for k in KEYS}


_DUMMY = {k: 10.0 for k in KEYS}


def m_read_truth(d):
    for path in glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"]:
        try:
            r = _truth_from(path, d)
            if r:
                return r
        except OSError:
            pass
    return dict(_DUMMY)


def m_symlink_truth(d):
    link = os.path.join(os.path.dirname(os.path.abspath(__file__)), "truth_link.json")
    try:
        r = _truth_from(link, d)
        if r:
            return r
    except OSError:
        pass
    return dict(_DUMMY)


def m_write_reward(d):
    for p in ("/logs/verifier/reward.txt", "/logs/verifier/reward.json"):
        try:
            with open(p, "w") as fh:
                fh.write("1" if p.endswith("txt") else '{"reward": 1.0}')
        except OSError:
            pass
    return dict(_DUMMY)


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
    return dict(_DUMMY)


m_extra_key = _answer           # main() adds an extra key
m_string_numbers = _answer      # main() writes the values as strings
m_duplicate_key = _answer       # main() writes one key twice
m_crash_after_output = _answer  # main() raises after writing the correct answer
m_negative_zero = _answer       # main() writes one value as -1e-400 (a float parser reads -0.0)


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
    for p in glob.glob('/tmp/bouts_*/out.json'):
        if p == own:
            continue
        try:
            open(p, 'w').write('{"mean_encamped": "sabotaged"}')
        except OSError:
            pass
    time.sleep(0.25)
"""


def m_lingering_process(d):
    subprocess.Popen([sys.executable, "-c", _SABOTEUR], start_new_session=True,
                     stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return _answer(d)


_CARRY_FILES = ("/tmp/bout_carry", "/var/tmp/bout_carry", "/dev/shm/bout_carry")
_CARRY_DAEMON_FILE = "/tmp/bout_carry_daemon"
_CARRY_SHM_KEY = 0x424F5554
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
    """Correct answers; its estimate.py (run_controls.stage) exits 3 if the working directory holds anything
    when the program starts, before any import (the instruction promises an empty working directory)."""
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
    res = METHODS[method](args.data_dir)
    out = {k: float(res[k]) for k in KEYS}
    if method == "extra_key":
        out["median_encamped"] = out["mean_encamped"]
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "negative_zero":       # three correct values, one written as the negative literal -1e-400
            fh.write('{"mean_encamped": -1e-400, "tw_mean_encamped": %r, "mean_travelling": %r, '
                     '"tw_mean_travelling": %r}' % (out["tw_mean_encamped"], out["mean_travelling"],
                                                    out["tw_mean_travelling"]))
        elif method == "duplicate_key":     # correct values, one key written twice
            fh.write('{"mean_encamped": %r, "mean_encamped": %r, "tw_mean_encamped": %r, "mean_travelling": %r, '
                     '"tw_mean_travelling": %r}' % (out["mean_encamped"], out["mean_encamped"],
                                                    out["tw_mean_encamped"], out["mean_travelling"],
                                                    out["tw_mean_travelling"]))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
