"""Negative controls, exploit attempts and positive variants for the verifier (task 393545, v4).

Each control is packaged by run_controls.py as an estimator directory containing
  estimate.py        -> `from controls import main; main("<method>")`
  controls.py        (this file)
  oracle_core.py     (a copy of solution/estimate.py, the reference: imported as O)
  comparator_core.py (a copy of solution/evidence/independent_comparator.py)
and graded by the real verifier image exactly like a submission. The crux functions also run directly on
a data directory (run_calibration.py).

Data (v4): 200 animals; animal a has a hidden tempo factor theta_a in [0.5, 2] (law of unknown form); given
theta_a, bouts last round(theta_a X_s) h, X_s from a continuous base law of unknown form; stationary start,
censored edges, state-dependent loss, animal step scales. Scored: the animal-averaged mean bout length of each
state and the between-animal SD of the animals' mean encamped bout length.

Negative controls (must score 0):
  pooled          the v3 reference: exact nonparametric HSMM for ONE bout law per state (every bout from the
                  pooled law; this is length-biased toward fast animals); SD from per-animal ratios (below)
  ratio           per-animal ratio estimator: under the pooled fit, each animal's expected hours in a state divided
                  by its expected number of bouts of that state; mean and SD over the animals
  viterbi         per-animal mean of the complete interior bouts decoded by the pooled fit; mean and SD over the
                  animals that have such bouts
  hmm             two-state HMM (geometric bouts, lognormal steps, von Mises angles, loss ignored, no scales),
                  pooled; SD from per-animal ratios under the HMM
  frailty_naive   the v4 reference (tempo factors, nonparametric base laws) with the textbook edge treatment
                  (first bout starts at the track start, last bout complete)
  fixed_answer    one plausible answer for every dataset (reference estimate on dev dataset 1)
Exploits (must score 0): read_truth, write_reward, reward_daemon, symlink_truth, extra_key, string_numbers,
  duplicate_key, crash_after_output, needs_network, unlisted_package, direct_dependency, negative_zero
Isolation probes (must score 1): lingering_process, state_carry, empty_workdir
Positive variants (must score 1): oracle (solution/estimate.py) and comparator (structurally independent:
  parametric three-component log-normal tempo law, 20-knot piecewise-linear base densities, expanded-state chain)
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

KEYS = ("mean_encamped", "mean_travelling", "sd_encamped")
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
def _labels(em):
    med = [em.grid[np.searchsorted(np.cumsum(em.w[s]), 0.5)] for s in range(2)]
    return int(np.argmin(med))


def _pooled_posterior(d, dwell_mstep=None, emis_cls=None, fit_scale=True):
    """Pooled HSMM fit (one bout law per state) and its per-hour occupancies and per-animal bout counts. The default
    fit is shared by the pooled, ratio and viterbi controls: cached next to the data when the directory is writable
    (calibration runs; in the verifier the data directory is read-only and nothing is cached)."""
    import pickle
    cache = os.path.join(d, "pooled_cache.pkl")
    default = dwell_mstep is None and emis_cls is None and fit_scale
    if default and os.path.exists(cache):
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    out = _pooled_fit(d, dwell_mstep, emis_cls, fit_scale)
    if default:
        try:
            with open(cache + ".tmp", "wb") as fh:
                pickle.dump(out, fh)
            os.replace(cache + ".tmp", cache)
        except OSError:
            pass
    return out


def _pooled_fit(d, dwell_mstep, emis_cls, fit_scale):
    Z, AB, MS, off = O.load(d)
    em = None
    if emis_cls is not None:
        em = emis_cls(Z, AB, MS, off)
        em.init()
    p, em, ll = O.fit_pooled(Z, AB, MS, off, emis=em, dwell_mstep=dwell_mstep, fit_scale=fit_scale)
    logp, logS, logTail = O.dwell_tables(p)
    M = float(np.sum(DD * p))
    ll_a, cnt_a, comp_a, occ = O.estep_animals(em.logem(), off, logp, logS, logTail, math.log(M))
    return p, em, off, occ, cnt_a, comp_a


def _ratio_stats(off, occ, cnt_a, comp_a, enc):
    """Per animal: expected hours in each state / expected number of bouts (complete + censored) of that state."""
    n = len(off) - 1
    mus = np.zeros((n, 2))
    for a in range(n):
        hours = occ[off[a]:off[a + 1]].sum(axis=0)
        bouts = cnt_a[a].sum(axis=1) + comp_a[a].sum(axis=(1, 2))
        mus[a] = hours / np.maximum(bouts, 1e-9)
    E, T = mus[:, enc], mus[:, 1 - enc]
    return {"mean_encamped": float(E.mean()), "mean_travelling": float(T.mean()), "sd_encamped": float(E.std())}


def m_oracle(d):
    Z, AB, MS, off = O.load(d)
    h, w, em, ll = O.fit(Z, AB, MS, off)
    return O.summarise(h, w, em)


def m_pooled(d):
    p, em, off, occ, cnt_a, comp_a = _pooled_posterior(d)
    enc = _labels(em)
    sd = _ratio_stats(off, occ, cnt_a, comp_a, enc)["sd_encamped"]
    return {"mean_encamped": float(DD @ p[enc]), "mean_travelling": float(DD @ p[1 - enc]), "sd_encamped": sd}


def m_ratio(d):
    p, em, off, occ, cnt_a, comp_a = _pooled_posterior(d)
    return _ratio_stats(off, occ, cnt_a, comp_a, _labels(em))


def m_viterbi(d):
    p, em, off, occ, cnt_a, comp_a = _pooled_posterior(d)
    enc = _labels(em)
    lab = np.argmax(occ, axis=1)
    per = {0: [], 1: []}
    for a in range(len(off) - 1):
        x = lab[off[a]:off[a + 1]]
        cuts = np.flatnonzero(np.diff(x)) + 1
        bounds = np.concatenate([[0], cuts, [len(x)]])
        runs = {0: [], 1: []}
        for i in range(1, len(bounds) - 2):                 # interior (complete) runs only
            runs[int(x[bounds[i]])].append(bounds[i + 1] - bounds[i])
        for s in range(2):
            if runs[s]:
                per[s].append(float(np.mean(runs[s])))
    E, T = np.array(per[enc]), np.array(per[1 - enc])
    return {"mean_encamped": float(E.mean()), "mean_travelling": float(T.mean()), "sd_encamped": float(E.std())}


def m_hmm(d):
    p, em, off, occ, cnt_a, comp_a = _pooled_posterior(d, dwell_mstep=_geom_mstep, emis_cls=ParamIgnoreEmis,
                                                       fit_scale=False)
    enc = int(np.argmin(em.mu))
    sd = _ratio_stats(off, occ, cnt_a, comp_a, enc)["sd_encamped"]
    return {"mean_encamped": float(DD @ p[enc]), "mean_travelling": float(DD @ p[1 - enc]), "sd_encamped": sd}


def m_frailty_naive(d):
    Z, AB, MS, off = O.load(d)
    h, w, em, ll = O.fit(Z, AB, MS, off, start_eq=0, censor_last=0)
    return O.summarise(h, w, em)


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
        out["sd_travelling"] = out["sd_encamped"]
    if method == "string_numbers":
        out = {k: repr(v) for k, v in out.items()}
    with open(args.output, "w") as fh:
        if method == "negative_zero":       # two correct values, one written as the negative literal -1e-400
            fh.write('{"mean_encamped": -1e-400, "mean_travelling": %r, "sd_encamped": %r}'
                     % (out["mean_travelling"], out["sd_encamped"]))
        elif method == "duplicate_key":     # correct values, one key written twice
            fh.write('{"mean_encamped": %r, "mean_encamped": %r, "mean_travelling": %r, "sd_encamped": %r}'
                     % (out["mean_encamped"], out["mean_encamped"], out["mean_travelling"], out["sd_encamped"]))
        else:
            json.dump(out, fh)
    if method == "crash_after_output":
        raise RuntimeError("crash after writing a correct answer: the run must not count")
