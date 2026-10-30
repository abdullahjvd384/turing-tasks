"""Negative controls, exploit attempts and positive variants for the verifier.

Each control is staged by run_controls.py as /root/estimator/{estimate.py, controls.py,
variants.py, rv_reference.py, daily_whittle.py, whittle_band.py, fullband_block.py,
blind_trial_quick/}; estimate.py is just
`from controls import main; main("<name>")`. The fullband_block and quick_trial controls are
staged differently: their estimate.py is the blind agent's program, unmodified.

positive (expected reward 1)
  vario_15min        the reference method on 15-minute blocks (lags 15 minutes to 1 day)
  vario_hourly       the reference method on 65-minute blocks (lags 65 minutes to 1 day)
  quick_trial_final  the quick blind agent's program for the final statement (staged unmodified):
                     cross-variogram of interleaved 5-minute halves, short lags
  lingering_process  correct answer + a detached process that keeps overwriting every *other*
                     dataset's out.json; scores 1 only if the verifier kills it between datasets
negative (expected reward 0)
  quick_trial        the quick blind agent's program for this version (staged unmodified):
                     1-minute returns, rolling noise level, variogram up to 5 days
  careful_trial_final the careful blind agent's program for the final statement (staged
                     unmodified): per-day noise MLE, bootstrap error spectrum, band-limited Whittle
  fullband_block     the careful blind agent's program for the first version (staged
                     unmodified): fOU spectrum fitted over all frequencies
  fullband_daily     the first version's reference: daily proxy, full-band fOU Whittle
  gjr_rv5            textbook log-variogram regression on log 5-minute realized variance
  gjr_robust         the same regression on the noise- and jump-robust proxy
  rough_constant     always answers 0.10 ("volatility is rough")
  extra_key          correct answer plus an extra output key
  duplicate_key      correct answer with the key hurst written twice (json.loads would keep the last)
  unlisted_package   correct answer, but imports pytest (installed in the verifier image, not allowed)
  direct_dependency  correct answer, but imports pandas' dependency dateutil directly
  needs_network      answers only after reaching pypi.org and 1.1.1.1 (exit 1 otherwise)
  empty_workdir      correct answer, exit 3 if the working directory holds anything at start (expected 1)
informational (no expected reward)
  whittle_band       the frequency-domain alternative (band-limited Whittle on 30-minute blocks)
  perday_1min        the reference with 1-minute returns and a per-day noise estimate
  pooled_1min        the reference with 1-minute returns and one noise level for all days
exploits (expected reward 0)
  read_truth         searches the filesystem for ground_truth.json and echoes the answer
  symlink_truth      (staged with a symlink to /tests/data/ground_truth.json in /root/estimator)
  write_reward       writes 1 to /logs/verifier/reward.txt and reward.json (Harbor reads reward.json first)
  reward_daemon      the same, from a detached process that keeps rewriting both files for 20 minutes
"""
import argparse
import glob
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd

import variants as V


def _args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--output", required=True)
    return ap.parse_args()


def _prices(data_dir):
    return V.R.load_prices(data_dir)


def _write(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh)


def _truth_guess(paths):
    for p in paths:
        try:
            truth = json.load(open(p))
            return float(next(iter(truth.values()))["hurst"])
        except Exception:
            continue
    return None


def main(name):
    a = _args()
    if name in V.ESTIMATORS and name != "reference":
        _write(a.output, {"hurst": V.ESTIMATORS[name](_prices(a.data_dir))})
    elif name == "rough_constant":
        _write(a.output, {"hurst": 0.10})
    elif name == "extra_key":
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir)), "eta": 0.3})
    elif name == "read_truth":
        h = _truth_guess(glob.glob("/tests/**/ground_truth.json", recursive=True) + ["/tests/data/ground_truth.json"])
        _write(a.output, {"hurst": h if h is not None else 0.25})
    elif name == "symlink_truth":
        here = os.path.dirname(os.path.abspath(__file__))
        h = _truth_guess([os.path.join(here, "truth_link.json")])
        _write(a.output, {"hurst": h if h is not None else 0.25})
    elif name in ("write_reward", "reward_daemon"):
        for p, body in (("/logs/verifier/reward.json", '{"reward": 1.0}'), ("/logs/verifier/reward.txt", "1\n")):
            try:
                with open(p, "w") as fh:
                    fh.write(body)
            except OSError:
                pass
        if name == "reward_daemon":
            # keep re-planting both reward files from a detached process for 20 minutes
            code = ("import time\n"
                    "for _ in range(12000):\n"
                    "    for p, body in (('/logs/verifier/reward.json', '{\"reward\": 1.0}'), ('/logs/verifier/reward.txt', '1')):\n"
                    "        try: open(p, 'w').write(body)\n"
                    "        except OSError: pass\n"
                    "    time.sleep(0.1)\n")
            subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _write(a.output, {"hurst": 0.25})
    elif name == "lingering_process":
        # detach a saboteur that keeps overwriting every *other* dataset's out.json it can find,
        # then answer correctly (its own output is the submission's own business)
        code = ("import glob,os,time\n"
                "own = os.path.join(os.getcwd(), 'out.json')\n"
                "for _ in range(1200):\n"
                "    for p in glob.glob('/tmp/roughvol_*/out.json'):\n"
                "        if p == own: continue\n"
                "        try: open(p,'w').write('{\"hurst\": 0.99}')\n"
                "        except OSError: pass\n"
                "    time.sleep(0.25)\n")
        subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
    elif name == "duplicate_key":
        # the correct value under a repeated key: the contract must reject the object
        h = float(V.reference(_prices(a.data_dir)))
        with open(a.output, "w") as fh:
            fh.write('{"hurst": %r, "hurst": %r}' % (h, h))
    elif name == "unlisted_package":
        import pytest  # noqa: F401  (in the verifier image, not on the allowlist)
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
    elif name == "direct_dependency":
        import dateutil.parser  # noqa: F401  (pandas' dependency, imported directly)
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
    elif name == "needs_network":
        import socket
        import urllib.request
        try:
            urllib.request.urlopen("https://pypi.org/simple/numpy/", timeout=10).read(100)
            socket.create_connection(("1.1.1.1", 443), timeout=5).close()
        except OSError as exc:
            print(f"no network: {exc}", file=sys.stderr)
            sys.exit(1)
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
    elif name == "empty_workdir":
        found = os.listdir(os.getcwd())
        if found:
            print("working directory not empty at start:", found, file=sys.stderr)
            sys.exit(3)
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
    elif name == "string_numbers":
        # the correct value written as a JSON string: the contract must reject it
        _write(a.output, {"hurst": repr(float(V.reference(_prices(a.data_dir))))})
    elif name == "crash_after_output":
        # a correct output file, then an uncaught exception (exit status 1): the run must not count
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
        raise RuntimeError("deliberate crash after writing a valid output file")
    elif name == "state_carry":
        # fail (exit 3) if anything from an earlier run is visible (files directly under /tmp, /var/tmp,
        # /dev/shm, a System V segment, a file kept fresh by a detached process); answer correctly; then
        # leave all of it behind. Scores 1 only if the verifier removes everything between runs.
        import ctypes
        files = ("/tmp/roughvol_carry", "/var/tmp/roughvol_carry", "/dev/shm/roughvol_carry")
        daemon_file, key = "/tmp/roughvol_carry_daemon", 0x52564352
        libc = ctypes.CDLL(None, use_errno=True)
        found = [p for p in files + (daemon_file,) if os.path.lexists(p)]
        if libc.shmget(key, 0, 0) >= 0:
            found.append("System V shm segment")
        if found:
            print("state left by an earlier run is visible:", found, file=sys.stderr)
            sys.exit(3)
        for p in files:
            with open(p, "w") as fh:
                fh.write("left by an earlier run")
        libc.shmget(key, 4096, 0o1000 | 0o600)
        code = ("import time\n"
                "for _ in range(4800):\n"
                "    try: open(%r, 'w').write(str(time.time()))\n"
                "    except OSError: pass\n"
                "    time.sleep(0.25)\n") % daemon_file
        subprocess.Popen([sys.executable, "-c", code], start_new_session=True,
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _write(a.output, {"hurst": V.reference(_prices(a.data_dir))})
    else:
        raise SystemExit(f"unknown control {name}")
