"""Controls `window600`, `window600x`, `window1200` (all must score 0): an independent full
implementation of the stated model (stochastic EM over the seet labels with the silence restart, relays, label
probabilities, isotonic psi, responses through a seet call's label probabilities) in which the flock level is a free
constant per time window times a 24-bin daylight profile. core.py and sun.py are run unchanged.

usage: as the deliverable; optional --win SECONDS (default 600, the stated persistence bound) and --exposure (fit the
delay law with the silenced exposure on delays up to 120 s, the variant `window600x`; default: the delay law is
fitted to the attributed delays alone)."""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
env = dict(os.environ)
if "--exposure" in args:
    args.remove("--exposure")
    env.update(EST_EXP="1", EST_KMAX="120")
if "--win" not in args:
    args += ["--win", "600"]
r = subprocess.run([sys.executable, os.path.join(HERE, "core.py")] + args, env=env)
sys.exit(r.returncode)
