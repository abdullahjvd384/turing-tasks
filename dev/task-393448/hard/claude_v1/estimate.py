import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
args = sys.argv[1:]
if '--win' not in args:
    args += ['--win', '1200']
r = subprocess.run([sys.executable, os.path.join(HERE, 'core.py')] + args)
sys.exit(r.returncode)
