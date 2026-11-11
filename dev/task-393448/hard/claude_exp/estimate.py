import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(HERE, 'core.py')] + sys.argv[1:] + ['--win', '1200'], env={**os.environ, 'EST_EXP': '1', 'EST_KMAX': '120'})
sys.exit(r.returncode)
