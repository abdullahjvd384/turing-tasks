import os, sys, subprocess
HERE = os.path.dirname(os.path.abspath(__file__))
r = subprocess.run([sys.executable, os.path.join(HERE, 'core.py')] + sys.argv[1:] + ['--win', '3600'])
sys.exit(r.returncode)
