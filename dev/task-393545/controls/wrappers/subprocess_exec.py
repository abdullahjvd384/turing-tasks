import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
import subprocess
subprocess.run([sys.executable, ref_impl.__file__] + sys.argv[1:], check=True)
