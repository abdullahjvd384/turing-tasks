"""estimate(data_dir) for the science control named in env CONTROL (control_sem.CONTROLS)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))          # next to control_sem.py
import control_sem
estimate = control_sem.make(os.environ["CONTROL"])
