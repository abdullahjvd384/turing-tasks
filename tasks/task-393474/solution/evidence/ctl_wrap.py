"""Wrapper exposing control_sem.CONTROLS[<name>] as estimate(data_dir); name from env CONTROL."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))          # shipped copy: next to control_sem.py
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks/task-393474/solution/evidence"))  # dev copy
import control_sem
estimate = control_sem.make(os.environ["CONTROL"])
