"""estimate(data_dir) for the GPT smoother at the width in env SMOOTH (Gaussian sd in 120-s bins)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))          # shipped copy: next to control_sem.py
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks/task-393474/solution/evidence"))  # dev copy
import smoother_gpt
def estimate(d):
    return smoother_gpt.estimate(d, float(os.environ["CONTROL"]))
