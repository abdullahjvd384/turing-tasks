"""estimate(data_dir) for GPT-6's smoother at the width in env CONTROL (Gaussian sd in 120-s bins)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))          # next to smoother_gpt.py
import smoother_gpt
def estimate(d):
    return smoother_gpt.estimate(d, float(os.environ["CONTROL"]))
