"""estimate(data_dir) for long chains of the reference model: env CONTROL = '<pi_init>:<sweeps>' (dev diagnostic)."""
import os, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks/task-393474/solution/evidence"))
import control_sem
def estimate(d):
    init, sw = os.environ["CONTROL"].split(":")
    return control_sem.fit(d, pi_init=init, sweeps=int(sw))
