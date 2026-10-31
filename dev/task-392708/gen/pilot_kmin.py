"""Pre-register kmin per specification on a pilot realisation (seed + 500, never shipped)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-392708" / "tests"))
import generate_data as g  # noqa: E402
name = sys.argv[1]
spec = g.SPECS[name]
k = g.pilot_kmin(spec, spec["seed"] + 500)
print(name, k, flush=True)
