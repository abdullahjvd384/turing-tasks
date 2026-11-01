"""Diagnostic: the log-AR(1)-level variant on an 81-point grid (spacing 0.075 in log L instead of 0.15)."""
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404444" / "solution" / "evidence"))
import ar_level_variant as V  # noqa: E402
V.R.Q = 81
a = sys.argv[1:]
json.dump(V.estimate(a[a.index("--data-dir") + 1]), open(a[a.index("--output") + 1], "w"), indent=1)
