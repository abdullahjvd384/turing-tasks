"""Reproduce a comparator failure with a traceback. usage: python debug_comp.py DATA_DIR"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-393545" / "solution" / "evidence"))
import independent_comparator as M  # noqa: E402

try:
    print(M.estimate(sys.argv[1], verbose=True))
except Exception:
    traceback.print_exc()
