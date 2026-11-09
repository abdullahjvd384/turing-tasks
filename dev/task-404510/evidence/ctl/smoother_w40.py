"""Entry point: control smoother_w40 of control_sem.py."""
import os
import runpy
import sys

if __name__ == "__main__":
    sys.argv.insert(1, "smoother_w40")
    runpy.run_path(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "control_sem.py"), run_name="__main__")
