import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from alternatives import main  # noqa: E402

main("mmpp")
