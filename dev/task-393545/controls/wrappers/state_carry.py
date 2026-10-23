import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref_impl
import glob
MARKS = ["/tmp/amr_state_marker", "/var/tmp/amr_state_marker", "/dev/shm/amr_state_marker"]
if any(os.path.exists(p) for p in MARKS) or glob.glob("/tmp/amr_*_marker*"):
    sys.exit(3)
for p in MARKS:
    try:
        open(p, "w").write("x")
    except OSError:
        pass
open("cwd_marker", "w").write("x")
sys.exit(ref_impl.main())
