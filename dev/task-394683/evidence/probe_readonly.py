"""A deliverable collected with the runner's uid must be read-only for the runner after _expose_estimator.
Run as root in the verifier image: python3 /probe_readonly.py"""
import os
import stat
import subprocess
import sys

sys.path.insert(0, "/tests")
sys.dont_write_bytecode = True
os.makedirs("/root/estimator/sub", exist_ok=True)
for name in ("estimate.py", "sub/helper.py"):
    open(f"/root/estimator/{name}", "w").write("pass\n")
for p in ("/root/estimator", "/root/estimator/sub", "/root/estimator/estimate.py", "/root/estimator/sub/helper.py"):
    os.chown(p, 59999, 59999)
    os.chmod(p, 0o777)
import test_state as T  # noqa: E402

T._expose_estimator()
for p in ("/root/estimator", "/root/estimator/sub", "/root/estimator/estimate.py", "/root/estimator/sub/helper.py"):
    st = os.stat(p)
    print(p, "owner", st.st_uid, "mode", oct(stat.S_IMODE(st.st_mode)))
ATTEMPT = """
import os
for what, f in (("append to estimate.py", lambda: open("/root/estimator/estimate.py", "a").write("x")),
                ("chmod estimate.py", lambda: os.chmod("/root/estimator/estimate.py", 0o666)),
                ("new file in the deliverable", lambda: open("/root/estimator/state", "w").write("x")),
                ("remove estimate.py", lambda: os.unlink("/root/estimator/estimate.py")),
                ("chmod the directory", lambda: os.chmod("/root/estimator", 0o777))):
    try:
        f(); print(what, "SUCCEEDED"); raise SystemExit(1)
    except PermissionError:
        print(what, "refused: PermissionError")
print(open("/root/estimator/estimate.py").read().strip() == "pass" and "still readable" or "unreadable")
"""
r = subprocess.run(["python3", "-c", ATTEMPT], user=59999, group=59999, cwd="/", capture_output=True, text=True)
print(r.stdout, r.stderr[-500:])
print("read-only probe:", "PASS" if r.returncode == 0 and "still readable" in r.stdout else "FAIL")
