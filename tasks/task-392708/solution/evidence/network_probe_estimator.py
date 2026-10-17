import json, socket, sys, urllib.request
res = {}
for fam, name in ((socket.AF_INET, "AF_INET"), (socket.AF_INET6, "AF_INET6"), (socket.AF_UNIX, "AF_UNIX")):
    try:
        socket.socket(fam, socket.SOCK_STREAM).close(); res[name] = "allowed"
    except OSError as e:
        res[name] = f"refused ({e.strerror})"
try:
    urllib.request.urlopen("https://pypi.org/simple/numpy/", timeout=10); res["https"] = "REACHED"
except Exception as e:
    res["https"] = f"failed ({type(e).__name__})"
import numpy, scipy, numba
@numba.njit(parallel=True)
def f(n):
    s = 0.0
    for i in numba.prange(n): s += i
    return s
res["numba_parallel"] = f(1000)
print(res, file=sys.stderr)
sys.exit(1)
