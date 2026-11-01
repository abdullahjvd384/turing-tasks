"""README v1.1.0: validation paragraph (final version) and runtime sentence."""
from pathlib import Path

p = Path("tasks/task-393545/README.md")
s = p.read_text(encoding="utf-8")
a = s.index("**Validation runs** (final version, `solution/evidence/validation.txt`).")
b = s.index("**Controls**", a)
val = ("**Validation runs** (final version, `solution/evidence/validation.txt`). Offline oracle run: the agent image\n"
       "(`docker run --network none`, 2 CPUs, 4096 MB) runs `solution/solve.sh`, which installs `estimate.py` (sha256\n"
       "identical to `solution/estimate.py`) and runs it on the three development datasets: exit 0 (744 s with the laptop\n"
       "fully loaded by other fits). Five verifier runs on that identical oracle artifact: reward 1 each (28 of 28\n"
       "checks), identical pytest outcomes and byte-identical `diagnostics.json` (1305 to 2786 s per session of six\n"
       "datasets while other containers and fits shared the laptop). Alone on the idle laptop the reference takes 214 s\n"
       "and 222 s on the two largest hidden files (limit 600 s per file). Errors on the hidden files: at most 0.044\n"
       "(matrix entry), 0.024 (spectral radius), 0.006 (fraction). Reward fault probes: a test module that fails to import,\n"
       "the test-session backstop (shortened to 20 s), SIGTERM and SIGKILL of the verifier during the first estimator run\n"
       "all leave `reward.txt = 0`. The exit-path isolation check passes on every path (ok, crash, missing and invalid\n"
       "output, timeout, CPU, memory and disk limits). Regeneration inside the verifier image reproduces every hidden and\n"
       "development file and `ground_truth.json` byte for byte. All controls below were graded on this final version.\n\n")
s = s[:a] + val + s[b:]
s = s.replace("200-340 s per shipped hidden file on this laptop with five fits and a Docker stream at once.",
              "214-222 s on the largest hidden files alone in the agent image (2 CPUs; limit 600 s).")
p.write_text(s, encoding="utf-8", newline="\n")
left = [w for w in ("534 s", "345 s", "1290", "0.0557", "4.2 to 11.8", "80-101", "TBD") if w in s]
print("README v1.1e done; stale strings:", left)
