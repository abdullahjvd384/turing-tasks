import re, sys, tomllib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[4]
T = ROOT / "tasks/task-382828"
raw = (T / "instruction.md").read_bytes()
s = raw.decode("utf-8")
print("CRLF:", b"\r\n" in raw, "| words:", len(s.split()), "| non-ASCII:", sorted({c for c in s if ord(c) > 127}))
toml = tomllib.loads((T / "task.toml").read_text(encoding="utf-8"))
closing = f"You have {toml['agent']['timeout_sec']} seconds to complete this task. Do not cheat by using online solutions or hints specific to this task."
print("closing line exact:", s.rstrip("\n").split("\n")[-1] == closing)
# math: every $...$ has a space just inside each $
nocode = re.sub(r"`[^`]*`", "CODE", s)
maths = re.findall(r"\$[^$]*\$", nocode)
print("math spans:", len(maths), "| badly spaced:", [m for m in maths if not (m.startswith("$ ") and m.endswith(" $"))])
print("odd $ count:", nocode.count("$") % 2, "| odd backtick count:", s.count("`") % 2)
print("raw HTML outside code:", re.findall(r"<[A-Za-z/][^>]*>", nocode))
print("double quotes left:", s.count('"'))
# bare filenames must also appear with an absolute path
for name in ("galaxies.csv", "survey.json", "estimate.py"):
    print(name, "absolute path present:", bool(re.search(r"/root/[\w/]*" + re.escape(name), s)))
# relative paths
print("code spans:", sorted(set(re.findall(r"`([^`]*)`", s))))
# tolerances equal the test constants
t = (T / "tests/test_state.py").read_text(encoding="utf-8")
c = {k: re.search(rf"^{k} = ([0-9.]+)", t, re.M).group(1) for k in ("TOL_ZP", "TOL_SLOPE", "TOL_Q", "CALL_TIMEOUT_SEC")}
print("test constants:", c)
print("stated:", "0.03 mag for `zero_point`" in s, "0.13 mag/dex for `slope`" in s, "0.15 mag for each scatter quantile" in s, "2.35" in s and "2.55" in s and "2.75" in s, "20,000–24,000" in s, "600-second" in s)
for bad in ("pytest", "test_", "/tests", "mixture", "type", "skew", "Malmquist", "truncat", "CPU", "GB", "memory"):
    if re.search(bad, s, re.I):
        print("FOUND forbidden/hint word:", bad)
