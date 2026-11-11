"""One-off (2026-11-11): Writing quality check 6 FAIL on #393448 ('independent of every call' has two readings)."""
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "tasks" / "task-393448"
ins = root / "instruction.md"
s = ins.read_text(encoding="utf-8")
for old, new in [
    ("zero between civil dusk and civil dawn; they are independent of every call.",
     "zero between civil dusk and civil dawn; the event times are exogenous: no call influences them."),
    ("relay counts and delays are independent of everything else.",
     "relay counts and delays are independent of the level, of the event times and of every contact call and response."),
    ("Peak frequencies are independent of the call times and of everything else.",
     "Each call's peak frequency is drawn independently of its time, its cause and every other call."),
]:
    assert s.count(old) == 1, old
    s = s.replace(old, new)
ins.write_text(s, encoding="utf-8", newline="\n")
toml = root / "task.toml"
t = toml.read_text(encoding="utf-8")
assert 'version = "1.0.1"' in t
toml.write_text(t.replace('version = "1.0.1"', 'version = "1.0.2"'), encoding="utf-8", newline="\n")
print("instruction fixed, version 1.0.2")
