"""One-off (2026-11-11): Coverage input-domain FAIL on #393448 -> state every generator relation the oracle relies on."""
from pathlib import Path

root = Path(__file__).resolve().parents[2] / "tasks" / "task-393448"
ins = root / "instruction.md"
s = ins.read_text(encoding="utf-8")
for old, new in [
    ("The classifier gives a seet call a species label, but that label is drawn independently of the bird that called "
     "and carries no information about it.",
     "The classifier gives a seet call a species label that carries no information about the bird that called: in a "
     "dataset, the label of every seet call (opening call or relay) and the species of its caller are drawn "
     "independently of each other from the same unspecified species probabilities, which may differ between datasets."),
    ("Every call between `start` and `end` is logged, and nothing is logged between the end of civil dusk and the start "
     "of civil dawn (sun 6° below the horizon), when the flock roosts.",
     "Every call between `start` and `end` is logged, and no call occurs between the end of civil dusk and the start "
     "of civil dawn (sun 6° below the horizon), when the flock roosts."),
    ("where $ h $ is an unspecified time-of-day factor that is zero between civil dusk and civil dawn;",
     "where $ h $ is an unspecified time-of-day factor that follows the dates' sunrise and sunset and is zero between "
     "civil dusk and civil dawn;"),
]:
    assert s.count(old) == 1, old[:60]
    s = s.replace(old, new)
ins.write_text(s, encoding="utf-8", newline="\n")
toml = root / "task.toml"
t = toml.read_text(encoding="utf-8")
assert 'version = "1.0.2"' in t
toml.write_text(t.replace('version = "1.0.2"', 'version = "1.0.3"'), encoding="utf-8", newline="\n")
print("instruction fixed, version 1.0.3")
