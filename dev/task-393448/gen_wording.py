"""One-off: wording fixes in the generator after the PASS review (comments / docstring only; no executed line)."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-393448" / "tests" / "generate_data.py"
s = p.read_text(encoding="utf-8")
for a, b in [
    ("    # every recorded call evokes answers by its label's column, seet calls included (their answers fall in the\n"
     "    # freeze they start and are mostly suppressed)\n",
     "    # every recorded call evokes responses by its species' column; a seet call by the column of its latent caller\n"
     "    # (its responses fall in the freeze it starts and are mostly suppressed)\n"),
    ("A resident mixed-species winter flock of three passerine species forages through the wood.",
     "A resident mixed-species winter flock of three tit-like species forages through the wood."),
    ("  * Hawk encounters. Poisson with rate", "  * Hawk-alarm events (raptor sightings, many of them false alarms). Poisson with rate"),
    ("the dark): an encounter is recorded only while the flock is near. Each encounter starts with one high, thin",
     "the dark): an event is recorded only while the flock is near. Each event starts with one high, thin"),
]:
    assert a in s, a[:70]
    s = s.replace(a, b)
p.write_text(s, encoding="utf-8", newline="\n")
print("wording fixed")
