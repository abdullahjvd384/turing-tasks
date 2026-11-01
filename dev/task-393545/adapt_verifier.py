"""One-off: adapt the verifier template (copied into tasks/task-393545/tests/) to this task's names and keys."""
from pathlib import Path

p = Path(__file__).resolve().parents[2] / "tasks" / "task-393545" / "tests" / "test_state.py"
s = p.read_text(encoding="utf-8")
rep = [
    ('"""Verifier for vocal-response-cascades.', '"""Verifier for depressing-synapse-coupling.'),
    ("  * response matrix: every entry within TOL_A (absolute)", "  * coupling matrix: every entry within TOL_A (absolute)"),
    ("  * response fraction of every species: within TOL_F (absolute)", "  * evoked fraction of every neuron: within TOL_F (absolute)"),
    ('for name in ("calls.csv", "record.csv"):', 'for name in ("spikes.csv", "blocks.csv", "artifacts.csv"):'),
    ("response_matrix", "coupling_matrix"),
    ("response_fraction", "evoked_fraction"),
    ("response ratios are non-negative", "coupling entries are non-negative"),
    ("values finite, response ratios non-negative", "values finite, coupling entries non-negative"),
    ("species-i calls directly evoked by one species-j call.", "neuron-i spikes directly evoked by one neuron-j spike at synaptic efficacy 1."),
    ("then every species' evoked fraction is within TOL_F of the realised share of\n    its recorded calls that were evoked by an earlier call.",
     "then every neuron's evoked fraction is within TOL_F of the realised share of\n    its recorded spikes that were evoked by an earlier spike."),
]
for a, b in rep:
    if a not in s:
        print("MISSING:", a[:70])
    s = s.replace(a, b)
p.write_text(s, encoding="utf-8", newline="\n")
left = [w for w in ("species", "calls", "response", "vocal") if w in s]
print("remaining words:", left)
for i, line in enumerate(s.splitlines(), 1):
    if any(w in line for w in ("species", "calls.csv", "response", "vocal")):
        print(i, line[:140])
