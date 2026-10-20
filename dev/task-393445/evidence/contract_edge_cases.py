"""Edge cases of the verifier's output contract (run inside the verifier image as root)."""
import decimal
import json
import sys

sys.path.insert(0, "/tests")
import test_state as T  # noqa: E402


def parse(t):
    return json.loads(t, object_pairs_hook=T._no_duplicate_keys, parse_float=decimal.Decimal)


F = '"endogenous_fraction": [0.5, 1, 0]'
CASES = {
    "valid (ints, decimals, 0 and 1)": '{"branching_matrix": [[0.1, 0, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
    "minus zero literal -0.0": '{"branching_matrix": [[0.1, -0.0, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
    "negative underflow -1e-324": '{"branching_matrix": [[0.1, -1e-324, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
    "fraction 1.0000000000000001": '{"branching_matrix": [[0.1, 0, 0.2], [0, 0, 0], [1, 0.3, 0]], "endogenous_fraction": [0.5, 1.0000000000000001, 0]}',
    "fraction -1e-400": '{"branching_matrix": [[0.1, 0, 0.2], [0, 0, 0], [1, 0.3, 0]], "endogenous_fraction": [0.5, -1e-400, 0]}',
    "overflow 1e400": '{"branching_matrix": [[0.1, 1e400, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
    "NaN": '{"branching_matrix": [[0.1, NaN, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
    "string number": '{"branching_matrix": [["0.1", 0, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
    "boolean": '{"branching_matrix": [[true, 0, 0.2], [0, 0, 0], [1, 0.3, 0]], %s}' % F,
}
for name, text in CASES.items():
    try:
        A, f = T._contract({"d": (parse(text), "")}, "d")
        print(f"{name:32s} ACCEPTED  A[0] = {A[0].tolist()}  f = {f.tolist()}")
    except AssertionError as exc:
        print(f"{name:32s} rejected  ({str(exc)[:70]})")
