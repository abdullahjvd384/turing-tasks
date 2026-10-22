"""Structurally independent comparator for patient-initiated-visit-multistate-progression.

Same stated model and the same exact likelihood (solution/estimate.py), but a different model class for the
relapse-proneness factor Z: a finite mixture with TWO FREE ATOMS and a free weight, fitted by maximum likelihood
(atoms, weight and every other parameter jointly), instead of the reference's nonparametric distribution on a
fixed grid of five atoms. q12 and q23 are again the population means (the atoms are normalised to mean 1).
"""
try:
    import oracle_core as E          # inside a graded control directory
except ImportError:
    import estimate as E             # next to solution/estimate.py


def estimate(data_dir):
    return E.fit(data_dir, het="atoms2", trig=True)


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(estimate(sys.argv[1])))
