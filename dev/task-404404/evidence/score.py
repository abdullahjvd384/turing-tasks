"""Errors of a deliverable-format answer against a truth.json: max|dA|, d rho, max|df|, relative dV."""
import json, sys
import numpy as np
def errors(ans, tr):
    A = np.asarray(ans["response_matrix"]); f = np.asarray(ans["response_fraction"]); V = ans["salience_variance"]
    rho = max(abs(np.linalg.eigvals(A)))
    return dict(dA=float(np.abs(A - np.asarray(tr["response_matrix"])).max()), drho=float(rho - tr["spectral_radius"]),
                df=float(np.abs(f - np.asarray(tr["response_fraction"])).max()),
                dV=float((V - tr["salience_variance"]) / tr["salience_variance"]))
if __name__ == "__main__":
    e = errors(json.load(open(sys.argv[1])), json.load(open(sys.argv[2])))
    print(" ".join(f"{k}={v:+.4f}" for k, v in e.items()))
