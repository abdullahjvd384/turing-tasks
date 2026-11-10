"""Candidate salience-pair laws for the shipped specifications (exact moments)."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "tasks" / "task-404488" / "tests"))
import generate_data as G  # noqa: E402

B = lambda a, b: ("beta", a, b)
ONE = ("one",)
LAWS = {
    # song / alarm / contact kinds; alarms keep some conspecific pull, songs some heterospecific pull
    "kinds_strong": dict(comp=[(0.40, "ind", 1.0, B(2.0, 2.0), 0.08, ONE),
                               (0.36, "ind", 0.12, ONE, 1.0, B(2.0, 3.0)),
                               (0.24, "ind", 0.05, ONE, 0.05, ONE)]),
    "kinds_soft": dict(comp=[(0.35, "ind", 1.0, B(1.5, 3.0), 0.25, ONE),
                             (0.30, "ind", 0.2, ONE, 1.0, B(1.0, 2.0)),
                             (0.35, "com", 0.25, B(2.0, 6.0), 0.25, B(2.0, 6.0))]),
    "kinds_skew": dict(comp=[(0.25, "ind", 1.0, B(1.2, 1.5), 0.1, ONE),
                             (0.40, "ind", 0.1, ONE, 1.0, B(1.2, 2.0)),
                             (0.35, "ind", 0.3, B(2.0, 2.0), 0.15, ONE)]),
    "indep": dict(comp=[(1.0, "ind", 1.0, B(0.5, 3.5), 1.0, B(0.4, 1.6))]),
    "indep_mix": dict(comp=[(0.5, "ind", 1.0, B(0.7, 2.0), 1.0, B(0.6, 1.8)),
                            (0.5, "ind", 0.35, ONE, 1.0, B(0.5, 2.5))]),
    "loud_part": dict(comp=[(0.5, "com", 1.0, B(0.5, 2.5), 1.0, B(0.5, 2.5)),
                            (0.5, "ind", 1.0, B(0.6, 2.4), 1.0, B(0.6, 2.4))]),
    "loud": dict(comp=[(0.7, "com", 1.0, B(0.6, 3.0), 1.0, B(0.6, 3.0)),
                       (0.3, "ind", 0.6, B(1.0, 3.0), 0.6, B(1.0, 3.0))]),
    "loud_unequal": dict(comp=[(0.6, "com", 1.0, B(0.6, 2.4), 1.6, B(0.6, 2.4)),
                               (0.4, "ind", 1.0, B(0.4, 1.6), 0.3, ONE)]),
    "status": dict(comp=[(0.3, "com", 2.2, B(2.0, 2.0), 2.2, B(2.0, 2.0)),
                         (0.4, "ind", 0.6, B(1.5, 1.5), 0.8, B(1.0, 3.0)),
                         (0.3, "ind", 0.2, ONE, 0.1, ONE)]),
}
if __name__ == "__main__":
    for n, s in LAWS.items():
        m = G.salience_moments(s)
        print(f"{n:13s} Vc {m['var_con']:.3f} Vh {m['var_het']:.3f} corr {m['corr']:+.3f} "
              f"kurt {m['kurt_con']:.2f}/{m['kurt_het']:.2f} max {m['max_con']:.2f}/{m['max_het']:.2f}")
