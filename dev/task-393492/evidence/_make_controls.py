"""Builds controls.py from the template task's exploit section (run once)."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
ex = (HERE / "_exploits_src.py").read_text(encoding="utf-8")
ex = ex.replace('return sum(1 for _ in open(f"{d}/errors.csv")) - 1', 'return sum(1 for _ in open(f"{d}/visits.csv")) - 1')
ex = ex.replace('''            for rec in truth.values():
                if rec.get("n_logged") == n:
                    return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])''',
                '''            for rec in truth.values():
                return dict(rec)''')
ex = ex.replace('''        for rec in truth.values():
            if rec.get("n_logged") == n:
                return np.asarray(rec["branching_matrix"]), np.asarray(rec["endogenous_fraction"])''',
                '''        for rec in truth.values():
            return dict(rec)''')
ex = ex.replace("return np.zeros((D, D)), np.zeros(D)", "return dict(_ZERO)")
ex = ex.replace("/tmp/rlerr_*/out.json", "/tmp/clinic_*/out.json")
ex = ex.replace('{"branching_matrix": "sabotaged"}', '{"q12": "sabotaged"}')
ex = ex.replace("rlerr_carry", "clinic_carry")
ex = ex.replace("m_negative_zero = _answer       # main() writes the smallest matrix entry as -1e-324 (a float reads -0.0)",
                "m_negative_zero = _answer       # main() writes q12 as -1e-324 (a float reads -0.0)\n"
                "m_underflow_zero = _answer      # main() writes q12 as 1e-400 (a float reads 0.0)")
ex = ex.replace("m_duplicate_key = _answer       # main() writes the branching_matrix key twice",
                "m_duplicate_key = _answer       # main() writes the q12 key twice")
assert "branching" not in ex.replace('{"q12": "sabotaged"}', ""), [l for l in ex.splitlines() if "branching" in l]

head = (HERE / "_controls_head.py").read_text(encoding="utf-8")
tail = (HERE / "_controls_tail.py").read_text(encoding="utf-8")
(HERE / "controls.py").write_text(head + ex + "\n" + tail, encoding="utf-8", newline="\n")
print("controls.py written")
