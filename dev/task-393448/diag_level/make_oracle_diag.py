"""Build diagnostic copies of the reference: oracle seet labels (from cause.npy) or oracle psi (from truth.json)."""
from pathlib import Path

root = Path(__file__).resolve().parents[3]
src = (root / "tasks" / "task-393448" / "solution" / "estimate.py").read_text(encoding="utf-8")
out = Path(__file__).parent

a = """    may_alarm = khz >= SEET_BOTTOM - 0.005
    head, cand, lags = candidate_parents(t)"""
lab = """    may_alarm = khz >= SEET_BOTTOM - 0.005
    _cz = np.load(os.path.join(data_dir, "cause.npy"))[order]
    may_alarm = _cz == 1
    may_reg = ~may_alarm
    start_khz = 0.0
    head, cand, lags = candidate_parents(t)"""
assert a in src
(out / "est_oracle_labels.py").write_text(src.replace(a, lab), encoding="utf-8", newline="\n")

b = """        log_psi = np.log(np.maximum(psi, 1e-3))
        is_alarm = seet.copy()"""
ps = """        import sys as _s
        _s.path.insert(0, r"C:/Users/Abdullah Javed/Desktop/Turing-tasks/tasks/task-393448/tests")
        import generate_data as _G
        _sil = json.load(open(os.path.join(data_dir, "truth.json")))["spec"]["sil"]
        psi = np.array([float(np.mean(_G.recovery(np.linspace(a + 1e-6, b, 200), _sil)))
                        for a, b in zip(PSI_EDGES[:-1], PSI_EDGES[1:])])
        log_psi = np.log(np.maximum(psi, 1e-3))
        is_alarm = seet.copy()"""
assert b in src
s2 = src.replace(b, ps)
s2 = s2.replace("    log_psi = np.full(len(PSI_EDGES) - 1, np.log(0.2))",
                "    import sys as _s\n    _s.path.insert(0, r\"C:/Users/Abdullah Javed/Desktop/Turing-tasks/tasks/task-393448/tests\")\n"
                "    import generate_data as _G\n    _sil = json.load(open(os.path.join(data_dir, \"truth.json\")))[\"spec\"][\"sil\"]\n"
                "    log_psi = np.log(np.maximum(np.array([float(np.mean(_G.recovery(np.linspace(a + 1e-6, b, 200), _sil)))\n"
                "                                       for a, b in zip(PSI_EDGES[:-1], PSI_EDGES[1:])]), 1e-3))")
(out / "est_oracle_psi.py").write_text(s2, encoding="utf-8", newline="\n")
print("built")
