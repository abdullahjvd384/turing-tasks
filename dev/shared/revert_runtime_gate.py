"""Exact reverse of patch_runtime_gate.py for the given task folders (leaves every other change in the files intact)."""
import importlib.util
import sys
from pathlib import Path

spec = importlib.util.spec_from_file_location("p", Path(__file__).parent / "patch_runtime_gate.py")
src = (Path(__file__).parent / "patch_runtime_gate.py").read_text(encoding="utf-8")
ns = {}
exec(src.split("\nfor arg in sys.argv[1:]:")[0], ns)
for arg in sys.argv[1:]:
    a = Path(arg)
    st, iso = a / "tests" / "test_state.py", a / "tests" / "isolation_check.py"
    s = st.read_text(encoding="utf-8")
    if s.count(ns["NEW"]) == 1:
        st.write_text(s.replace(ns["NEW"], ns["OLD"]), encoding="utf-8", newline="\n")
        print(st, "reverted")
    if iso.is_file():
        s = iso.read_text(encoding="utf-8")
        if s.count(ns["ISO_MODES_NEW"]) == 1:
            s = s.replace(ns["ISO_T0_NEW"], ns["ISO_T0_OLD"]).replace(ns["ISO_MODES_NEW"], ns["ISO_MODES_OLD"]) \
                 .replace(ns["ISO_LIST_NEW"], ns["ISO_LIST_OLD"])
            iso.write_text(s, encoding="utf-8", newline="\n")
            print(iso, "reverted")
