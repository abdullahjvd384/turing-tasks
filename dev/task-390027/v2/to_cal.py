"""Copy the v2 bench outputs into the calibration layout of dev/task-390027 (cal/<method>_k<k>_hidden_<i>.json,
val/hidden_<i>_k<k>/truth.json, cal/ref_dev_<i>.json) used by solution/evidence/{calibrate_table,collect_answers}.py."""
import json, re, shutil
from pathlib import Path
H = Path(__file__).resolve().parent; D = H.parent
MAP = {"ref": "ref", "alt_mmpp": "mmpp", "alt_ar": "ar", "ref_nonews": "nonews", "ref_thresh_5": "thresh",
       "ref_thresh_1": "thresh1", "ref_thresh_0p5": "thresh0p5", "ref_nolevel": "nolevel", "ref_noburst": "noburst",
       "ref_noinherit": "noinherit", "ref_pooledlag": "pooledlag", "ref_constnu": "constnu",
       "ref_pooledlag_constnu": "v1ref", "smoother_wrap_smooth_3": "smoother_s3", "smoother_wrap_smooth_15": "smoother_s15",
       "claude": "claude_v100", "claude_fix600": "natfix600", "claude_fix900": "natfix900", "claude_fix1200": "natfix1200"}
n = 0
for f in (H / "out").glob("*__*.json"):
    tag, ds = f.stem.split("__")
    if tag not in MAP: continue
    m = re.fullmatch(r"(hidden|dev)_dataset_(\d)_k(\d)", ds)
    if not m: continue
    kind, i, k = m.groups()
    name = f"{MAP[tag]}_k{k}_hidden_{i}" if kind == "hidden" else (f"ref_dev_{i}" if tag == "ref" and k == "0" else None)
    if name:
        shutil.copy(f, D / "cal" / f"{name}.json"); n += 1
for t in (H / "data").glob("hidden_dataset_*_k*/truth.json"):
    i, k = re.fullmatch(r"hidden_dataset_(\d)_k(\d)", t.parent.name).groups()
    if k == "0": continue
    d = D / "val" / f"hidden_{i}_k{k}"; d.mkdir(parents=True, exist_ok=True); shutil.copy(t, d / "truth.json")
print(n, "fit outputs copied")
