"""Proposal failures of the reference's augmentation on shipped hidden files (last sweep's counts)."""
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # solution/estimate.py
import estimate as R  # noqa: E402
d = sys.argv[1]
est = R.fit(d)
print(json.dumps(dict(data=d, imp_last=est["imp_last"], secs=est["secs"])), flush=True)
