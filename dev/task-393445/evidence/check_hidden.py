"""Run the reference on shipped hidden sets (scratch copies) and print errors, offsets and timing."""
import sys, json, time, numpy as np
sys.path.insert(0, "tasks/task-393445/solution")
import estimate as E
T = json.load(open("tasks/task-393445/tests/data/ground_truth.json"))
for h in sys.argv[1:]:
    t0 = time.time(); S = {}
    r = E.estimate(f"C:/Users/abdul/sp393445/h{h}", state=S)
    t = T[f"hidden_{h}"]; A = np.array(r["branching_matrix"])
    print(f"hidden_{h} time {time.time() - t0:.0f}s ll {S['full_ll']:.1f} off err {np.round(S['delta'][::5] - np.array(t['pump_clock_offset_s'])[::5], 2).tolist()} "
          f"maxA {np.abs(A - t['branching_matrix']).max():.3f} rho {max(abs(np.linalg.eigvals(A))) - t['spectral_radius']:+.3f} "
          f"maxf {np.abs(np.array(r['endogenous_fraction']) - t['endogenous_fraction']).max():.3f}", flush=True)
