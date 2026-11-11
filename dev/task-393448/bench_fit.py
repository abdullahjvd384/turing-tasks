"""Bench driver: reference fit on one validation folder with a chosen start; writes a JSON record."""
import json, sys, time
import numpy as np
sys.path.insert(0, 'tasks/task-393448/solution')
import estimate as E
sys.path.insert(0, 'tasks/task-393448/solution/evidence')
import control_sem as C
d, start, out = sys.argv[1], float(sys.argv[2]), sys.argv[3]
sw = int(sys.argv[4]) if len(sys.argv) > 4 else 300
mode = sys.argv[5] if len(sys.argv) > 5 else 'full'
t = time.time(); r = E.fit(d, sweeps=sw, start_khz=start) if mode == 'full' else C.fit(d, sweeps=sw, start_khz=start, mode=mode); tr = json.load(open(d + '/truth.json'))
rec = dict(data=d, mode=mode, start=start, secs=round(time.time() - t, 1),
           dA=float(np.abs(r['A'] - np.array(tr['response_matrix'])).max()),
           drho=float(max(abs(np.linalg.eigvals(r['A'])))) - tr['spectral_radius'],
           df=float(np.abs(r['f'] - tr['response_fraction']).max()),
           dal=r['alarm_share'] - tr['alarm_share'], al=r['alarm_share'], al_true=tr['alarm_share'],
           ddef_rel=(r['deficit'] - tr['silence_deficit']) / tr['silence_deficit'], deficit=r['deficit'],
           psi=[float(v) for v in r['psi']], seet=r['seet'], seet_true=tr['n_seet'], enc=r['encounters'], enc_true=tr['n_encounters'], mu=r['mu'])
print(json.dumps(rec)); json.dump(rec, open(out, 'w'))
