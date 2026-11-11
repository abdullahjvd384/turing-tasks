import sys, json, time, numpy as np
sys.path.insert(0, 'tasks/task-393448/solution')
import estimate as E
d = sys.argv[1]; sw = int(sys.argv[2])
t = time.time(); r = E.fit(d, sweeps=sw); tr = json.load(open(d + '/truth.json'))
print(round(time.time() - t, 1), 's', 'dA %.3f' % np.abs(r['A'] - np.array(tr['response_matrix'])).max(),
      'df %.3f' % np.abs(r['f'] - tr['response_fraction']).max(),
      'alarm %.4f vs %.4f' % (r['alarm_share'], tr['alarm_share']),
      'deficit %.1f vs %.1f' % (r['deficit'], tr['silence_deficit']), r['seet'], tr['n_seet'], r['encounters'],
      tr['n_encounters'], 'mu %.2f' % r['mu'])
