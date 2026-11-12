import importlib.util, sys
s = importlib.util.spec_from_file_location('e', sys.argv[1]); m = importlib.util.module_from_spec(s); s.loader.exec_module(m)
r = m.fit(sys.argv[2], sweeps=int(sys.argv[3]), verbose=True)
print('RESULT', r['rho'], r['A'])
