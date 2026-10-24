body = open("dev/task-393545/proto/estep_body.py").read()
body = body.replace('@nb.njit(parallel=True, cache=False)\ndef estep(R, X, ag, lw, PW, b, g, e0, e1, pinit, keep, nch):\n',
 '@nb.njit(parallel=True, cache=True)\ndef estep(R, X, ag, lw, PW, b, g, e0, e1, pinit, keep, nch):\n'
 '    """Forward-backward of every person over (alpha grid point k, W state j, true state a).\n\n'
 '    Returns the log-likelihood and the expected sufficient statistics: posterior of (k, j, a) in month 0,\n'
 '    expected transitions to employed / not employed per cell (k, W state, outreach, previous true state),\n'
 '    expected W transitions and expected (true state, report) counts. Persons are split into `nch` chunks\n'
 '    processed in parallel, each with its own accumulators."""\n')
head = open("dev/task-393545/proto/oracle_head.txt").read()
tail = open("dev/task-393545/proto/est3.py").read()
tail = tail[tail.index("def stationary_init"):]
tail = tail.replace("self.ag = np.arange(-6.0, 7.01, 1.0) if ag is None else ag", "self.ag = ALPHA_GRID if ag is None else ag")
tail = tail.replace("def fit(self, p0=None, max_estep=150, verbose=False):", "def fit(self, p0=None, max_estep=MAX_ESTEPS, verbose=False):")
main = open("dev/task-393545/proto/oracle_main.txt").read()
open("tasks/task-393545/solution/estimate.py", "w", newline="\n").write(head + body + "\n\n" + tail + main)
