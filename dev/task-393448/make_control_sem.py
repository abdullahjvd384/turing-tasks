"""Build solution/evidence/control_sem.py: the reference with switches for the negative science controls.

modes: marks     seet calls from the peak frequency, relays and encounter rate only (psi fixed at 1: no silence)
       thr:X     every call at or above X kHz is a seet call, every call below is not (fixed); the rest exact
       plain     no seet class and no silence (every call a contact call; alarm share 0)
       norelay   seet calls cannot relay one another (mu = 0)
       nolevel   no flock level (level fixed at 1)
"""
from pathlib import Path

root = Path(__file__).resolve().parents[2]
src = (root / "tasks" / "task-393448" / "solution" / "estimate.py").read_text(encoding="utf-8")
out = root / "tasks" / "task-393448" / "solution" / "evidence" / "control_sem.py"


def R(a, b):
    global src
    assert a in src, a[:80]
    src = src.replace(a, b, 1)


R('"""Reference estimator for hawk-alarm-silence.', '"""Negative science controls for hawk-alarm-silence: the reference (solution/estimate.py) with one\n'
  'switch each (see MODES; built by dev/task-393448/make_control_sem.py, every other line identical).\n\n'
  'MODES: marks (psi fixed at 1), thr:X (seet iff peak >= X kHz, fixed), plain (no seet class, no silence),\n'
  'norelay (mu = 0), nolevel (level fixed at 1).\n\nThe reference docstring follows.\n')
R("def fit(data_dir, sweeps=SWEEPS, seed=0, start_khz=START_KHZ, cell=None):",
  "def fit(data_dir, sweeps=SWEEPS, seed=0, start_khz=START_KHZ, cell=None, mode=\"full\"):")
R("""    may_alarm = khz >= SEET_BOTTOM - 0.005
    head, cand, lags = candidate_parents(t)""", """    may_alarm = khz >= SEET_BOTTOM - 0.005
    if mode.startswith("thr:"):
        cut = float(mode.split(":")[1])
        may_alarm = (khz >= cut) | ~may_reg
        may_reg = ~may_alarm
        start_khz = cut
    elif mode == "plain":
        may_alarm = np.zeros(len(khz), bool)
        may_reg = np.ones(len(khz), bool)
        start_khz = 99.0
    no_silence = mode in ("marks", "plain")
    head, cand, lags = candidate_parents(t)""")
R("""    log_psi = np.full(len(PSI_EDGES) - 1, np.log(0.2))""",
  """    log_psi = np.full(len(PSI_EDGES) - 1, np.log(0.2))
    if no_silence:
        log_psi[:] = 0.0""")
R("""    is_alarm = (may_alarm & (khz >= start_khz)) | ~may_reg""", """    is_alarm = (may_alarm & (khz >= start_khz)) | ~may_reg
    if mode == "plain":
        is_alarm[:] = False""")
R("""        moves, sumsq, nfresh = flock_path(stepk, (role == 0) | (role == 1), nsteps, expected, grid, prior, p_move,
                                          rng.random(nsteps), rng.random(nsteps), state)
        logsd = float(np.sqrt(sumsq / nfresh))
        p_move = min(max(moves / (nsteps - 1), 1e-6), 1.0 - np.exp(-STEP / LEVEL_TAU_MIN))
        level = grid[state]""", """        if mode == "nolevel":
            level = np.ones(nsteps)
            state[:] = NGRID // 2
        else:
            moves, sumsq, nfresh = flock_path(stepk, (role == 0) | (role == 1), nsteps, expected, grid, prior,
                                              p_move, rng.random(nsteps), rng.random(nsteps), state)
            logsd = float(np.sqrt(sumsq / nfresh))
            p_move = min(max(moves / (nsteps - 1), 1e-6), 1.0 - np.exp(-STEP / LEVEL_TAU_MIN))
            level = grid[state]""")
R("""        mu = (float(relays.sum()) + 1.0) / (nseet + 2.0)""", """        mu = (float(relays.sum()) + 1.0) / (nseet + 2.0)
        if mode == "norelay":
            mu = 0.0""")
R("""        log_psi = np.log(np.maximum(psi, 1e-3))
        is_alarm = seet.copy()""", """        log_psi = np.log(np.maximum(psi, 1e-3))
        if no_silence:
            psi = np.ones_like(psi)
            log_psi[:] = 0.0
        is_alarm = seet.copy()""")
R("""    is_alarm = (may_alarm & (khz >= start_khz)) | ~may_reg
    if mode == "plain":
        is_alarm[:] = False
    role[is_alarm] = 1
    last = -1""", """    is_alarm = (may_alarm & (khz >= start_khz)) | ~may_reg
    if mode == "plain":
        is_alarm[:] = False
    role[is_alarm] = 1
    last = -1 if mode != "norelay" else 10 ** 12""")
R("""        if last >= 0 and RELAY_LO <= t[k] - t[last] <= RELAY_HI:""",
  """        if 0 <= last < n and RELAY_LO <= t[k] - t[last] <= RELAY_HI:""")
R("""        last = k
    reg_support""", """        last = k if mode != "norelay" else last
    reg_support""")
R("""def estimate(data_dir, **kw):""", """def estimate(data_dir, **kw):  # noqa: F811 (same output contract as the reference)""")
R("""    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    out = estimate(args.data_dir)""", """    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", default="full")
    args = ap.parse_args()
    out = estimate(args.data_dir, mode=args.mode)""")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(src, encoding="utf-8", newline="\n")
print("written", out)
