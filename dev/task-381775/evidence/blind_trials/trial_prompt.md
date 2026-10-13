# Prompt given to every blind-trial agent (the sandbox path and the effort framing vary)

You are solving a self-contained data-analysis task. Everything you need is in the sandbox
directory `SANDBOX`:

- `SANDBOX/brief.md`: the task. Read it first.
- `SANDBOX/data/`: the development data. The brief's path `/root/data` is this directory.
- `SANDBOX/estimator/`: empty; your deliverable goes here. The brief's path `/root/estimator` is
  this directory, so the program to write is `SANDBOX/estimator/estimate.py`.

Rules:

1. Work only inside `SANDBOX`. Do not read, list or search any file or directory outside it
   (no other folder of this machine, no repository, no notes, no memory files), and do not use
   the network or any web tool.
2. Run Python only with `C:/Users/abdul/selpub_trials/venv/Scripts/python.exe`. It has exactly
   the packages available at grading time (numpy 1.26.4, scipy 1.13.1, pandas 2.2.2,
   numba 0.60.0). Set `PYTHONDONTWRITEBYTECODE=1`.
3. Your program is graded on hidden data by an automatic verifier, as the brief describes. It
   must run as `python estimate.py --data-dir <DIR> --output <FILE>` with `<DIR>` holding
   `studies.csv`, and finish within the stated time limit on a 2-CPU machine.
4. EFFORT_FRAMING
5. When you are done, report: the method your final program uses and why you chose it; what you
   checked and how; its estimates on the three development literatures; how long one run takes;
   and a list of every file path outside `SANDBOX` that you read, if any.

EFFORT_FRAMING is one of:

- quick: "Work efficiently: aim to deliver a sound solution without extended exploration."
- careful: "Take the time you need. Validate your approach thoroughly before you finish; the
  check is strict and there is no partial credit."
