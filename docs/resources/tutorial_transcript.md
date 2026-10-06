# Tutorial video: "tutorial_harbor.mp4" (28 min 47 s)

The video file (310 MB) is **not in git**, because GitHub rejects files over 100 MB. Keep it in
OneDrive or Drive. This file has a step summary with timestamps and the full transcript, lightly
cleaned.

## Step summary

| Time | Step |
|---|---|
| 0:00 | Use the video together with the written guidelines |
| 0:42 | Install **Harbor** (harbor-framework GitHub); on Windows also install **WSL**; install **Docker** |
| 2:13 | `harbor tasks init <name> -p <folder>`. The name is short, hyphenated and informative; organization "Turing" |
| 3:43 | **instruction.md** is the only thing the agent sees. Define every input and output file. **Write it yourself without AI** |
| 5:16 | Instruction rules: absolute paths, full output contract (files, columns, precision, labels), time limit |
| 6:22 | **task.toml**: name, domain/field, expert time, tags, resources, timeouts, artifacts (the files sent to the verifier) |
| 8:07 | **environment/Dockerfile**: the container for the task. Install dependencies and copy the data. AI may help with this file |
| 9:48 | **solution/**: `solve.sh` calls the real solution (Python). It must compute the answer, never hard-code it |
| 10:52 | **tests/**: a separate Dockerfile (a clean container after the agent finishes); dependencies installed there, not in `test.sh` |
| 13:03 | Reward is binary: 1 if the tests pass, 0 otherwise, no partial credit |
| 13:59 | **README**: Difficulty, Reference solution, Verification (how tolerances were chosen) |
| 14:45 | Walk-through of a finished approved task (ambient-rna-correction) |
| 18:22 | Pin package versions in `requirements.txt` |
| 20:10 | (Video says the canary can be removed. **Turing's validator indeed rejects canary lines.**) |
| 23:03 | `harbor run -p . -a oracle` → reward 1 |
| 24:21 | `harbor run -p . -a nop` → reward 0 (if 1, the tests check nothing) |
| 26:19 | Then test against a frontier model on the evaluation platform |
| 27:04 | eval.turing.com: Upload folder contents → Save progress → **Submit & continue** runs **validation** then the **auto-reviewer** |
| 28:16 | Fix every issue the validator or auto-reviewer reports and resubmit |

## Transcript (lightly cleaned)

**0:01** Hi everyone. I've created this video tutorial on how to create your task for the
Terminal Bench Science project. Use it together with the guidelines: the guidelines and this
video are two parts of a whole. The guidelines have the in-depth instructions; this video is a
quick guide to the workflow you must follow.

**0:42** First, install the Harbor suite on your computer. If you check the GitHub page of
Harbor Framework, you'll find the option to install Harbor. If you're running Windows, I'd also
recommend installing WSL, the Windows Subsystem for Linux, a terminal where you can run Linux
commands inside Windows. Besides Harbor, also install Docker: some Harbor commands run Docker,
and checking your tasks is easier with Docker already installed.

**1:48** Next, create your folder and populate it with all the files Harbor needs. Luckily we
don't have to do that manually: Harbor has a command that populates the folder automatically,
`harbor tasks init`. Then choose a task name, say "genomic-inference-metadata". It should be
short, separated by hyphens and informative. Add `-p` to create the folder that contains the
task, with the same name. Run it, it asks for an organization (put Turing), and the task is
created. Looking at the folder, it already has most of the required files. None of them are
filled in; you have to do that yourself.

**3:43** The most important part is `instruction.md`. It is the only description of the task the
agent sees, where you describe the task and the workflow in full. It gives the model the
instructions to solve your task. You also define all the files here: every file the model uses
for input and every file it uses for output. If you've done any project with Turing you'll be
familiar with this; it's the prompt part. One thing to be absolutely clear about: **the
instruction should be filled out by you, without the use of AI.** This is the main and most
important part of your work.

**5:16** There are rules for writing `instruction.md`. Always use absolute paths. Define the
complete output contract: name every output file, every column or key, the precision the model
should use, the allowed labels, and so on. State how long the model has to solve the task. All
of this has to be in `instruction.md`, and all the rules are also in the guidelines' instruction
section. This is where your task lives, the part the agent sees, the most important part.

**6:22** Next, fill out `task.toml`. This is where the task configuration lives; use only
fields supported by Harbor. It's already partly filled. It defines the task name, domain and
field, expert time estimate, tags, resources, timeouts, and any artifacts sent to the verifier.
The verifier only receives the files declared there. Read the guidelines on this. I'll show a
filled-up one later.

**8:07** Then we have the environment, the Dockerfile. If you don't know it, a Dockerfile is
how you set up a container to run your task. All tasks are containerized, so they aren't
affected by your operating system and nothing on your system interferes with them. Harbor
requires this. One thing that may help: while Harbor is strict that `instruction.md` must be in
your own words, the other files, such as `task.toml`, the Dockerfile and the tests, can be
written with an LLM. You can prompt ChatGPT to fill this file. This is where you install
everything and copy all the files needed for the task.

**9:48** The `solution` folder is where your golden solution goes. If your solution is a Python
script, it goes here. Harbor insists that every task is solved through `solve.sh`, which calls
the actual implementation, one Python script or several. The oracle has to genuinely compute
the result. It cannot be a hard-coded answer; it must solve the task from the input files you
give the model.

**10:52** Then the verifier. It is another Dockerfile that you create under `tests/`: a clean
container that runs after the agent finishes. Harbor doesn't create this file; you add it. All
tests run through `test.sh`, and all your dependencies must be installed in the tests
Dockerfile, not in `test.sh`. (I don't know why the Harbor template installs packages in that
file, but preferably everything goes in the Dockerfile.) If you've worked on other coding
projects you know how to write tests: this is where you test the model's outputs against what
you expect.

**13:03** There's also something specific to Harbor: the reward. Harbor returns 1 if the tests
pass and 0 if they fail. There is no partial credit; that's part of the Harbor protocol.

**13:59** Then the README, the last file you fill. It's for reviewers and has three sections.
**Difficulty** explains why the task is scientifically challenging. **Reference solution**
summarizes how the oracle solves it. **Verification** explains what the tests check and how the
tolerances or thresholds were chosen. That's the general overview.

**14:45** Now a completed example, taken from the Harbor tasks, which are freely available.
`instruction.md` is correctly populated: how to solve the task, what's expected, how to handle
rounding, how much time the model has, all the output contracts and all the input files.
`task.toml` has the artifacts (the files that go to the verifier), the task name, a short
description and keywords. Since we're producing a dataset rather than tasks directly for
Harbor, some things aren't needed; for instance we don't need to fill the metadata. *(Note: our
platform and the Data Quality doc do require metadata. Fill it in.)* Then the verifier timeout,
then the agent timeout, which must be exactly the same as the timeout stated in the
instruction. Then the environment setup: CPUs, RAM, storage, GPU (most tasks need none), and
network mode.

**17:37** The README has the three sections; you don't need the author-information block. The
environment holds your data, the data you pass to the model. The Dockerfile here uses a
`requirements.txt` with all the packages. Pin the exact version of every package, so that if a
package updates, your task can still be solved. The Dockerfile copies the requirements, upgrades
pip to a specific version, installs all the packages, sets the working directory to root and
copies the data in.

**19:48** The solution is a Python script, plus the bash file that runs it as Harbor specifies.
You'll notice these files have a "harbor-canary" line, which you don't need for your tasks, so
you can remove it. *(Our validator rejects canary lines, so remove them.)* `solve.sh` just sets
the directory and calls `solve.py`.

**20:45** The tests have their own container and their own `requirements.txt`. The Dockerfile
copies the requirements, upgrades pip to 24.0, installs everything with pinned versions, creates
`/root/results` and `/logs/verifier`, and copies the whole tests folder into the container: the
ground truth, `test_state.py` (which the author used for the thresholds), and `test.sh`, which
just calls pytest on `test_state.py` and writes 0 if the verifier fails and 1 if it succeeds.

**22:44** We can run the task in Harbor to check the solution works. Run
`harbor run -p <task folder> -a oracle` (the dot means the current folder). With Docker
installed it runs your own solution against your own tests and should return 1. It finished
with reward 1, so all the tests passed. Then run the same thing with `-a nop`. Nop does nothing,
so it should give reward 0. If it gives 1, your tests are improper, because they aren't testing
anything the model produces. It gave 0, so everything is functioning correctly.

**26:01** At the end of the task, the oracle must give 1 and nop must give 0. After that it has
to be run against a frontier model. For that, go to the evaluation tool: upload, choose folder
contents, select the task folder, and upload. Then save progress, then submit. Submit & continue
does two things: it runs the validation first, then the auto-reviewer. In my case the validation
failed with several issues. Whatever issues the validation or the auto-reviewer give you, go
back to your task, fix them and submit again. If you have any doubts, problems or feedback,
please tell us. Good luck.
