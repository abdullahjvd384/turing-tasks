"""Port a task's tests/test_state.py to the current verifier infrastructure (tasks/task-390027): no
pipes, exit-0 rule, process-group kill, purge of every runner-owned file and IPC object on every
path, seccomp no-network filter for every launched program, offline probe + test_graded_offline.
The task's own constants, output contract and accuracy tests are kept.

usage: python tools/port_verifier.py <task_id> <workdir_prefix> <end_marker> <data file> [<data file> ...]
  end_marker: the first line of the task's own code after its results fixture (e.g. "def _is_number(x):")
"""
import ast
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "tasks" / "task-390027" / "tests" / "test_state.py"


def main(task_id, prefix, end_marker, data_files):
    path = ROOT / "tasks" / f"task-{task_id}" / "tests" / "test_state.py"
    src = path.read_text(encoding="utf-8")
    tpl = TEMPLATE.read_text(encoding="utf-8")
    if "_disable_network" in src:
        sys.exit(f"{path} already has the no-network filter; nothing to do")

    head = src[:src.index("AS_ROOT = ")]
    own = src[src.index(end_marker):]
    infra = tpl[tpl.index("AS_ROOT = "):tpl.index("def _is_number(x):")]
    infra = re.sub(r'work = Path\(tempfile\.mkdtemp\(prefix="hawkes_"\)\)\s+# 0700',
                   f'work = Path(tempfile.mkdtemp(prefix="{prefix}"))  # 0700', infra)
    names = ", ".join(f'"{n}"' for n in data_files) + ("," if len(data_files) == 1 else "")
    infra = re.sub(r'# hidden files are stored as hidden_<name>\.csv and handed over under the documented names\n'
                   r'(\s+)for name in \("events\.csv", "sessions\.csv", "outages\.csv"\):',
                   rf'# hidden files are stored as hidden_<name> and handed over under the documented names\n'
                   rf'\1for name in ({names}):', infra)
    assert "hawkes" not in infra.lower() and "events.csv" not in infra, "template specifics left"

    offline_test = tpl[tpl.index("def test_graded_offline(offline):"):tpl.index("def test_estimator_present():")]
    assert "def test_estimator_present():" in own, "task has no test_estimator_present"
    own = own.replace("def test_estimator_present():", offline_test + "def test_estimator_present():", 1)

    # header: ctypes import and the offline / isolation sentences in the module docstring
    if "import ctypes" not in head:
        head = head.replace("import json\n", "import ctypes\nimport json\n", 1)
    note = ("Grading is offline: every launched program gets a seccomp filter that refuses IPv4/IPv6 sockets\n"
            "(_disable_network), and a probe under the same filter must reach nothing (test_graded_offline).\n"
            "A run counts only if the program exits with status 0 (see _run); nothing it leaves behind (files\n"
            "anywhere, IPC objects, processes) survives into the next run (see _purge_runner_state).\n")
    end_doc = head.index('"""', 3)
    head = head[:end_doc] + note + head[end_doc:]

    out = head + infra + own
    ast.parse(out)
    for needle in ("preexec_fn=_disable_network", "os.killpg(", "_purge_runner_state()", "def test_graded_offline",
                   "stdin=subprocess.DEVNULL", "returncode != 0"):
        assert needle in out, needle
    assert "capture_output" not in out
    path.write_text(out, encoding="utf-8", newline="\n")
    print(f"ported {path.relative_to(ROOT)}: {out.count(chr(10))} lines")


if __name__ == "__main__":
    if len(sys.argv) < 5:
        print(__doc__)
        sys.exit(2)
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
