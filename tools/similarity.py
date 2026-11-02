"""Text and code similarity of a task against every other task of this repo (Similarity hard gate).

usage: python tools/similarity.py <id>      similarity of task <id> to every other task (worst first)
       python tools/similarity.py all       the worst pair of every task

On 2026-11-02 the platform's Run Checks refused #392708 (storage-selected-cascades): "instruction.md is 99% similar
to task 393534; solution code is 88% similar to task 393534 ... this task may duplicate or re-skin it". #392708 was
#393534's model plus one new crux (a storage-limited recorder), its instruction an edit of #393534's and its
estimator an edit of #393534's estimate.py. The refusal cost the author a penalty. A new task is never derived from
another task of ours: different problem, data and solution, instruction and code written fresh.

The platform's own metric is unknown. Measured on that refused pair it was 99 % / 88 %, while 8-word shingle
containment gave 87 % / 67 %. This module therefore takes, for each pair, the MAXIMUM of three scores, each in [0, 1]:
  * containment of 3-token shingles in the smaller document (short shared phrases),
  * containment of 8-token shingles (copied sentences),
  * coverage: the share of the smaller document's tokens inside a 5-token run that also occurs in the other
    document (edited copies: a copy with every third sentence changed still scores high).
Instruction tokens: lower-case words and numbers, markdown and LaTeX punctuation dropped. Code tokens: identifiers,
numbers and operator characters, comments and blank lines dropped, every identifier kept (renaming variables does not
make code different).

Compared against every tasks/task-*/ folder and every platform copy uploads/submitted/task-*.zip (what the platform
holds), except the task's own id (a rework of the same task replaces it).
"""
import io
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_EXT = {".py", ".sh", ".r", ".jl", ".c", ".h", ".cpp", ".hpp", ".f", ".f90", ".m"}
# Refusal thresholds on the maximum score (see LESSONS_LEARNED "Similarity gate"). Measured on 2026-11-02 with this
# module: the refused pair 392708~393534 scores far above, independent tasks of ours score below.
MAX_INSTRUCTION = 0.50
MAX_SOLUTION = 0.50


def _words(text):
    return re.findall(r"[a-z]+|\d+(?:\.\d+)?", text.lower())


def _code_tokens(text):
    out = []
    for line in text.splitlines():
        line = re.sub(r"(^|\s)#.*$", "", line).strip()
        if line:
            out += re.findall(r"[A-Za-z_]\w*|\d+(?:\.\d+)?|[^\sA-Za-z_\d]", line)
    return out


def _shingles(tok, k):
    return {tuple(tok[i:i + k]) for i in range(max(len(tok) - k + 1, 0))}


def score(a, b):
    """Maximum of the three similarity scores of token lists a and b."""
    if not a or not b:
        return 0.0
    best = 0.0
    for k in (3, 8):
        sa, sb = _shingles(a, k), _shingles(b, k)
        if sa and sb:
            best = max(best, len(sa & sb) / min(len(sa), len(sb)))
    small, big = (a, b) if len(a) <= len(b) else (b, a)
    sb = _shingles(big, 5)
    covered = [False] * len(small)
    for i in range(len(small) - 4):
        if tuple(small[i:i + 5]) in sb:
            covered[i:i + 5] = [True] * 5
    return max(best, sum(covered) / len(small))


def _read_folder(d):
    ins = (d / "instruction.md").read_text(encoding="utf-8", errors="replace") if (d / "instruction.md").exists() else ""
    code = []
    sol = d / "solution"
    if sol.is_dir():
        for p in sorted(sol.rglob("*")):
            if p.is_file() and (p.suffix.lower() in CODE_EXT) and "__pycache__" not in p.parts:
                code.append(p.read_text(encoding="utf-8", errors="replace"))
    return ins, "\n".join(code)


def _read_zip(z):
    ins, code = "", []
    with zipfile.ZipFile(z) as zf:
        for n in sorted(zf.namelist()):
            parts = n.split("/")
            if parts[-1] == "instruction.md" and len(parts) <= 2:
                ins = zf.read(n).decode("utf-8", "replace")
            elif "solution" in parts and Path(n).suffix.lower() in CODE_EXT:
                code.append(zf.read(n).decode("utf-8", "replace"))
    return ins, "\n".join(code)


def corpus():
    """[(task id, source label, instruction tokens, code tokens)] of every task folder and platform copy."""
    out = []
    for d in sorted((ROOT / "tasks").glob("task-*")):
        if d.is_dir():
            ins, code = _read_folder(d)
            out.append((d.name[5:], f"tasks/{d.name}", _words(ins), _code_tokens(code)))
    for z in sorted((ROOT / "uploads" / "submitted").glob("task-*.zip")):
        ins, code = _read_zip(z)
        out.append((z.stem[5:], f"platform copy {z.name}", _words(ins), _code_tokens(code)))
    return out


def compare(task_id, src=None, docs=None):
    """[(instruction score, solution score, other id, label)] of task_id against every other task, worst first."""
    src = Path(src) if src else ROOT / "tasks" / f"task-{task_id}"
    ins, code = _read_folder(src)
    wi, wc = _words(ins), _code_tokens(code)
    res = []
    for oid, label, oi, oc in (docs if docs is not None else corpus()):
        if oid == str(task_id):
            continue
        res.append((score(wi, oi), score(wc, oc), oid, label))
    res.sort(key=lambda r: -max(r[0], r[1]))
    return res


def violations(task_id, src=None, docs=None):
    """Refusal messages: every other task the instruction or solution of task_id is too similar to."""
    out = []
    for si, sc, oid, label in compare(task_id, src, docs):
        if si > MAX_INSTRUCTION or sc > MAX_SOLUTION:
            out.append(f"too similar to #{oid} ({label}): instruction {si:.0%} (max {MAX_INSTRUCTION:.0%}), "
                       f"solution code {sc:.0%} (max {MAX_SOLUTION:.0%}). The platform refuses re-skins "
                       "(#392708 refused 2026-11-02 at 99 % / 88 % to #393534): a different problem, data and "
                       "solution, instruction and code written fresh, never an edit of another task")
    return out


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "all"
    docs = corpus()
    ids = sorted({d[0] for d in docs if d[1].startswith("tasks/")}) if arg == "all" else [arg]
    for tid in ids:
        res = compare(tid, docs=docs)
        rows = res if arg != "all" else res[:1]
        for si, sc, oid, label in rows:
            flag = "TOO SIMILAR" if si > MAX_INSTRUCTION or sc > MAX_SOLUTION else "ok"
            print(f"{tid}  vs #{oid:<7} instruction {si:5.0%}  solution {sc:5.0%}  {flag:<11}  {label}")
