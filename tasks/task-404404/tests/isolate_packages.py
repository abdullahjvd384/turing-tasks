"""Build step of the verifier image (tests/Dockerfile, run once as root): hide from the submitted program every
installed package it may not use.

The instruction allows Python 3.11's standard library and numpy, scipy, pandas and numba, with the packages these
four install as their own dependencies. The image also holds the test tooling (pytest and its plugins and
dependencies), pip, setuptools and wheel. Each distribution outside the permitted set (PERMITTED: the four and,
recursively, every distribution they require without extras, read from the installed metadata) is moved, code and
metadata alike, from site-packages into VERIFIER_SITE, a directory only root can enter (mode 0700). The verifier's
own Python (root) finds it there through PYTHONPATH (tests/Dockerfile, tests/test.sh). The program runs as the
unprivileged runner, for which the kernel refuses every access below VERIFIER_SITE: the files can be neither listed,
opened nor stat-ed, so no interpreter option (python3 -S, -I, -E), sys.path entry, file-path loader, zipimport or
change to the import system can load them, and an import of their names finds nothing in site-packages, not even an
empty namespace package. The pip and setuptools wheels that the standard library bundles for ensurepip become
root-only as well. tests/test_state.py (test_package_allowlist) checks the result as the runner on every grading run.

usage (tests/Dockerfile): RUN python3 /tests/isolate_packages.py
"""
import importlib.metadata as md
import os
import re
import shutil
import sys
import sysconfig
from pathlib import Path

ALLOWED = ("numpy", "scipy", "pandas", "numba")
VERIFIER_SITE = Path("/opt/verifier-site")


def norm(name):
    return re.sub(r"[-_.]+", "-", name or "").lower()


def permitted(dists):
    """The four allowed distributions and, recursively, every distribution they require (Requires-Dist without
    extras: an extra is never installed with the package itself)."""
    keep, todo = set(), list(ALLOWED)
    while todo:
        name = norm(todo.pop())
        if name in keep or name not in dists:
            continue
        keep.add(name)
        for req in dists[name].requires or []:
            if not re.search(r"\bextra\s*==", req):
                todo.append(re.match(r"[A-Za-z0-9._-]+", req).group(0))
    return keep


def main():
    site = Path(sysconfig.get_paths()["purelib"]).resolve()
    if Path(sysconfig.get_paths()["platlib"]).resolve() != site:
        sys.exit("isolate_packages: purelib and platlib differ; extend this script")
    dists = {norm(d.metadata["Name"]): d for d in md.distributions(path=[str(site)])}
    keep = permitted(dists)
    missing = set(map(norm, ALLOWED)) - keep
    if missing:
        sys.exit(f"isolate_packages: allowed packages not installed: {sorted(missing)}")
    kept_entries = set()
    for name in keep:
        for f in dists[name].files or []:
            parts = Path(f).parts
            if parts and parts[0] != "..":
                kept_entries.add(parts[0] if parts[0] != "__pycache__" else "/".join(parts[:2]))
    VERIFIER_SITE.mkdir(parents=True, exist_ok=True)
    os.chown(VERIFIER_SITE, 0, 0)
    os.chmod(VERIFIER_SITE, 0o700)
    moved = []
    for name in sorted(set(dists) - keep):
        d = dists[name]
        entries = {Path(d._path).name}                       # the .dist-info directory
        for f in d.files or []:
            parts = Path(f).parts
            if parts and parts[0] != "..":
                entries.add(parts[0] if parts[0] != "__pycache__" else "/".join(parts[:2]))
        for entry in sorted(entries - kept_entries):
            src = site / entry
            if not os.path.lexists(src):
                continue
            dst = VERIFIER_SITE / entry
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            moved.append(entry)
    bundled = Path(sysconfig.get_paths()["stdlib"]) / "ensurepip" / "_bundled"
    if bundled.is_dir():
        for p in [bundled, *bundled.rglob("*")]:
            os.chown(p, 0, 0, follow_symlinks=False)
            if not p.is_symlink():
                os.chmod(p, p.stat().st_mode & 0o700)
    print("isolate_packages: permitted distributions:", ", ".join(sorted(keep)))
    print("isolate_packages: moved to", VERIFIER_SITE, "(root only):", ", ".join(moved))
    print("isolate_packages: root-only:", bundled)


if __name__ == "__main__":
    main()
