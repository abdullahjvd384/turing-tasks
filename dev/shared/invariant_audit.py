"""Input-domain audit (Coverage check 2, 'input domain'): which generator settings are the SAME in every dataset.

Every setting that holds in all hidden (and development) datasets is an invariant a solver could hard-code. The rule
(CLAUDE.md, REVIEW_CHECKS A3 / C2): each invariant is either stated in instruction.md as a fact or varied across the
hidden sets, and the oracle may rely only on stated facts. This script lists
  1. every leaf of the SPECS table with one value across all specifications (constant parameters),
  2. every leaf whose set of values is small (<= 3 distinct) so the reviewer can check families / forms,
  3. every module-level numeric constant of the generator (fixed for all datasets by construction),
and, for each, whether its value or key name appears in instruction.md (a hint, not a proof: read each line).

usage: python dev/shared/invariant_audit.py tasks/task-<id>
"""
import importlib.util
import re
import sys
from pathlib import Path


def leaves(obj, prefix=""):
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from leaves(v, f"{prefix}.{k}" if prefix else str(k))
    elif isinstance(obj, (list, tuple)) and obj and all(isinstance(x, (list, tuple, dict)) for x in obj):
        for i, v in enumerate(obj):
            yield from leaves(v, f"{prefix}[{i}]")
    else:
        yield prefix, obj


def main(task):
    task = Path(task)
    spec = importlib.util.spec_from_file_location("gen", task / "tests" / "generate_data.py")
    G = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(G)
    ins = (task / "instruction.md").read_text(encoding="utf-8")
    specs = G.SPECS
    table = {}
    for name, sp in specs.items():
        for key, val in leaves({k: v for k, v in sp.items() if k != "seed"}):
            table.setdefault(re.sub(r"\[\d+\]", "[i]", key), {})[name] = repr(val)
    print(f"== {len(specs)} specifications: {', '.join(specs)}")
    print("== 1. parameters with ONE value in every specification (state them or vary them)")
    for key, vals in sorted(table.items()):
        distinct = set(vals.values())
        if len(distinct) == 1:
            v = next(iter(distinct))
            hint = "value in instruction" if v.strip("'\"") in ins else "NOT FOUND in instruction"
            print(f"  {key:30s} = {v:20s} [{hint}]")
    print("== 2. parameters with at most 3 distinct values (check forms / families)")
    for key, vals in sorted(table.items()):
        distinct = sorted(set(vals.values()))
        if 1 < len(distinct) <= 3:
            print(f"  {key:30s} {distinct}")
    print("== 3. module-level numeric constants of the generator (fixed by construction)")
    for k in sorted(vars(G)):
        v = getattr(G, k)
        if k.isupper() and isinstance(v, (int, float, tuple)) and not isinstance(v, bool):
            vs = str(v)
            nums = re.findall(r"\d+(?:\.\d+)?", vs)
            found = all(n in ins for n in nums) if nums else False
            print(f"  {k:14s} = {vs:24s} [{'in instruction' if found else 'check: NOT FOUND in instruction'}]")
    print("== 4. now list every RELATION the generator fixes (same law for two kinds of call, two draws from one law,")
    print("   independence, a shared factor) and check each is stated; the oracle may use only stated relations.")


if __name__ == "__main__":
    main(sys.argv[1])
