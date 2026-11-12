"""Assemble tasks/task-404488/tests/generate_data.py from the prototype gen.py (ship specs only, 30 days)."""
import re

s = open("gen.py", encoding="utf-8").read()
body = s[s.index("def M3(*rows):"):]
body = body.replace('BENCH_G = {k + "g": dict(v, seed=v["seed"] + 50, g=[.6, .6, .6]) for k, v in BENCH.items()}\n'
                    'SPECS = dict(BENCH)\nSPECS.update(BENCH_G)\nSPECS.update(SHIP)', "SPECS = SHIP")
body = body.replace("days=21", "days=N_DAYS")


def scale(m):
    vals = [float(x) for x in m.group(1).split(",")]
    return "m=[" + ", ".join(f"{0.85 * v:.5f}" for v in vals) + "]"


body = re.sub(r"m=\[([0-9., ]+)\]", scale, body)
body = body[:body.index("def write_dataset(")]
body = body.replace(
    '    levgrid = np.zeros((D, int(np.ceil(t_end / 60.0))))\n    for i in range(D):\n'
    '        br, v = level_path(rng, spec["level"], t_end)\n'
    '        gmid = (np.arange(levgrid.shape[1]) + 0.5) * 60.0\n'
    '        levgrid[i] = v[np.searchsorted(br, gmid, side="right") - 1]',
    '    for i in range(D):\n        br, v = level_path(rng, spec["level"], t_end)')
body = body.replace("sup=np.asarray(sup), nlost=nlost, levgrid=levgrid)", "sup=np.asarray(sup), nlost=nlost)")
assert "levgrid" not in body and "BENCH" not in body
head = open("shipped_head.txt", encoding="utf-8").read()
tail = open("shipped_tail.txt", encoding="utf-8").read()
open("../../../tasks/task-404488/tests/generate_data.py", "w", encoding="utf-8", newline="\n").write(
    head + body.rstrip() + "\n\n\n" + tail)
print("written")
