"""copy every dataset (development and hidden) into dev/task-393545/work/<name>/ under the documented file names"""
import os, shutil
T = "tasks/task-393545"
W = "dev/task-393545/work"
for name in [f"dataset_{i}" for i in (1, 2, 3)] + [f"hidden_{i}" for i in range(1, 7)]:
    src = f"{T}/environment/data/{name}" if name.startswith("dataset") else f"{T}/tests/data/{name}"
    pre = "" if name.startswith("dataset") else "hidden_"
    os.makedirs(f"{W}/{name}", exist_ok=True)
    for f in ("log.csv", "programme.json", "schemes.json"):
        shutil.copyfile(f"{src}/{pre}{f}", f"{W}/{name}/{f}")
print("ok")
