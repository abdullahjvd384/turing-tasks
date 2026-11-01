"""Replace the control character in README.md (a backspace where the TeX macro bar-e was meant)."""
p = "tasks/task-393545/README.md"
s = open(p, encoding="utf-8").read()
bs = chr(92)
n = s.count(chr(8))
s = s.replace(chr(8) + "ar e", bs + "bar e")
open(p, "w", encoding="utf-8", newline="\n").write(s)
print("backspaces before", n, "after", s.count(chr(8)))
