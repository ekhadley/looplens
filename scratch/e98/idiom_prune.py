import re, subprocess
out = subprocess.run([".venv/bin/python", "e98_check.py", "check", "idiom"], capture_output=True, text=True)
bad = {int(m.group(1)) for m in re.finditer(r"^row (\d+) ", out.stdout + out.stderr, re.M)}
p = "data/e98/raw/idiom.jsonl"
rows = open(p).read().splitlines()
open(p, "w").write("".join(r + "\n" for i, r in enumerate(rows, 1) if i not in bad))
print(len(bad), "dropped")
