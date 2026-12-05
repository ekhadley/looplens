#%% E51: a second gpt-6-luna draw of existing harness readouts. Copies a run's entry snapshot and the readouts of the chosen families into runs/e51_<name>/ (no judge files),
#   so `python harness.py judge e51_<name>` judges them afresh without touching the source run.
#   python e51_redraw.py <source run> <new name> [families...]
import json
import os
import shutil
import sys

from mechtools import *

SRC, NAME, FAMS = f"runs/{sys.argv[1]}", f"runs/{sys.argv[2]}", set(sys.argv[3:])
assert NAME.startswith("runs/e51_") and not os.path.exists(NAME), NAME
rows = [q for q in map(json.loads, open(f"{SRC}/rows.jsonl")) if not FAMS or q["family"] in FAMS]
ids = {q["id"] for q in rows}
outs = [r for r in map(json.loads, open(f"{SRC}/out/readouts.jsonl")) if r["id"] in ids]
assert len(outs) == len(ids), (len(outs), len(ids))
os.makedirs(f"{NAME}/out")
shutil.copytree(f"{SRC}/entry", f"{NAME}/entry")
shutil.copy(f"{SRC}/entry.json", f"{NAME}/entry.json")
for fn, xs in (("rows.jsonl", rows), ("out/readouts.jsonl", outs)):
    with open(f"{NAME}/{fn}", "w") as f: f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in xs)
print(f"{green}{NAME}: {len(rows)} questions from {SRC}{endc}")
