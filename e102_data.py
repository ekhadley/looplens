#%% E102, Tav side: the broadest training file for v11m's three restart readers. Arm B's rows (data/e96b_tr.jsonl: E87's file, E93's planned-word rows, kind plan, and the couplets, kind poem)
#   plus E98's delayed-plan rows of its training kinds (kind dplan, from data/e98rs_tr.jsonl) and E92's rows of its 15 training kinds (from data/e92rs_tr.jsonl).
#   python e102_data.py    -> data/e102_tr.jsonl, data/e102_targets.json, data/e102_focus.txt (the new kinds, for e96_box_restart.py's focus=)
# Held out of every reader: E92's 7 test kinds, E93's sel kinds (contrast, endjob), E98's test kinds (transl, pattern, scene), and the eval families.
from collections import Counter

from mechtools import *

rows = [json.loads(l) for l in open("data/e96b_tr.jsonl")]
targets = json.load(open("data/e96b_targets.json"))
have = {q["id"] for q in rows}
dplan = [q for q in map(json.loads, open("data/e98rs_tr.jsonl")) if q["e55kind"] == "dplan"]
e92 = [q for q in map(json.loads, open("data/e92rs_tr.jsonl")) if q["id"] not in have and q["family"].startswith("e92-")]
t98, t92 = json.load(open("data/e98rs_targets.json")), json.load(open("data/e92_targets.json"))
assert not {q["id"] for q in dplan + e92} & have and len({q["id"] for q in dplan + e92}) == len(dplan + e92)
test92 = {q["family"] for q in map(json.loads, open("data/e92test.jsonl"))}
assert not {q["family"] for q in e92} & test92, "an E92 test kind is in the training rows"
targets |= {q["id"]: t98[q["id"]] for q in dplan} | {q["id"]: t92[q["id"]] for q in e92}
out = rows + dplan + e92
with open("data/e102_tr.jsonl", "w") as f: f.write("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out))
json.dump(targets, open("data/e102_targets.json", "w"))
new = sorted({"poem", "plan", "dplan"} | {q["e55kind"] for q in e92})
open("data/e102_focus.txt", "w").write(",".join(new))
c = Counter((q["e55kind"], q["split"]) for q in out)
print(f"{green}data/e102_tr.jsonl: {len(out)} rows{endc}; new kinds {new}: train {sum(n for (k, s), n in c.items() if k in new and s == 'train')}, sel {sum(n for (k, s), n in c.items() if k in new and s == 'sel')}")
