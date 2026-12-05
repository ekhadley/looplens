#%% E96 follow-up, arm B's training rows: data/e93rs_tr.jsonl (E87's rows plus E93's planned-word rows, kind plan) plus the couplet rows of data/e96_tr.jsonl -> data/e96b_tr.jsonl,
# without the couplets that share a first line with a g-poem or poem question (the other render of an eval couplet), and data/e93rs_targets.json plus the couplet targets of data/e96_targets.json -> data/e96b_targets.json.
from mechtools import *

ev = [q for q in map(json.loads, open("data/e84.jsonl")) if q["family"] == "g-poem"] + [q for q in map(json.loads, open("data/cand2.jsonl")) if q["family"] == "poem"]
banned = {q["prompt"].rstrip("\n").split("\n")[-1].strip().lower() for q in ev}  # e95_box.py's eval_line: a couplet that is the other render of an eval couplet shares its first line
couplets = [json.loads(l) for l in open("data/e96_tr.jsonl")]
print(f"{len([q for q in couplets if q['line_one'].strip().lower() in banned])} couplet rows share a first line with g-poem or poem and are dropped")
couplets = [q for q in couplets if q["line_one"].strip().lower() not in banned]
mine = json.load(open("data/e96_targets.json"))
targets = json.load(open("data/e93rs_targets.json")) | {q["id"]: mine[q["id"]] for q in couplets}
rows = open("data/e93rs_tr.jsonl").read()
assert not {json.loads(l)["id"] for l in rows.splitlines()} & {q["id"] for q in couplets}
with open("data/e96b_tr.jsonl", "w") as f: f.write(rows + "".join(json.dumps(q, ensure_ascii=False) + "\n" for q in couplets))
json.dump(targets, open("data/e96b_targets.json", "w"))
kinds = Counter((json.loads(l)["e55kind"], json.loads(l)["split"]) for l in open("data/e96b_tr.jsonl"))
print(f"{green}data/e96b_tr.jsonl{endc}", dict(kinds))
