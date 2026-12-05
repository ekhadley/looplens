#%% E107, Tav side: the training file of the edit-visit and rank sweep. data/e102_tr.jsonl (27 kinds) with at most CAP training rows per kind and no row over LONG tokens, plus rows
#   that no run trains on, as held-out rows of kinds named x-<family>: E101's (E98's test kinds and the rhymes) and E92's seven test kinds.
#   python e107_data.py    -> data/e107_tr.jsonl, data/e107_targets.json (token ids of each row's gold and options)
import random
from collections import Counter, defaultdict

from mechtools import *

from utils import tok, U, write_questions, scoring

CAP, LONG = 1500, 240
rows = [json.loads(l) for l in open("data/e102_tr.jsonl")]
targets = json.load(open("data/e102_targets.json"))
old = [q for q in map(json.loads, open("data/e101_tr.jsonl")) if q["e55kind"].startswith("x-")]
targets |= {q["id"]: json.load(open("data/e101_targets.json"))[q["id"]] for q in old} if old else {}
new = [q | {"e55kind": "x-" + q["family"].removeprefix("e92-"), "split": "sel"} for q in map(json.loads, open("data/e92test.jsonl"))]
by_norm = defaultdict(list)
for i, piece in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(piece)].append(i)
for q in new:
    options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
    targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
new = [q for q in new if targets[q["id"]]["gold"]]  # a gold of several tokens has no exact token: left out
random.seed(0)
per = defaultdict(list)
for q in rows: per[q["e55kind"], q["split"] == "sel"].append(q)
kept = [q for (kind, sel), qs in per.items() for q in (qs if sel or len(qs) <= CAP else random.sample(qs, CAP))]
out = [q for q in kept + old + new if len(tok(q["model_input"], add_special_tokens=False)["input_ids"]) <= LONG]
assert len({q["id"] for q in out}) == len(out)
write_questions("data/e107_tr.jsonl", out)
json.dump({q["id"]: targets[q["id"]] for q in out}, open("data/e107_targets.json", "w"))
c = Counter((q["e55kind"], q["split"] == "sel") for q in out)
print(f"{green}data/e107_tr.jsonl: {len(out)} rows ({len(kept) + len(old) + len(new) - len(out)} over {LONG} tokens left out){endc}\n" + ", ".join(f"{k} {c[k, False]}/{c[k, True]}" for k in sorted({k for k, _ in c})))
