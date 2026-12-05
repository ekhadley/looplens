#%% E101, Tav side: the training file of the leave-kinds-out readers. data/e98rs93_tr.jsonl (E87's file, E98's delayed-plan rows of the training kinds, E93's planned-word rows) plus
#   rows that no run trains on, as held-out rows of kinds named x-<family>: E98's test kinds (transl, pattern, scene) and the rhymes (g-poem as built, poem).
#   python e101_data.py    -> data/e101_tr.jsonl, data/e101_targets.json (token ids of each row's gold and options, as e93_data.py builds them)
from collections import Counter, defaultdict

from mechtools import *

from utils import tok, U, write_questions, scoring

rows = [json.loads(l) for l in open("data/e98rs93_tr.jsonl")]
targets = json.load(open("data/e98rs93_targets.json"))
extra = [q for q in map(json.loads, open("data/e98.jsonl")) if q["split"] == "test"] + [json.loads(l) for l in open("data/e98_rhyme.jsonl")]
extra = [q | {"e55kind": "x-" + q["family"].removeprefix("e98-"), "split": "sel"} for q in extra]
by_norm = defaultdict(list)
for i, piece in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(piece)].append(i)
for q in extra:
    options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
    assert options[q["options"].index(q["intermediate"])], (q["id"], q["intermediate"])  # a distractor of several tokens gets no ids: no exact token names it
    targets[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
assert not {q["id"] for q in extra} & {q["id"] for q in rows}
write_questions("data/e101_tr.jsonl", rows + extra)
json.dump(targets, open("data/e101_targets.json", "w"))
print(f"{green}data/e101_tr.jsonl: {len(rows)} + {len(extra)} rows{endc}", sorted(Counter((q["e55kind"], q["split"]) for q in rows + extra).items()))
