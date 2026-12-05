#%% E110, Tav side: the two training files of the rebuilt restart reader.
#   python e110_tr.py   -> data/e110v_tr.jsonl, data/e110v_targets.json (the validation reader) and data/e110f_tr.jsonl, data/e110f_targets.json (the final reader), and
#                          data/e110new.jsonl (the held-out rows of the nine new kinds and E84's families, for reading older readers on them)
# Rows: data/e107_tr.jsonl (21 trained units, and 12 kinds that no reader has trained on, named x-<family>), E100's END rows (kind end, at most CAP training rows),
# data/e110.jsonl (nine new kinds) and E84's visible families other than g-poem, which e107 has.
#   v: the x- kinds stay untrained; the new kinds in HOLD and E84's families are x- kinds too, every row of them a held-out row.
#   f: every kind is trained with a fifth of its items held out, but x-poem (workspace-bench's bank items) and g-held (the shape of the frozen family mcdm), which stay x- kinds.
import hashlib
import random
from collections import Counter, defaultdict

from mechtools import *

from utils import tok, U, scoring

CAP, LONG = 1500, 240
HOLD = ["stanza", "outcome"]  # drawn with random.Random(110) before any row was written: one of the delayed kinds, one of the others
UNTRAINED = ["x-poem", "g-held"]  # by their names in the source rows
load = lambda p: [json.loads(l) for l in open(p)]
fifth = lambda q: int(hashlib.md5(str(q.get("item_poem") or q.get("item") or q["id"]).encode()).hexdigest(), 16) % 5 == 0

base, T = load("data/e107_tr.jsonl"), json.load(open("data/e107_targets.json"))
end = [q | {"e55kind": "end"} for q in load("data/e100_tr_end.jsonl")]
end = [q for q in end if q["split"] == "sel"] + random.Random(0).sample([q for q in end if q["split"] != "sel"], CAP)
new = load("data/e110.jsonl")
g = [q | {"e55kind": q["family"]} for q in load("data/e84.jsonl") if q["family"] != "g-poem"]
by_norm = defaultdict(list)
for i, piece in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(piece)].append(i)
for q in g:
    options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
    T[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
g = [q for q in g if T[q["id"]]["gold"]]
T |= {q["id"]: json.load(open("data/e100_targets.json"))[q["id"]] for q in end} | json.load(open("data/e110_targets.json"))

x = lambda q: q | {"e55kind": "x-" + q["e55kind"], "split": "sel"}
gids = {q["id"] for q in g}
def final(q):
    k = q["e55kind"]
    if k in UNTRAINED: return q | {"e55kind": "x-" + k.removeprefix("x-"), "split": "sel"}
    if k.startswith("x-") or q["id"] in gids: return q | {"e55kind": k.removeprefix("x-"), "split": "sel" if fifth(q) else "train"}
    return q
v = base + end + [x(q) if q["e55kind"] in HOLD else q for q in new] + [x(q) for q in g]
f = [final(q) for q in base + end + new + g]
for name, rows in [("e110v", v), ("e110f", f)]:
    rows = [q for q in rows if len(tok(q["model_input"], add_special_tokens=False)["input_ids"]) <= LONG]
    assert len({q["id"] for q in rows}) == len(rows)
    with open(f"data/{name}_tr.jsonl", "w") as fh: fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    json.dump({q["id"]: T[q["id"]] for q in rows}, open(f"data/{name}_targets.json", "w"))
    c = Counter((q["e55kind"], q["split"] == "sel") for q in rows)
    print(f"{green}data/{name}_tr.jsonl: {len(rows)} rows, {sum(n for (k, s), n in c.items() if not s and not k.startswith('x-'))} training rows in {len({k for (k, s) in c if not s and not k.startswith('x-')})} kinds{endc}\n" + ", ".join(f"{k} {c[k, False]}/{c[k, True]}" for k in sorted({k for k, _ in c})))
ids = {q["id"] for q in load("data/e107_tr.jsonl")}
with open("data/e110new.jsonl", "w") as fh: fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in load("data/e110v_tr.jsonl") if q["split"] == "sel" and q["id"] not in ids and q["e55kind"] != "end")
