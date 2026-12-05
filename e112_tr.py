#%% E112, Tav side: the two training files of the restart reader of the second round.
#   python e112_tr.py   -> data/e112v_tr.jsonl, data/e112v_targets.json (the validation reader): E110's final file (data/e110f_tr.jsonl: 54 trained kinds, x-poem and x-g-held untrained) and
#                          the seven kinds of data/e112.jsonl, a fifth of whose items are held-out rows. The families of data/frozen are not in it: this is the reader they are scored on.
#                          data/e112f_tr.jsonl, data/e112f_targets.json (the final reader): the same, with g-held and the generated families of data/frozen (g-role, g-cat, g-code; the
#                          user unfroze them on 2026-11-30) trained, a fifth of each held out. The two families of workspace-bench bank items stay untrained in both: x-poem and x-mcdm.
#                          data/e112new.jsonl, the held-out rows of the seven kinds, for reading older readers on them.
import hashlib
from collections import Counter, defaultdict

from mechtools import *

from utils import tok, U, scoring

LONG = 240
load = lambda p: [json.loads(l) for l in open(p)]
fifth = lambda q: int(hashlib.md5(str(q.get("item") or q["id"]).encode()).hexdigest(), 16) % 5 == 0
short = lambda rows: [q for q in rows if len(tok(q["model_input"], add_special_tokens=False)["input_ids"]) <= LONG]
new = load("data/e112.jsonl")
v = short(load("data/e110f_tr.jsonl") + new)
T = json.load(open("data/e110f_targets.json")) | json.load(open("data/e112_targets.json"))
by_norm = defaultdict(list)
for i, piece in enumerate(tok.batch_decode([[i] for i in range(len(U))])): by_norm[scoring._norm(piece)].append(i)
fz = load("data/frozen/e84f.jsonl")
for q in fz:
    options = [sorted(by_norm[scoring._norm(o)]) for o in q["options"]]
    T[q["id"]] = {"gold": options[q["options"].index(q["intermediate"])], "options": options, "gold_index": q["options"].index(q["intermediate"])}
fz = [q | ({"e55kind": "x-mcdm", "split": "sel"} if q["family"] == "mcdm" else {"e55kind": q["family"], "split": "sel" if fifth(q) else "train"}) for q in fz if T[q["id"]]["gold"]]
f = short([q | {"e55kind": "g-held", "split": "sel" if fifth(q) else "train"} if q["e55kind"] == "x-g-held" else q for q in v] + fz)
for name, rows in [("e112v", v), ("e112f", f)]:
    assert len({q["id"] for q in rows}) == len(rows)
    with open(f"data/{name}_tr.jsonl", "w") as fh: fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
    json.dump({q["id"]: T[q["id"]] for q in rows}, open(f"data/{name}_targets.json", "w"))
    c = Counter((q["e55kind"], q["split"] == "sel") for q in rows)
    trained = {k for (k, s) in c if not s and not k.startswith("x-")}
    late = sorted({q["e55kind"] for q in new + fz} | {"g-held", "x-g-held"})
    print(f"{green}data/{name}_tr.jsonl: {len(rows)} rows, {sum(c[k, False] for k in trained)} training rows in {len(trained)} kinds{endc}\n" + ", ".join(f"{k} {c[k, False]}/{c[k, True]}" for k in late if c[k, False] + c[k, True]))
with open("data/e112new.jsonl", "w") as fh: fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in v if q["split"] == "sel" and q.get("source") == "e112")
