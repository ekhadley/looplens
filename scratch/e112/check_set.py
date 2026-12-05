# E112: data/e112_check.jsonl, the questions of the judged NDIF run that compares the candidate entries with the board entry: from data/e110_check.jsonl the A, B and C stand-ins whole,
# 30 typo, 20 multilingual and 6 of each small group; the final reader's held-out rows of the unfrozen families (and mcdm, which it never trains on) and 25 of each of E112's seven kinds.
import json, random
from collections import defaultdict
R = random.Random(112)
by = defaultdict(list)
for q in map(json.loads, open("data/e110_check.jsonl")): by[q["family"]].append(q)
keep = {"multihop": 999, "readout": 999, "arith2-eq": 999, "typo": 30, "multilingual": 20}
rows = [q for f, qs in by.items() for q in R.sample(qs, min(len(qs), keep.get(f, 6)))]
new = defaultdict(list)
for q in map(json.loads, open("data/e112f_tr.jsonl")):
    if q["split"] == "sel" and (q.get("source") == "e112" or q["e55kind"] in ("g-role", "g-cat", "g-code", "x-mcdm")): new[q["e55kind"]].append(q)
rows += [q for k, qs in new.items() for q in (qs if k.startswith(("g-", "x-")) else R.sample(qs, 25))]
assert len({q["id"] for q in rows}) == len(rows)
with open("data/e112_check.jsonl", "w") as fh: fh.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
print(len(rows), {k: len(v) for k, v in new.items()})
