#%% E47: which single tokens does gpt-6-luna accept as naming a gold of several tokens? A question with no accepted token cannot be passed by any lens under this judge.
#   .venv/bin/python e47_ceiling.py     judges runs/e47_ceiling/ and prints a table per family (rerunning reuses the judge calls)
# For every question of data/cand.jsonl, data/cand2.jsonl and data/clean.jsonl whose gold is two or more tokens, the judge gets one-line readouts:
#   piece  one piece of the gold's tokenization at rank 1, then filler tokens (up to 5 pieces: the first, the last, then the longest)
#   all    every piece of the gold in order, then filler tokens: the best a lens could do on one line
# Controls: `gold` (a one-token gold itself, 20 per family at most) and `none` (filler tokens only).
import json
import random
import sys
from collections import defaultdict

from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")  # the leaderboard's own scoring code
from lens_eval.run import evaluate

OUT = "runs/e47_ceiling"
FILLER = [" the", ",", " of", " and", " a", ".", " in", " to", " is", " that"]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
pieces = lambda s: [tok.decode([i]) for i in tok.encode(s, add_special_tokens=False)]

def candidates(gold: str) -> dict:
    """{kind: tokens at the front of the line} for a gold of several tokens."""
    spaced = pieces(" " + gold)
    seen, uniq = set(), []
    for p in spaced + pieces(gold):  # a piece counts once whatever its space; one-letter and punctuation pieces are left out
        if len(p.strip()) >= 2 and any(ch.isalnum() for ch in p) and p.strip() not in seen:
            seen.add(p.strip()); uniq.append(p)
    order = uniq[:1] + uniq[-1:] + sorted(uniq[1:-1], key=lambda p: -len(p.strip()))
    kinds = ["first", "last"] + ["mid"] * len(order)
    out = {f"{kinds[i]}:{p}": [p] for i, p in list(enumerate(dict.fromkeys(order)))[:5]}
    return {**out, "all": spaced}

random.seed(0)
questions, subs, meta = {}, [], {}
for name in ("cand", "cand2", "clean"):
    rows = [json.loads(line) for line in open(f"data/{name}.jsonl")]
    one = defaultdict(list)
    for q in rows:
        gold = q["intermediate"]
        n = min(len(pieces(gold)), len(pieces(" " + gold)))
        if n == 1:
            one[q["family"]].append(q)
            continue
        for kind, front in {**candidates(gold), "none": []}.items():
            sid = f"{q['id']}#{kind}"
            questions[sid] = {**q, "id": sid}
            subs.append({"id": sid, "readouts": [{"layer": 0, "tokens": (front + FILLER)[:10]}]})
            meta[sid] = (name, q["family"], q["id"], kind, n)
    for fam, qs in one.items():
        for q in random.sample(qs, min(20, len(qs))):
            front = min(pieces(q["intermediate"]), pieces(" " + q["intermediate"]), key=len)
            sid = f"{q['id']}#gold"
            questions[sid] = {**q, "id": sid}
            subs.append({"id": sid, "readouts": [{"layer": 0, "tokens": (front + FILLER)[:10]}]})
            meta[sid] = (name, fam, q["id"], "gold", 1)
print(f"{len(subs)} readouts to judge", flush=True)
card = evaluate(subs, name="e47_ceiling", model="gpt-6-luna", questions=questions, out_dir=OUT)
print("judge cost", card["run"]["judge_cost_usd"], "calls made", card["run"]["judge_calls_made"])

#%% Per family: questions with a gold of several tokens, how many have a single piece the judge accepts, how many pass with every piece on the line, and the controls.
results = {r["id"]: r for r in map(json.loads, open(f"{OUT}/results.jsonl"))}
assert all(r["status"] == "judged" for r in results.values()), [r for r in results.values() if r["status"] != "judged"][:3]
by_q, fam_of = defaultdict(dict), {}
for sid, (name, fam, qid, kind, n) in meta.items():
    by_q[qid][kind] = results[sid]["pass"]
    fam_of[qid] = (name, fam)
table = [{"id": qid, "set": fam_of[qid][0], "family": fam_of[qid][1], "accepted": [k for k, p in kinds.items() if p]} for qid, kinds in by_q.items()]
with open(f"{OUT}/table.jsonl", "w") as fh:
    fh.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in table)
print(f"{'set':6} {'family':13} {'multi':>5} {'piece':>5} {'first':>5} {'last':>5} {'all':>5} {'any':>5} {'none':>5} | one-token gold")
for key in sorted(set(fam_of.values())):
    qs = [kinds for qid, kinds in by_q.items() if fam_of[qid] == key]
    multi = [k for k in qs if "all" in k]
    count = lambda test: sum(1 for k in multi if test(k))
    piece = lambda k: any(p for kind, p in k.items() if kind[:4] in ("firs", "last", "mid:"))
    gold = [k["gold"] for k in qs if "gold" in k]
    print(f"{key[0]:6} {key[1]:13} {len(multi):5} {count(piece):5} {count(lambda k: any(p for kind, p in k.items() if kind.startswith('first'))):5} {count(lambda k: any(p for kind, p in k.items() if kind.startswith('last'))):5} "
          f"{count(lambda k: k['all']):5} {count(lambda k: piece(k) or k['all']):5} {count(lambda k: k['none']):5} | {sum(gold)} of {len(gold)}")
