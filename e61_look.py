#%% E61: a closer look at one entry's answer-in-options run. Per family, the share of lines whose best-ranked named token names both the gold and the final answer (such a line casts no vote),
# and failing questions with each line's vote and top tokens.   python e61_look.py <entry> [family ...]
import json
import random
import sys
from collections import Counter, defaultdict

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")  # the leaderboard's own scoring code
from lens_eval import scoring

def jl(path: str) -> list[dict]: return [json.loads(l) for l in open(path)]

ENTRY, SHOW = sys.argv[1], sys.argv[2:]
D = f"runs/e61_{ENTRY}_swap"
rows = {r["id"]: r for r in jl(f"{D}/rows.jsonl")}
readouts = {r["id"]: r["readouts"] for r in jl(f"{D}/readouts.jsonl")}
calls = {c["id"]: c for c in jl(f"{D}/judge_calls.jsonl")}
res = {r["id"]: r for r in jl(f"{D}/results.jsonl")}

#%% ties: a line whose best token names two options casts no vote
tie = defaultdict(Counter)
for k, r in rows.items():
    named, _ = scoring.verified_mapping(calls[k]["parsed"], readouts[k], 5)
    gold = r["options"].index(r["intermediate"])
    ans = [o.strip().lower() for o in r["options"]].index(str(r["answer"]).strip().lower())
    for x in readouts[k]:
        ranks, f = named.get(x["layer"], {}), f"{r['set']}:{r['family']}"
        tie[f]["lines"] += 1
        if not ranks: continue
        top = {o for o, rank in ranks.items() if rank == min(ranks.values())}
        tie[f]["tie gold+answer"] += top == {gold, ans}
        tie[f]["names both"] += gold in ranks and ans in ranks
for f, c in tie.items(): print(f"{f:16s} lines {c['lines']:4d}  best token names gold and answer {c['tie gold+answer'] / c['lines']:.2f}  line names both somewhere {c['names both'] / c['lines']:.2f}")

#%% failing questions
random.seed(0)
for f in SHOW:
    fails = [k for k, r in rows.items() if f"{r['set']}:{r['family']}" == f and not res[k]["pass"]]
    for k in random.sample(fails, min(3, len(fails))):
        r = rows[k]
        print(f"\n{purple}{k}{endc} route {r['route']} ...{r['prompt'][-90:]!r} gold {r['intermediate']!r} answer {r['answer']!r} options {r['options']} votes {res[k]['votes']}")
        for x in readouts[k]: print(f"   {x['layer']:2d} {res[k]['layer_votes'].get(str(x['layer']), '-')!s:12.12s} {x['tokens'][:6]}")
