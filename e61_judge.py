#%% E61: judge an entry's stored readouts again with gpt-6-luna, with one distractor replaced by the question's final answer (e61_opts.with_answer). No NDIF runs.
#   python e61_judge.py <entry> swap    runs/e61_<entry>_swap: the eligible questions with the final answer among the options
#   python e61_judge.py <entry> orig2   runs/e61_<entry>_orig2: the same questions with their original options, a further judge draw
#   python e61_judge.py <entry> make    builds the rows and prints the counts, no judge call
# A question's key is "<set>|<id>". Each run folder holds rows.jsonl (the judged rows, with `set`, `route` and `src`, the run its readouts come from), readouts.jsonl,
# and the evaluator's judge_calls.jsonl, results.jsonl and score_card.json.
import json
import os
import sys
from collections import Counter

from mechtools import *

from e61_opts import with_answer

sys.path.append("looped-lens-challenge/final-evals")  # the leaderboard's own scoring code
from lens_eval import data
from lens_eval.run import evaluate

ENTRY, MODE = sys.argv[1], sys.argv[2]
SETS = ["abc", "shift", "cand", "cand2"]
SOURCES = {  # entry -> {set: run folder with rows.jsonl, out/readouts.jsonl and table.jsonl}
    "v10": {s: f"s4_v9_{s}" for s in SETS},  # with the chat-route questions from s4_v9c_chat, below
    "v8": {s: f"s4_v8_{s}" for s in SETS},
    "v8_plain": {s: f"e60_v8p_{s}" for s in SETS},
    "base-logit": {s: f"{s}_base_logit-app" for s in SETS[1:]},
    "base-jlens": {s: f"{s}_base_jlens-app" for s in SETS[1:]},
}

def jl(path: str) -> list[dict]: return [json.loads(l) for l in open(path)]

def load(run: str) -> tuple[dict, dict, dict]:
    """A run's rows, readouts and routes, each by question id."""
    rows = {q["id"]: q for q in jl(f"runs/{run}/rows.jsonl")}
    got = {r["id"]: r["readouts"] for r in jl(f"runs/{run}/out/readouts.jsonl")}
    route = {x["id"]: x["route"] for x in jl(f"runs/{run}/table.jsonl")}
    assert set(rows) == set(got) == set(route), run
    return rows, got, route

#%% the entry's eligible questions and their readouts
rows, readouts = [], {}
for s, run in SOURCES[ENTRY].items():
    qs, got, route = load(run)
    for i, q in qs.items():
        swapped = with_answer(q)
        if swapped is None: continue
        key = f"{s}|{i}"
        rows.append((swapped if MODE != "orig2" else q) | {"id": key, "set": s, "route": route[i], "src": run})
        readouts[key] = got[i]
if ENTRY == "v10":
    qs, got, route = load("s4_v9c_chat")
    by_key = {r["id"]: r for r in rows}
    for i, q in qs.items():
        key = f"{q['family'].split(':')[0]}|{i}"
        if key not in by_key: continue
        assert by_key[key]["prompt"] == q["prompt"], key
        by_key[key] |= {"route": route[i], "src": "s4_v9c_chat"}
        readouts[key] = got[i]

D = f"runs/e61_{ENTRY}_{MODE}"
print(f"{cyan}{D}: {len(rows)} questions; by set {dict(Counter(r['set'] for r in rows))}; by route {dict(Counter(r['route'] for r in rows))}; by source {dict(Counter(r['src'] for r in rows))}{endc}")
print(f"{gray}{dict(Counter(r['set'] + ':' + r['family'] for r in rows))}{endc}")
if MODE == "make": sys.exit()

#%% judge
os.makedirs(D, exist_ok=True)
with open(f"{D}/rows.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
with open(f"{D}/readouts.jsonl", "w") as f: f.writelines(json.dumps({"id": k, "readouts": v}, ensure_ascii=False) + "\n" for k, v in readouts.items())
qs = data.read_questions(f"{D}/rows.jsonl")
card = evaluate([{"id": k, "readouts": readouts[k]} for k in qs], name=f"e61_{ENTRY}_{MODE}", model="gpt-6-luna", questions=qs, out_dir=D)
print(f"{green}{D}: overall {card['overall']}; {card['run']['judge_calls_made']} new judge calls, {card['run']['judge_calls_reused']} reused{endc}")
