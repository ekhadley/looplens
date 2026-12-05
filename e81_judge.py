#%% E81 step 2: gpt-6-luna on the readouts of e81_read.py.   python e81_judge.py <entry: v8p|v10>
# For every question off the sum route: the unchanged NDIF readout once more (r0, one draw; the harness run's verdict is its other draw), and the readout with the subtraction (ms)
# on its route's gen lines, two draws: runs/e81/j/<entry>_<set>_<group>_d<draw>/, group r0, chat (chat route, ms) or plain (plain route, ms).
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

import utils  # puts lens_eval on the path
from lens_eval.run import evaluate
from lens_eval import data

E = sys.argv[1]
READ = json.load(open(f"runs/e81/read_{E}.json"))
FIRST = {"v8p": "e60_v8p_{}", "v10": "s4_v9_{}"}[E]
for s, rows in READ.items():
    qs = data.read_questions(f"runs/{FIRST.format(s)}/rows.jsonl")
    for group, draws in (("r0", (1,)), ("chat", (1, 2)), ("plain", (1, 2))):
        ids = [i for i, r in rows.items() if r["route"] != "sum" and (group == "r0" or r["route"].startswith(group))]
        if not ids: continue
        subs = [{"id": i, "readouts": rows[i]["ndif" if group == "r0" else "ms"]} for i in ids]
        for d in draws:
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e81_{E}_{s}_{group}", model="gpt-6-luna", questions={i: qs[i] for i in ids}, out_dir=f"runs/e81/j/{E}_{s}_{group}_d{d}").result()
            failed = sum(r["status"] == "judge_failed" for r in map(json.loads, open(f"runs/e81/j/{E}_{s}_{group}_d{d}/results.jsonl")))
            print(f"{E} {s} {group} d{d}: {len(ids)} questions, calls {card['run']['judge_calls_made']}, judge_failed {failed}", flush=True)
            assert failed == 0, "judge failed: stop"
