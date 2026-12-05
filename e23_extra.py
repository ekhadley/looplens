#%% E23: the 49 items of workspace-bench's two-step arithmetic that data/arith2.jsonl leaves out (48 with a negative first step, which is two tokens, '-' and the digits,
# and one with 1140, which is '114' '0'), in the renders `{e} = ` and `{e}=`, read with mingly's lens (e23_mingly.py) and our a2x-L at 42-47, judged with the luna table,
# exact matching and gpt-6-luna (the table and exact matching cannot count a one-token readout as naming a two-token value; luna might).
# Distractors are the gold +-1 and +-10, so the positive value of a negative first step is not among the options.
#   MINGLY_LENS=<path to lens.safetensors> python -I e23_extra.py
import sys
sys.path.insert(0, "/home/ek/wgmn/looplens")
import json
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import harvest_questions, question_row, write_questions, TableJudge, evaluate, local
from lineups import VOCAB, sup_lens
from e23_mingly import translated, VISITS as MINGLY_VISITS

BANK = json.load(open("/home/ek/wgmn/workspace-bench/adapted/inkling-2-mini/arithmetic_intermediates.json"))["items"]
LOCAL = {json.loads(l)["id"].split("-", 2)[2] for l in open("data/arith2.jsonl")}
REF = json.loads(open("data/arith2.jsonl").readline())  # task_type and rules as in the local test
RENDERS = {"eq": lambda e: f"{e} = ", "tight": lambda e: e.replace(" ", "") + "="}
rows = []
for it in (it for it in BANK if it["name"] not in LOCAL):
    g = int(it["first_value"])
    for r, render in RENDERS.items():
        rows.append(question_row(id=f"arith2x-{r}-{it['name']}", family=f"arith2x-{r}", kind=it["variant"], prompt=render(it["expr"]), model_input=render(it["expr"]), intermediate=str(g), answer=it["answer"],
                                 distractors=[str(g + d) for d in (-10, -1, 1, 10)], task_type=REF["task_type"], rules=REF["rules"], source="wsb", split="test", render=r))
QS = write_questions("data/arith2x.jsonl", rows)
print(f"data/arith2x.jsonl: {len(rows)} questions")
harvest_questions(rows, "acts/arith2x")

H = t.stack([t.load(f"acts/arith2x/{q['id']}.pt")[:, -1] for q in rows])  # [n, 48, d], the state entering each visit at the last token
a2, _, _ = sup_lens("a2x-L")
toks = {"a2x-L": {}, "mingly-v1": {}}
for q, h in zip(rows, H):
    top = a2(local, h.cuda()).topk(10).indices.tolist()
    toks["a2x-L"][q["id"]] = {v: [VOCAB[j] for j in top[v]] for v in range(42, 48)}
for v in MINGLY_VISITS:
    scores, _ = translated(H[:, v].cuda(), v)
    for q, row in zip(rows, scores.topk(10).indices.tolist()):
        toks["mingly-v1"].setdefault(q["id"], {})[v] = [VOCAB[k] for k in row]
json.dump(toks, open("runs/lineups/e23_arith2x_tokens.json", "w"), ensure_ascii=False)

res = {}
for src, per_q in toks.items():
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": x} for v, x in r.items()]} for i, r in per_q.items()]
    for judge in ["luna-table", "string-match", "gpt-6-luna"]:
        name = f"e23_arith2x_{src}_{judge}"
        card = ThreadPoolExecutor().submit(evaluate, subs, name=name, model=judge, judge=TableJudge() if judge == "luna-table" else None, questions=QS, out_dir=f"runs/{name}").result()
        p = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}
        for r in RENDERS:
            ids = [q["id"] for q in rows if q["render"] == r]
            neg = [i for i in ids if QS[i]["intermediate"].startswith("-")]
            res[f"{src}/{r}/{judge}"] = {"pass": sum(p[i] for i in ids), "n": len(ids), "neg_pass": sum(p[i] for i in neg), "neg_n": len(neg), "1140": [p[i] for i in ids if QS[i]["intermediate"] == "1140"]}
            print(f"{src:10s} {r:5s} {judge:12s}: {res[f'{src}/{r}/{judge}']}  (judge cost ${card['run']['judge_cost_usd']})")
json.dump(res, open("runs/lineups/e23_arith2x.json", "w"), indent=1)
