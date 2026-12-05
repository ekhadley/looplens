#%% E30: plain-text renders with newlines for the one-step kinds of trainset2.py, which has none (its formats are cc, stc, comp, q, imp). Every gated one-step question of
# data/v2{a,b,c}.jsonl (groups know and proc; the model answered it, so the gate carries over) gets one new plain-text render, drawn at random:
#   qa   "Question: {question}\nAnswer:"      qaq  "Q: {question}\nA:"      qnl  "{question}\n"           (from the q and imp formats)
#   snl  "{sentence}\n"                       csl  "Complete the sentence with one word:\n{sentence}"           (from the cc, stc and comp formats)
# The split stays the source row's (a held-out kind stays held out), and so do the options, so the targets are the source row's.
#   python e30_nl.py    data/e30nl.jsonl (all), data/e30nlsel.jsonl (the held-out kinds only, for scoring both read rules), data/e30nl_targets.json (id -> the source row's targets)
import random

from mechtools import *

STC = "Complete the sentence with one word: "
rng = random.Random("e30nl")
targets = json.load(open("data/sup_targets2.json"))
rows, tgt = [], {}
for s in ["v2a", "v2b", "v2c"]:
    for q in map(json.loads, open(f"data/{s}.jsonl")):
        if q["group"] not in ("know", "proc"): continue
        if q["fmt"] in ("q", "imp"):
            fmt = rng.choice(["qa", "qaq", "qnl"])
            text = {"qa": f"Question: {q['prompt']}\nAnswer:", "qaq": f"Q: {q['prompt']}\nA:", "qnl": q["prompt"] + "\n"}[fmt]
        else:
            sent = q["prompt"].removeprefix(STC)
            fmt = rng.choice(["snl", "csl"])
            text = {"snl": sent + "\n", "csl": STC.rstrip() + "\n" + sent}[fmt]
        new = q | {"id": f"{q['id']}-nl{fmt}", "prompt": text, "model_input": text, "fmt": f"nl:{fmt}", "from_fmt": q["fmt"]}
        rows.append(new)
        tgt[new["id"]] = targets[q["id"]]
with open("data/e30nl.jsonl", "w") as f:
    f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows)
with open("data/e30nlsel.jsonl", "w") as f:
    f.writelines(json.dumps(q, ensure_ascii=False) + "\n" for q in rows if q["split"] == "sel")
json.dump(tgt, open("data/e30nl_targets.json", "w"))
print(f"{green}data/e30nl.jsonl: {len(rows)} questions{endc}", Counter((q["fmt"], q["split"]) for q in rows).most_common(), Counter(q["group"] for q in rows))
