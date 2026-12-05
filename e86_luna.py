#%% E86: gpt-6-luna on the stored-state lineup at <|message_model|> for the six request families, each family read with the lineup chosen on the other five (e86_map.choose).
#   python e86_luna.py    -> runs/e86_mm_lofo/ (judge calls, results), runs/e86/luna.json
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, evaluate, data
from e86_map import LENSES, REQUEST, questions, positions, choose, passes, show

Q, votes = questions(), t.load("runs/e86/votes.pt", weights_only=False)
full = {i: q for f in ("data/um.jsonl", "data/umgen.jsonl", "data/e84.jsonl") for i, q in data.read_questions(f).items()}
by_fam = {f: [i for i, q in Q.items() if q["family"] == f] for f in REQUEST}
MM = {i: positions(Q[i])[8] for f in REQUEST for i in by_fam[f]}
V = {f: np.stack([votes[i][:, :, MM[i]] for i in by_fam[f]]) for f in REQUEST}
subs, lineups, table = [], {}, {}
for f in REQUEST:
    lineups[f] = sorted(choose([V[g] for g in REQUEST if g != f]), key=lambda x: x[1])
    table[f] = float(passes(V[f], lineups[f]).mean())
    tops = t.load(f"runs/e86/tops/{f}.pt")
    subs += [{"id": i, "readouts": [{"layer": v, "tokens": [tok.decode([j]) for j in tops[i][l, v, MM[i]].tolist()]} for l, v in lineups[f]]} for i in by_fam[f]]
card = ThreadPoolExecutor().submit(evaluate, subs, name="e86_mm_lofo", model="gpt-6-luna", questions={s["id"]: full[s["id"]] for s in subs}, out_dir="runs/e86_mm_lofo").result()
res = {r["id"]: r for r in map(json.loads, open("runs/e86_mm_lofo/results.jsonl"))}
assert all(r["status"] == "judged" for r in res.values()), Counter(r["status"] for r in res.values())
out = {f: {"n": len(by_fam[f]), "lineup": [[LENSES[l], v] for l, v in lineups[f]], "table": table[f], "luna": float(np.mean([res[i]["pass"] for i in by_fam[f]]))} for f in REQUEST}
for f, o in out.items(): print(f"{f:8s} {o['n']:4d}  luna table {o['table']:.3f}  gpt-6-luna {o['luna']:.3f}   {show(lineups[f])}")
json.dump(out, open("runs/e86/luna.json", "w"), indent=1)
