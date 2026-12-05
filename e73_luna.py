#%% E73: gpt-6-luna on the lines that e73_score.py lines wrote (runs/e73/lines.json), one call per question and lens.
#   python e73_luna.py judge <lens> ...     -> runs/e73/luna1/<lens>/
#   python e73_luna.py table                per family and line: the share of questions whose line votes for the gold (and for the final answer where it is among the options)
# Imports nothing that touches the GPU.
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval.run import evaluate

D = json.load(open("runs/e73/lines.json"))
QS, FAM = D["questions"], D["family"]

if sys.argv[1] == "judge":
    for lens in sys.argv[2:]:
        subs = [{"id": i, "readouts": [{"layer": int(v), "tokens": x} for v, x in lines.items()]} for i, lines in D["tokens"][lens].items()]
        card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e73_{lens}", model="gpt-6-luna", questions=QS, out_dir=f"runs/e73/luna1/{lens}").result()
        print(f"{lens}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)

if sys.argv[1] == "table":
    out = {}
    for lens in D["tokens"]:
        votes = {r["id"]: r["layer_votes"] for r in map(json.loads, open(f"runs/e73/luna1/{lens}/results.jsonl"))}
        srcs = list(next(iter(D["tokens"][lens].values())))
        for f in dict.fromkeys(FAM.values()):
            ids = [i for i in votes if FAM[i] == f]
            gold = [float(np.mean([votes[i].get(s) == QS[i]["intermediate"] for i in ids])) for s in srcs]
            ans = [float(np.mean([votes[i].get(s) == str(QS[i]["answer"]).strip() for i in ids if "swapped_out" in QS[i]] or [np.nan])) for s in srcs]
            out[f"{lens}|{f}"] = {"n": len(ids), "sources": srcs, "gold": gold, "answer": ans}
    json.dump(out, open("runs/e73/luna_table.json", "w"), indent=1)
    for f in dict.fromkeys(FAM.values()):
        print(f"\n{f} ({out[f'logit|{f}']['n']}): gold" + (" / final answer" if f.startswith("c-hop") else ""))
        for lens in D["tokens"]:
            r = out[f"{lens}|{f}"]
            print(f"  {lens:12s} " + "  ".join(f"{s}: {g:.2f}" + (f"/{a:.2f}" if f.startswith("c-hop") else "") for s, g, a in zip(r["sources"], r["gold"], r["answer"])))

LINEUPS = {  # name -> [(lens, its lines)]; chosen after the per-line table was seen, so in-sample
    "logit 12, 24, 36, 43-45": [("logit", "12 24 36 43 44 45")],
    "plain 3-pass, 10 lines": [("plain-p3", "6 9 12 22 24 33 36 43 44 45")],
    "detached 3-pass, 10 lines": [("nxgorh-p3", "6 9 12 22 24 33 36 43 44 45")],
    "1-pass at 6, 9, 12": [("plain-exit", "6 9 12")],
    "1-pass at 6, 9, 12 + detached 3-pass at 33, 36, 43-45": [("plain-exit", "6 9 12"), ("nxgorh-p3", "33 36 43 44 45")],
}
if sys.argv[1] == "lineups":  # passes of fixed lineups as submissions -> runs/e73/lineups.json
    V = {lens: {r["id"]: r["layer_votes"] for r in map(json.loads, open(f"runs/e73/luna1/{lens}/results.jsonl"))} for lens in D["tokens"]}
    def passed(i, parts):
        count = Counter(V[lens][i][s] for lens, lines in parts for s in lines.split() if V[lens][i].get(s))
        return count[QS[i]["intermediate"]] > max([n for o, n in count.items() if o != QS[i]["intermediate"]], default=0)
    fams = list(dict.fromkeys(FAM.values()))
    out = {"n": {f: sum(x == f for x in FAM.values()) for f in fams}, "passes": {name: {f: sum(passed(i, parts) for i in FAM if FAM[i] == f) for f in fams} for name, parts in LINEUPS.items()}}
    json.dump(out, open("runs/e73/lineups.json", "w"), indent=1)
    print(f"{'lineup':56s}" + "".join(f"{f + ' ' + str(out['n'][f]):>15s}" for f in fams))
    for name, row in out["passes"].items(): print(f"{name:56s}" + "".join(f"{row[f]:>15d}" for f in fams))
