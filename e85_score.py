#%% E85, Tav side: judge the box's v10 readouts (runs/e85/reads.json, from e85_box.py) as whole entries, one per restart arm, and compare the arms.
#   python e85_score.py [judge, default gpt-6-luna]     runs in runs/e85_<judge>_<arm>/; prints pass counts per set and family, per route, and the paired differences from the trained edit
# Arms: rsg (the trained edit), fix (E82's one vector per visit for every prompt), rfix (the trained edit's mean on the question's route, from the other half of the questions).
# The stored-state lines (gen, a2) are the same in every arm. "ndif" is the stored result of the entry itself on NDIF (runs/s4_v9c_chat for its chat route, runs/s4_v9_<set> for the rest).
import json, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from transformers import AutoTokenizer
from mechtools import *
from utils import TableJudge
from lens_eval.run import evaluate

JM = sys.argv[1] if len(sys.argv) > 1 else "gpt-6-luna"
ROUTES = {"chat": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 45), ("gen", 46), ("gen", 47)],
          "plain": [("gen", 12), ("gen", 24), ("gen", 36), ("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("gen", 44), ("gen", 45), ("gen", 46)],
          "sum": [("rsg", 37), ("rsg", 38), ("rsg", 39), ("rsg", 40), ("a2", 44)]}
ARMS, RV = ["rsg", "fix", "rfix"], [37, 38, 39, 40]
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
strs = lambda ids: [tok.decode([i]) or tok.convert_ids_to_tokens(i) for i in ids]
rows = {q["id"]: q for q in map(json.loads, open("data/e85/questions.jsonl"))}
reads = json.load(open("runs/e85/reads.json"))
assert set(reads) == set(rows)
ndif = {x["id"]: x for s in ("abc", "broad", "cand", "cand2", "shift") for x in map(json.loads, open(f"runs/s4_v9_{s}/table.jsonl"))}
ndif |= {x["id"]: x for x in map(json.loads, open("runs/s4_v9c_chat/table.jsonl"))}
print(f"{gray}route on the box against the entry's NDIF run: same on {sum(reads[i]['route'] == ndif[i]['route'] for i in rows)} of {len(rows)}{endc}")

P, V = {"ndif": {i: bool(ndif[i]["pass"]) for i in rows}}, {}
for arm in ARMS:
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": strs(r[f"{arm if lens == 'rsg' else lens}/{v}"])} for lens, v in ROUTES[r["route"]]]} for i, r in reads.items()]
    judge = TableJudge() if JM == "luna-table" else None
    if judge: print(f"{gray}{arm}: tokens the table has never seen against their options {judge.unknown(rows, subs):.1%}{endc}")
    ThreadPoolExecutor().submit(evaluate, subs, name=f"e85_{arm}", model=JM, judge=judge, questions=rows, out_dir=f"runs/e85_{JM}_{arm}").result()
    res = {x["id"]: x for x in map(json.loads, open(f"runs/e85_{JM}_{arm}/results.jsonl"))}
    P[arm], V[arm] = {i: bool(res[i]["pass"]) for i in rows}, {i: res[i]["layer_votes"] for i in rows}

def line(name, ids):
    n = len(ids)
    print(f"  {name:22s} {n:5d}   " + "   ".join(f"{sum(P[a][i] for i in ids):5d} ({np.mean([P[a][i] for i in ids]):.3f})" for a in ["ndif"] + ARMS))

print(f"\n{purple}questions passed (judge {JM}){endc}\n  {'':22s} {'n':>5s}   " + "   ".join(f"{a:>13s}" for a in ["ndif v10", "box trained", "box fixed", "box route-fixed"]))
groups = defaultdict(list)
for i, q in rows.items(): groups[f"{q['set']}:{q['family']}"].append(i)
for g, ids in groups.items(): line(g, ids)
print()
for s in dict.fromkeys(q["set"] for q in rows.values()): line(f"set {s}", [i for i in rows if rows[i]["set"] == s])
for r in ROUTES: line(f"route {r}", [i for i in rows if reads[i]["route"] == r])
line("all", list(rows))
used = {i for i in rows if rows[i]["set"] == "abc" and rows[i]["family"] in ("multihop", "readout")}
line("all but abc two-hop/readout", [i for i in rows if i not in used])

print(f"\n{purple}paired difference from the trained edit (box), pass rate, with a 95% bootstrap interval over questions; and questions that flip each way{endc}")
rng = np.random.default_rng(0)
for arm in ARMS[1:]:
    for name, ids in [("all", list(rows))] + [(f"route {r}", [i for i in rows if reads[i]["route"] == r]) for r in ROUTES]:
        d = np.array([P[arm][i] - P["rsg"][i] for i in ids], float)
        b = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
        print(f"  {arm:5s} {name:12s} {d.mean():+.3f} ({np.quantile(b, 0.025):+.3f} to {np.quantile(b, 0.975):+.3f})   lost {int((d < 0).sum())}, gained {int((d > 0).sum())} of {len(d)}")

print(f"\n{purple}restart lines alone: share of lines voting the gold, per arm; and against the trained edit's lines on the box: same top token / mean overlap of the top 10{endc}")
for r in ROUTES:
    ids = [i for i in rows if reads[i]["route"] == r]
    for arm in ARMS:
        gold = np.mean([V[arm][i].get(str(v)) == rows[i]["intermediate"] for i in ids for v in RV])
        top1 = np.mean([reads[i][f"{arm}/{v}"][0] == reads[i][f"rsg/{v}"][0] for i in ids for v in RV])
        over = np.mean([len(set(reads[i][f"{arm}/{v}"]) & set(reads[i][f"rsg/{v}"])) / 10 for i in ids for v in RV])
        print(f"  {r:6s} {arm:5s} gold vote {gold:.3f}   {top1:.2f} / {over:.2f}")
