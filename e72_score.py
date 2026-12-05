#%% E72: judge the MTP head's lines (e72_read.py m4) and make the per-family tables.
#   python e72_score.py judge <model> [arm ...]   7 lines (k = 2..8) per question as a submission -> runs/e72/<model>/<set>_<arm>/
#   python e72_score.py table <model>             pass rates and gold votes per family and arm, with the comparisons -> runs/e72/table_<model>.json
import sys
from concurrent.futures import ThreadPoolExecutor
from mechtools import *
from utils import tok, data, TableJudge
from lens_eval.run import evaluate
from lens_eval.scoring import _norm, plurality

SETS = json.load(open("runs/e72/questions.json"))
Q = {s: {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if i in set(SETS[s])} for s in SETS}
R = json.load(open("runs/e72/tokens.json"))
FAM = R["family"]
ORDER = ["poem", "rba", "assoc", "dm", "chain-d3", "mmh", "mlh", "c-proc", "broad"]
K = list(range(2, 9))

def subs(arm, qs): return [{"id": i, "readouts": [{"layer": k, "tokens": x} for k, x in zip(K, R["tokens"][arm][i])]} for i in qs]

if __name__ == "__main__" and sys.argv[1] == "judge":
    model = sys.argv[2]
    for arm in sys.argv[3:] or R["tokens"]:
        for s, qs in Q.items():
            judge = TableJudge() if model == "luna-table" else None
            card = ThreadPoolExecutor().submit(evaluate, subs(arm, qs), name=f"e72_{s}_{arm}", model=model, judge=judge, questions=qs, out_dir=f"runs/e72/{model}/{s}_{arm}").result()
            print(f"{arm} {s}: calls {card['run'].get('judge_calls_made')}, cost ${card['run'].get('judge_cost_usd')}", flush=True)

def results(path): return {r["id"]: r for r in map(json.loads, open(f"{path}/results.jsonl"))}

def greedy_gold_k(i, q):
    """k (1 = the next token) of the first token of the gold in the model's greedy continuation, or None."""
    g, gold = R["gen"][i], _norm(q["intermediate"])
    ends = [e for e in range(1, len(g) + 1) if gold in _norm(tok.decode(g[:e]))]
    if not ends: return None
    return max(j for j in range(ends[0]) if gold in _norm(tok.decode(g[j:ends[0]]))) + 1  # the first occurrence's first token

if __name__ == "__main__" and sys.argv[1] == "table":
    model = sys.argv[2]
    arms = [a for a in R["tokens"] if os.path.exists(f"runs/e72/{model}/clean_{a}")]
    rows = {}
    for s, qs in Q.items():
        res = {a: results(f"runs/e72/{model}/{s}_{a}") for a in arms}
        base = {l: results(f"runs/e70/table/{s}_{l}_base") for l in ("logit", "jlens")}
        for i, q in qs.items():
            r = rows.setdefault(FAM[i], {})
            for a in arms:
                lv = res[a][i]["layer_votes"]
                r.setdefault(a, []).append(dict(pass_=res[a][i]["pass"], any=q["intermediate"] in lv.values(), slot=[lv.get(str(k)) == q["intermediate"] for k in K]))
            for l, b in base.items():
                lv = {k: v for k, v in b[i]["layer_votes"].items() if k in ("43", "44", "45", "46")}
                gi = q["options"].index(q["intermediate"])
                r.setdefault(f"{l}43-46", []).append(dict(pass_=plurality({k: q["options"].index(v) for k, v in lv.items()}, gi), any=q["intermediate"] in lv.values(), slot=[False] * 7))
            kg = greedy_gold_k(i, q)
            r.setdefault("greedy", []).append(dict(pass_=kg is not None and kg <= 8, any=kg is not None and 2 <= kg <= 8, slot=[kg == k for k in K], k=kg))
    out = {}
    for f in ORDER:
        out[f] = {a: dict(n=len(v), pass_=float(np.mean([x["pass_"] for x in v])), any=float(np.mean([x["any"] for x in v])), slot=np.mean([x["slot"] for x in v], 0).round(3).tolist()) for a, v in rows[f].items()}
        out[f]["greedy"]["k"] = [x["k"] for x in rows[f]["greedy"]]
    json.dump(out, open(f"runs/e72/table_{model}.json", "w"), indent=1)
    cols = arms + ["logit43-46", "jlens43-46"]
    print("pass rate (plurality of the 7 lines; 43-46 for the lenses) / share with some line voting for the gold\n" + f"{'family':9s} {'n':>4s} " + " ".join(f"{c:>15s}" for c in cols) + "   greedy has gold at k<=8 / at 2..8")
    for f in ORDER:
        o = out[f]
        print(f"{f:9s} {o['full']['n']:4d} " + " ".join(f"{o[c]['pass_']:7.2f}/{o[c]['any']:.2f}" for c in cols) + f"   {o['greedy']['pass_']:.2f} / {o['greedy']['any']:.2f}")
    print("\nper slot, share voting for the gold, arm full (k = 2..8)")
    for f in ORDER: print(f"{f:9s}", out[f]["full"]["slot"], "  greedy gold first token at k:", out[f]["greedy"]["slot"])
