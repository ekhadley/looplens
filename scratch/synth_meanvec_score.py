#%% E82, NDIF half: judge runs/e82/<family>_tops.json arm by arm and compare each arm's lines with the trained edit's.
#   python scratch/synth_meanvec_score.py <judge: luna-table | gpt-6-luna> [family ...]
import sys, json, os
from concurrent.futures import ThreadPoolExecutor
from mechtools import *
from utils import tok, TableJudge
from lens_eval.run import evaluate

FILES = {"assoc": "data/cand.jsonl", "rba": "data/cand2.jsonl", "poem": "data/cand2.jsonl"}
VISITS, ARMS = [37, 38, 39, 40], ["rsg", "mean", "half", "mean_n"] if sys.argv[1] == "luna-table" else ["rsg", "mean"]
jm = sys.argv[1]
strs = lambda ids: [tok.decode([i]) or tok.convert_ids_to_tokens(i) for i in ids]
for fam in sys.argv[2:] or FILES:
    if not os.path.exists(f"runs/e82/{fam}_tops.json"): print(f"{fam}: not run yet"); continue
    rows = {q["id"]: q for q in map(json.loads, open(FILES[fam])) if q["family"] == fam}
    tops, old = json.load(open(f"runs/e82/{fam}_tops.json")), json.load(open(f"runs/e56/{fam}_tops.json"))
    print(f"{purple}{fam} ({len(tops)} questions, judge {jm}){endc}   arm: passed;  per visit 37-40: share of lines voting the gold;  against this run's rsg lines: same top token / mean overlap of the top 10")
    res = {}
    for arm in ARMS:
        subs = [{"id": i, "readouts": [{"layer": v, "tokens": strs(x[f"{arm}/{v}"])} for v in VISITS]} for i, x in tops.items()]
        judge = TableJudge() if jm == "luna-table" else None
        unk = judge.unknown(rows, subs) if judge else float("nan")
        ThreadPoolExecutor().submit(evaluate, subs, name=f"e82_{fam}_{arm}", model=jm, judge=judge, questions=rows, out_dir=f"runs/e82_{jm}/{fam}_{arm}").result()
        r = res[arm] = {x["id"]: x for x in map(json.loads, open(f"runs/e82_{jm}/{fam}_{arm}/results.jsonl"))}
        per = [np.mean([r[i]["layer_votes"].get(str(v)) == rows[i]["intermediate"] for i in tops]) for v in VISITS]
        top1 = np.mean([x[f"{arm}/{v}"][0] == x[f"rsg/{v}"][0] for x in tops.values() for v in VISITS])
        over = np.mean([len(set(x[f"{arm}/{v}"]) & set(x[f"rsg/{v}"])) / 10 for x in tops.values() for v in VISITS])
        both = sum(bool(r[i]["pass"]) and bool(res["rsg"][i]["pass"]) for i in tops)
        print(f"    {arm:7s} {sum(bool(r[i]['pass']) for i in tops):3d} (both this and rsg {both:3d})   " + "  ".join(f"{p:.2f}" for p in per) + f"   {top1:.2f} / {over:.2f}   unknown {unk:.1%}")
    rr = np.mean([len(set(x[f"rsg/{v}"]) & set(old[i][f"rsg/{v}"])) / 10 for i, x in tops.items() for v in VISITS])
    print(f"{gray}    rsg here against E56's rsg run (same edit, another request): mean overlap of the top 10 {rr:.2f}{endc}")
