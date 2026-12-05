# python scratch/visit_curves.py: per visit, the share of questions whose top 10 (cached readouts in runs/lineups/) names the gold and the final answer, for local two-hop and two-step arithmetic (E21)
import json, sys
import numpy as np
sys.path.insert(0, "/home/ek/wgmn/looplens")
def curve(path, tokens, ids, field, norm):
    T = json.load(open(tokens))
    return [np.mean([any(norm(t) == norm(ids[i][field]) for t in T[i][str(v)]) for i in ids]) for v in range(48)]
for s, fam, srcs, norm in [("clean", "multihop", ["logit", "gen2-L-a1", "hop2-L-a1"], lambda x: str(x).strip().lower()), ("arith2", "arith2-eq", ["logit", "a2x-L", "gen2-L-a1"], lambda x: str(x).strip()), ("arith2", "arith2-wsb", ["logit", "a2x-L", "gen2-L-a1"], lambda x: str(x).strip())]:
    qs = {q["id"]: q for q in map(json.loads, open(f"data/{s}.jsonl")) if q["family"] == fam}
    for src in srcs:
        for field in ["intermediate", "answer"]:
            c = curve(s, f"runs/lineups/{s}_{src}_tokens.json", qs, field, norm)
            print(f"{fam} {src} {field}: " + " ".join(f"{v}:{x:.2f}" for v, x in enumerate(c)))
