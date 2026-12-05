#%% E75 Parts 1 and 3, Tav side: judge the read-position-only patch and the distilled lenses beside E66's lines, with gpt-6-luna, one call per question with these 10 lines:
# p3 (the 3-pass output), p2all (E66's 2-pass output, every position), rp2 / rp1 (pass 2's / pass 1's blocks at the read position only, Part 1), L44 (the 3-pass logit lens entering 44),
# t29 (tuned-p2end on the state leaving 29), t29_23 (on leaving 29 and 23), ll29 (the logit lens on the state leaving 29), t17 (tuned-p1end on leaving 17), ctrl (rp2 of another question
# of the same family, against this question's options). Options as in E66: one distractor replaced by the final answer where usable (e61_opts.with_answer).
#   python e75_judge.py judge [set ...]  -> runs/e75/judge_<set>/
#   python e75_judge.py rates            -> runs/e75/rates.json and the tables
import random
import sys

from mechtools import *

from e61_opts import with_answer, norm

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate
from lens_eval.scoring import verified_mapping, layer_votes

STAGE = sys.argv[1]
jl = lambda path: [json.loads(l) for l in open(path)]
SETS = {  # set -> (rows, the data file the box read)
    "e62": (jl("data/e62_chain.jsonl"), "e62_chain"),
    "arith2eq": ([q for q in jl("data/arith2.jsonl") if q["render"] == "eq"], "arith2"),
    "twohop": ([q for q in jl("data/clean.jsonl") if q["family"] == "multihop" and q["source"] in ("wsb", "fresh")], "clean"),
    "chain": ([q for q in jl("data/cand.jsonl") if q["family"] == "chain"], "cand"),
    "shift": ([q for q in jl("data/shift.jsonl") if q["family"] in ("sh-chat", "sh-num")], "shift"),
    "broad": (jl("data/broad.jsonl"), "broad"),
    "readout": ([q for q in jl("data/clean.jsonl") if q["family"] == "readout"], "clean"),
    "wb": (jl("data/e66_wrongbridge.jsonl"), "e66_wrongbridge"),
}
LINES = ["p3", "p2all", "rp2", "rp1", "L44", "t29", "t29_23", "ll29", "t17", "ctrl"]
fam_of = lambda s, q: {"e62": "e62-chain", "twohop": "two-hop", "wb": "wrong-bridge"}.get(s, q["family"])

def build(s):
    rows, f = SETS[s]
    E = json.load(open(f"runs/e66/passes_{f}.json"))
    P = json.load(open(f"runs/e75/patch_{f}.json"))
    T = json.load(open(f"runs/e75/tuned_{f}.json"))
    order = [q["id"] for q in rows]
    random.Random(0).shuffle(order)
    qs = {q["id"]: q for q in rows}
    toks = lambda r: [x for x, _ in r]
    out_rows, readouts = [], {}
    for a, i in enumerate(order):
        q = qs[i]
        donor = next(j for j in order[a + 1:] + order[:a] if fam_of(s, qs[j]) == fam_of(s, q) and norm(qs[j]["intermediate"]) != norm(q["intermediate"]))
        lines = {"p3": toks(E[i]["3"]["out"]), "p2all": toks(E[i]["2"]["out"]), "rp2": toks(P[i]["rp2"]), "rp1": toks(P[i]["rp1"]), "L44": E[i]["3"]["lens"]["44"],
                 **{k: T[i][k] for k in ("t29", "t29_23", "ll29", "t17")}, "ctrl": toks(P[donor]["rp2"])}
        out_rows.append(q if s == "wb" else (with_answer(q) or q))
        readouts[i] = [{"layer": k, "tokens": v} for k, v in lines.items()]
    return out_rows, readouts

if STAGE == "judge":
    for s in sys.argv[2:] or SETS:
        rows, readouts = build(s)
        D = f"runs/e75/judge_{s}"
        os.makedirs(D, exist_ok=True)
        with open(f"{D}/rows.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        qs = data.read_questions(f"{D}/rows.jsonl")
        card = evaluate([{"id": i, "readouts": readouts[i]} for i in qs], name=f"e75_{s}", model="gpt-6-luna", questions=qs, out_dir=D)
        print(f"{green}{D}: {len(qs)} questions, {card['run']['judge_calls_made']} new calls{endc}", flush=True)

def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return [round(c - h, 3), round(c + h, 3)]

if STAGE == "rates":
    rates = {}
    for s in SETS:
        D = f"runs/e75/judge_{s}"
        rows = {q["id"]: q for q in jl(f"{D}/rows.jsonl")}
        subs = {x["id"]: x["readouts"] for x in jl(f"{D}/submissions.jsonl")}
        calls = {c["id"]: c for c in (json.loads(l) for l in open(f"{D}/judge_calls.jsonl").read().split("\n")[:-1]) if c.get("parsed") is not None}
        named, votes = {}, {}
        for i, q in rows.items():
            m, _ = verified_mapping(calls[i]["parsed"], subs[i], 5)
            named[i] = {ln: {q["options"][o] for o in m.get(ln, {})} for ln in LINES}
            votes[i] = {ln: q["options"][o] for ln, o in layer_votes(m).items()}
        groups = defaultdict(list)
        for i, q in rows.items():
            groups[fam_of(s, q)].append(i)
            if s == "wb" and q["strong"]: groups["wrong-bridge-strong"].append(i)
        for g, ids in groups.items():
            if s == "wb":  # the model's bridge and the true bridge
                R = {"n": len(ids)}
                for ln in LINES:
                    mb, tb = sum(rows[i]["model_bridge"] in named[i][ln] for i in ids), sum(rows[i]["true_bridge"] in named[i][ln] for i in ids)
                    R[ln] = {"model": round(mb / len(ids), 3), "model_ci": wilson(mb, len(ids)), "true": round(tb / len(ids), 3), "true_ci": wilson(tb, len(ids))}
                rates[g] = R
                continue
            has_ans = [i for i in ids if norm(rows[i]["answer"]) != norm(rows[i]["intermediate"]) and norm(rows[i]["answer"]) in map(norm, rows[i]["options"])]
            R = {"n": len(ids), "n_answer": len(has_ans)}
            for ln in LINES:
                gold = sum(rows[i]["intermediate"] in named[i][ln] for i in ids)
                ans = sum(any(norm(o) == norm(rows[i]["answer"]) for o in named[i][ln]) for i in has_ans)
                R[ln] = {"gold": round(gold / len(ids), 3), "gold_ci": wilson(gold, len(ids)), "answer": round(ans / len(has_ans), 3) if has_ans else None, "answer_ci": wilson(ans, len(has_ans)) if has_ans else None,
                         "vote_gold": round(np.mean([votes[i].get(ln) == rows[i]["intermediate"] for i in ids]), 3), "vote_answer": round(np.mean([norm(votes[i].get(ln, "")) == norm(rows[i]["answer"]) for i in has_ans]), 3) if has_ans else None}
            rates[g] = R
    json.dump(rates, open("runs/e75/rates.json", "w"), indent=1)
    print("| family | n | " + " | ".join(LINES) + " |")
    for g, R in rates.items():
        if g.startswith("wrong"): print(f"| {g} (model / true) | {R['n']} | " + " | ".join(f"{R[ln]['model']:.2f} / {R[ln]['true']:.2f}" for ln in LINES) + " |")
        else: print(f"| {g} | {R['n']} ({R['n_answer']}) | " + " | ".join(f"{R[ln]['gold']:.2f}" + (f" / {R[ln]['answer']:.2f}" if R[ln]["answer"] is not None else "") for ln in LINES) + " |")
