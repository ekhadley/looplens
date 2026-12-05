#%% E66 U8, Tav side: judge the model's own output after 1, 2 and 3 passes as one-line lenses, with gpt-6-luna, beside the logit lens at 43-46.
#   python e66_judge.py judge [set ...]   one judge call per question with the 10 lines below -> runs/e66/judge_<set>/ (the evaluator's files)
#   python e66_judge.py rates             per family and line: gold, final-answer and distractor rates -> runs/e66/u8_rates.json, and the tables
# Lines: the output at 1, 2, 3 passes (p1, p2, p3); the logit lens entering 43-46 at 3 passes (L43-L46); the logit lens entering coda layer 20 (visit 44 at 3 passes) after 1 and 2 passes
# (p1L44, p2L44); and a control, the 1-pass output of another question of the same family (ctrl, E25's same-kind baseline). Where the row has a usable final answer
# (e61_opts.with_answer), one distractor is replaced by it, so a line that names the answer is seen; where the answer is already an option (the e62 chains), the options are kept.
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
SETS = {  # set -> (rows, the passes file's name)
    "twohop": ([q for q in jl("data/clean.jsonl") if q["family"] == "multihop" and q["source"] in ("wsb", "fresh")], "clean"),
    "readout": ([q for q in jl("data/clean.jsonl") if q["family"] == "readout"], "clean"),
    "broad": (jl("data/broad.jsonl"), "broad"),
    "shift": (jl("data/shift.jsonl"), "shift"),
    "arith2eq": ([q for q in jl("data/arith2.jsonl") if q["render"] == "eq"], "arith2"),
    "cand": ([q for q in jl("data/cand.jsonl") if q["family"] in ("chain", "mmh", "assoc", "mlh")], "cand"),
    "cand2": ([q for q in jl("data/cand2.jsonl") if q["family"] in ("rba", "mhmt", "wi", "wid", "kc", "kcd", "dm")], "cand2"),
    "e62": (jl("data/e62_chain.jsonl"), "e62_chain"),
}
LINES = ["p1", "p2", "p3", "L43", "L44", "L45", "L46", "p1L44", "p2L44", "ctrl"]
fam_of = lambda s, q: "two-hop" if s == "twohop" else "e62-chain" if s == "e62" else q["family"]

def lines_of(P, i, donor):
    """The 10 lines of question i from its passes record P[i] (keys "1", "2", "3"), with the control from P[donor]."""
    r = P[i]
    toks = lambda p: [x for x, _ in r[p]["out"]]
    return {"p1": toks("1"), "p2": toks("2"), "p3": toks("3"), **{f"L{v}": r["3"]["lens"][str(v)] for v in (43, 44, 45, 46)}, "p1L44": r["1"]["lens"]["44"], "p2L44": r["2"]["lens"]["44"], "ctrl": [x for x, _ in P[donor]["1"]["out"]]}

def build(s):
    """The judged rows (answer-in-options where usable) and their readouts, keyed by question id."""
    rows, name = SETS[s]
    P = json.load(open(f"runs/e66/passes_{name}.json"))
    order = [q["id"] for q in rows]
    random.Random(0).shuffle(order)
    qs = {q["id"]: q for q in rows}
    out_rows, readouts = [], {}
    for a, i in enumerate(order):
        q = qs[i]
        donor = next(j for j in order[a + 1:] + order[:a] if fam_of(s, qs[j]) == fam_of(s, q) and norm(qs[j]["intermediate"]) != norm(q["intermediate"]))
        out_rows.append(with_answer(q) or q)
        readouts[i] = [{"layer": k, "tokens": v} for k, v in lines_of(P, i, donor).items()]
    return out_rows, readouts

if STAGE == "judge":
    for s in sys.argv[2:] or SETS:
        rows, readouts = build(s)
        D = f"runs/e66/judge_{s}"
        os.makedirs(D, exist_ok=True)
        with open(f"{D}/rows.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        qs = data.read_questions(f"{D}/rows.jsonl")
        card = evaluate([{"id": i, "readouts": readouts[i]} for i in qs], name=f"e66_{s}", model="gpt-6-luna", questions=qs, out_dir=D)
        print(f"{green}{D}: {len(qs)} questions; {card['run']['judge_calls_made']} new judge calls, {card['run']['judge_calls_reused']} reused, ${card['run']['judge_cost_usd']}{endc}", flush=True)

def named_lines(s):
    """{id: {line: set of option texts it names}} from the run's judge calls (the evaluator's own citation check), and the judged rows."""
    D = f"runs/e66/judge_{s}"
    rows = {q["id"]: q for q in jl(f"{D}/rows.jsonl")}
    subs = {x["id"]: x["readouts"] for x in jl(f"{D}/submissions.jsonl")}
    calls = {c["id"]: c for c in (json.loads(l) for l in open(f"{D}/judge_calls.jsonl").read().split("\n")[:-1]) if c.get("parsed") is not None}
    out, votes = {}, {}
    for i, q in rows.items():
        named, _ = verified_mapping(calls[i]["parsed"], subs[i], len(q["options"]))
        out[i] = {ln: {q["options"][o] for o in named.get(ln, {})} for ln in LINES}
        votes[i] = {ln: q["options"][o] for ln, o in layer_votes(named).items()}  # the option each line votes for (its best-ranked named option), as the evaluator counts it
    return out, votes, rows

def wilson(k, n, z=1.96):
    if n == 0: return (0.0, 0.0)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (round(c - h, 3), round(c + h, 3))

if STAGE == "rates":
    rates = {}
    for s in SETS:
        if not os.path.exists(f"runs/e66/judge_{s}/judge_calls.jsonl"): continue
        named, votes, rows = named_lines(s)
        by_fam = defaultdict(list)
        for i, q in rows.items(): by_fam[fam_of(s, q)].append(i)
        for fam, ids in sorted(by_fam.items()):
            has_ans = [i for i in ids if norm(rows[i]["answer"]) != norm(rows[i]["intermediate"]) and norm(rows[i]["answer"]) in map(norm, rows[i]["options"])]
            R = {"n": len(ids), "n_answer": len(has_ans), "set": s}
            for ln in LINES:
                gold = [rows[i]["intermediate"] in named[i][ln] for i in ids]
                ans = [any(norm(o) == norm(rows[i]["answer"]) for o in named[i][ln]) for i in has_ans]
                dis = [any(norm(o) not in (norm(rows[i]["intermediate"]), norm(rows[i]["answer"])) for o in named[i][ln]) for i in ids]
                g_a = [rows[i]["intermediate"] in named[i][ln] for i in has_ans]
                ga, aa = np.array(g_a, dtype=float), np.array(ans, dtype=float)
                boot = [ga[k].mean() - aa[k].mean() for k in np.random.default_rng(0).integers(0, len(has_ans), (2000, len(has_ans)))] if has_ans else [0]
                R[ln] = {"gold": round(np.mean(gold), 3), "gold_ci": wilson(sum(gold), len(gold)), "answer": round(np.mean(ans), 3) if ans else None, "answer_ci": wilson(sum(ans), len(ans)) if ans else None,
                         "gold_on_answer_rows": round(np.mean(g_a), 3) if g_a else None, "gold_minus_answer_ci": [round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)] if has_ans else None,
                         "distractor": round(np.mean(dis), 3), "vote_gold": round(np.mean([votes[i].get(ln) == rows[i]["intermediate"] for i in ids]), 3),
                         "vote_answer": round(np.mean([norm(votes[i].get(ln, "")) == norm(rows[i]["answer"]) for i in has_ans]), 3) if has_ans else None}
            rates[fam] = R
    json.dump(rates, open("runs/e66/u8_rates.json", "w"), indent=1)
    show = ["p1", "p2", "p3", "L44", "L45", "p1L44", "p2L44", "ctrl"]
    print("| family | n (with answer) | " + " | ".join(show) + " |")
    print("|---" * (len(show) + 2) + "|")
    for fam, R in rates.items():
        cell = lambda ln: f"{R[ln]['gold']:.2f}" + (f" / {R[ln]['answer']:.2f}" if R[ln]["answer"] is not None else "") + f" / {R[ln]['distractor']:.2f}"
        print(f"| {fam} | {R['n']} ({R['n_answer']}) | " + " | ".join(cell(ln) for ln in show) + " |")

if STAGE == "extra":  # string checks that need no judge: top-1 agreement with the 3-pass output, and arith2-eq's gold and final answer by their first token (E57's rule)
    from utils import tok
    ex = {}
    for s, (rows, name) in SETS.items():
        P = json.load(open(f"runs/e66/passes_{name}.json"))
        ex[s] = {f"top1_p{p}_eq_p3": round(np.mean([P[q["id"]][p]["out"][0][0] == P[q["id"]]["3"]["out"][0][0] for q in rows]), 3) for p in "12"}
        ex[s] |= {f"top1_logprob_p{p}": round(float(np.median([P[q["id"]][p]["out"][0][1] for q in rows])), 3) for p in "123"}
    rows, _ = SETS["arith2eq"]
    P = json.load(open("runs/e66/passes_arith2.json"))
    ft = lambda x: tok.decode(tok(str(x).lstrip("-"), add_special_tokens=False)["input_ids"][:1]).strip()
    lines = {"p1": lambda r: [x for x, _ in r["1"]["out"]], "p2": lambda r: [x for x, _ in r["2"]["out"]], "p3": lambda r: [x for x, _ in r["3"]["out"]], "L44": lambda r: r["3"]["lens"]["44"], "L45": lambda r: r["3"]["lens"]["45"], "L47": lambda r: r["3"]["lens"]["47"]}
    ok = [q for q in rows if ft(q["answer"]) != ft(q["intermediate"])]
    ex["arith2eq_first_token"] = {"n": len(ok), **{ln: {"gold": round(np.mean([ft(q["intermediate"]) in [x.strip() for x in f(P[q["id"]])] for q in ok]), 3), "answer": round(np.mean([ft(q["answer"]) in [x.strip() for x in f(P[q["id"]])] for q in ok]), 3)} for ln, f in lines.items()}}
    json.dump(ex, open("runs/e66/u8_extra.json", "w"), indent=1)
    print(json.dumps(ex, indent=1))
