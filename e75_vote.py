#%% E75 Part 2: the two-pass line in v10's lineup, judged as a whole submission with gpt-6-luna and paired against v10 judged again.
#   python e75_vote.py judge <variant> ...   variants: v10 (as stored, a new judge draw), drop44 (the plain route without line 44), p2all (drop44 plus E66's all-position 2-pass output),
#                                            rp2 (drop44 plus Part 1's read-position-only 2-pass output) -> runs/e75/vote_<variant>_<set>/
#   python e75_vote.py score <variant> ...   pass rates by set and family, paired against v10 -> runs/e75/vote_scores.json
# The added line is labelled 29 (the state it reads, leaving visit 29). On the plain route (10 lines) it takes line 44's place: dropping 44 costs least of v10's ten plain lines on the
# stored luna results of v10's plain-route questions (abc, shift, cand, cand2: 761 questions; dropping 44 changes passes by +4, 12/24/46 by +1, 38 by -12). On the chat route
# (8 lines) and the sum route (5 lines) it is added. v10's readouts: E62's chains from runs/e62_v10, E61's answer-in-options rows from runs/e61_v10_swap (v10 composed as e61_judge.py does),
# the A, B, C stand-ins from runs/s4_v9_abc with the chat route's questions from runs/s4_v9c_chat.
import sys

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate

STAGE = sys.argv[1]
jl = lambda path: [json.loads(l) for l in open(path)]
SETS = ["e62", "e61", "abc"]

def v10(s):
    """(rows, readouts, route), each by question key."""
    if s == "e62":
        rows = {q["id"]: q for q in jl("runs/e62_v10/rows.jsonl")}
        got = {x["id"]: x["readouts"] for x in jl("runs/e62_v10/out/readouts.jsonl")}
        route = {x["id"]: x["route"] for x in jl("runs/e62_v10/table.jsonl")}
    if s == "e61":
        rows = {q["id"]: q for q in jl("runs/e61_v10_swap/rows.jsonl")}
        got = {x["id"]: x["readouts"] for x in jl("runs/e61_v10_swap/readouts.jsonl")}
        route = {i: q["route"] for i, q in rows.items()}
    if s == "abc":
        rows = {q["id"]: q for q in jl("runs/s4_v9_abc/rows.jsonl")}
        got = {x["id"]: x["readouts"] for x in jl("runs/s4_v9_abc/out/readouts.jsonl")}
        route = {x["id"]: x["route"] for x in jl("runs/s4_v9_abc/table.jsonl")}
        chat = {x["id"]: x["readouts"] for x in jl("runs/s4_v9c_chat/out/readouts.jsonl")}
        got |= {i: chat[i] for i in rows if route[i] == "chat"}
    return rows, got, route

def two_pass(s, key, kind):
    """The 2-pass output's top 10 for a question key: kind "p2all" from E66 (runs/e66/passes_<set>.json), "rp2" from Part 1 (runs/e75/patch_<set>.json)."""
    i = key.split("|")[-1]
    files = {"e62": ["e62_chain"], "e61": ["shift", "cand", "cand2", "clean", "arith2"], "abc": ["clean", "arith2"]}[s]
    for f in files:
        P = CACHE.setdefault((kind, f), json.load(open(f"runs/e66/passes_{f}.json" if kind == "p2all" else f"runs/e75/patch_{f}.json")))
        if i in P: return [x for x, _ in (P[i]["2"]["out"] if kind == "p2all" else P[i]["rp2"])]
    raise KeyError(key)
CACHE = {}

def lineup(variant, s):
    rows, got, route = v10(s)
    subs = {}
    for k, rd in got.items():
        if variant != "v10" and route[k] == "plain": rd = [x for x in rd if x["layer"] != 44]
        if variant in ("p2all", "rp2"): rd = rd + [{"layer": 29, "tokens": two_pass(s, k, variant)}]
        assert len(rd) <= 10 and len({x["layer"] for x in rd}) == len(rd), (k, [x["layer"] for x in rd])
        subs[k] = rd
    return rows, subs, route

if STAGE == "judge":
    for variant in sys.argv[2:]:
        for s in SETS:
            rows, subs, _ = lineup(variant, s)
            D = f"runs/e75/vote_{variant}_{s}"
            os.makedirs(D, exist_ok=True)
            with open(f"{D}/rows.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows.values())
            qs = data.read_questions(f"{D}/rows.jsonl")
            card = evaluate([{"id": k, "readouts": subs[k]} for k in qs], name=f"e75_{variant}_{s}", model="gpt-6-luna", questions=qs, out_dir=D)
            print(f"{green}{D}: overall {card['overall']}; {card['run']['judge_calls_made']} new calls{endc}", flush=True)

def boot(d, n=4000):
    b = [d[k].mean() for k in np.random.default_rng(0).integers(0, len(d), (n, len(d)))]
    return [round(float(d.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]

if STAGE == "score":
    out = {}
    for s in SETS:
        rows, _, route = v10(s)
        res = {v: {r["id"]: r for r in jl(f"runs/e75/vote_{v}_{s}/results.jsonl")} for v in ["v10", *sys.argv[2:]]}
        group = lambda k: rows[k]["family"].split(":")[-1] if s != "abc" else {"arith2-eq": "A (arith2-eq)", "readout": "B (readout, chat)", "multihop": "C (two-hop)"}[rows[k]["family"]]
        for g in sorted({group(k) for k in rows}) + ["all"]:
            ks = [k for k in rows if g in ("all", group(k))]
            base = np.array([bool(res["v10"][k]["pass"]) for k in ks], float)
            cell = {"n": len(ks), "v10": round(base.mean(), 3)}
            for v in sys.argv[2:]:
                new = np.array([bool(res[v][k]["pass"]) for k in ks], float)
                cell[v] = round(new.mean(), 3)
                cell[f"{v}-v10"] = boot(new - base)
            out[f"{s}:{g}"] = cell
    json.dump(out, open("runs/e75/vote_scores.json", "w"), indent=1)
    for k, c in out.items():
        print(f"| {k} | {c['n']} | {c['v10']:.3f} | " + " | ".join(f"{c[v]:.3f} ({c[f'{v}-v10'][0]:+.3f} [{c[f'{v}-v10'][1]:+.3f}, {c[f'{v}-v10'][2]:+.3f}])" for v in sys.argv[2:]) + " |")
