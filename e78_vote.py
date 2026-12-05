#%% E78 tests 4 to 8: lineups composed from one NDIF run per set of the TEST_ALL_LINES entry (runs/e78_<set>/out/readouts.jsonl: v10's lines, gen 46 on the plain route,
# the two-pass line at every position (label 29) and at the read position only (label 1029)). Every lineup of a question comes from the same readouts, so the comparison
# against v10 is paired on identical lines.
#   python e78_vote.py crossfit                   test 4: per-line votes by the luna table (free, no noise); the plain-route line to drop, chosen on one half of the plain-route
#                                                 questions and scored on the other, both ways -> runs/e78/crossfit.json
#   python e78_vote.py judge <draw> <variant> <set> ...   gpt-6-luna on a lineup -> runs/e78/v<draw>_<variant>_<set>/
#   python e78_vote.py score <draw> <variant> ... paired pass rates against v10 by set and family -> runs/e78/scores_d<draw>.json
# Variants: v10; drop<X> (plain route without gen X); p2drop<X> (drop X, two-pass line added on every route: v10_p2's form); p2cs (added on the chat and sum routes only);
# p2rdrop<X> (as p2drop<X> with the read-position-only two-pass line).
# Sets: e62, fresh (data/e78_chain.jsonl), abc (the A, B, C stand-ins), shift, cand, cand2 (no conj), broad, e61 (abc, shift, cand, cand2 rows in E61's answer-in-options form),
# sp (E62's plain chains with a trailing space), noans (E62's no-answer form).
import hashlib
import re
import sys

from mechtools import *

from utils import TableJudge
from e61_opts import with_answer

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate

STAGE = sys.argv[1]
jl = lambda path: [json.loads(l) for l in open(path)]
RUNS = {"e62": "e78_e62", "fresh": "e78_fresh", "abc": "e78_abc", "shift": "e78_shift", "cand": "e78_cand", "cand2": "e78_cand2", "broad": "e78_broad", "sp": "e78_sp", "noans": "e78_noans"}
PLAIN = [12, 24, 36, 37, 38, 39, 40, 45, 46]  # the plain-route lines that may make room (44 is the gate's visit and stays)

def load(s):
    """(rows, readouts by label, route) by question id; route from the labels: chat reads 47, plain reads 12, sum neither."""
    if s == "e61":
        rows, got, route = {}, {}, {}
        for t in ("abc", "shift", "cand", "cand2"):
            r, g, ro = load(t)
            for i, q in r.items():
                q2 = with_answer(q)
                if q2: rows[f"{t}|{i}"], got[f"{t}|{i}"], route[f"{t}|{i}"] = q2, g[i], ro[i]
        return rows, got, route
    D = f"runs/{RUNS[s]}"
    rows = {q["id"]: q for q in jl(f"{D}/rows.jsonl")}
    got = {x["id"]: {r["layer"]: r["tokens"] for r in x["readouts"]} for x in jl(f"{D}/out/readouts.jsonl")}
    route = {i: "chat" if 47 in g else "plain" if 12 in g else "sum" for i, g in got.items()}
    return rows, got, route

def lineup(variant, g, route):
    """The labels a variant reads on a route, and the tokens: [(label, tokens)]."""
    v10 = {"chat": [37, 38, 39, 40, 44, 45, 46, 47], "plain": [12, 24, 36, 37, 38, 39, 40, 44, 45, 46], "sum": [37, 38, 39, 40, 44]}[route]
    m = re.fullmatch(r"(p2r?)?(cs|drop(\d+))?", variant) if variant != "v10" else None
    if variant == "v10": labels, p2 = v10, None
    else:
        p2, how, x = m.group(1), m.group(2), m.group(3)
        labels = [v for v in v10 if not (route == "plain" and x and v == int(x))]
        if p2 and not (how == "cs" and route == "plain"): labels = labels + ["p2"]
    out = [(29, g[1029 if p2 == "p2r" else 29]) if v == "p2" else (v, g[v]) for v in labels]
    assert len(out) <= 10, (variant, route)
    return out

if STAGE == "crossfit":
    J = TableJudge()
    def vote(tokens, options):
        for x in tokens:  # the first token that names exactly one option; a token naming two casts no vote (as the evaluator)
            named = [o for o in options if J.names(x, o)]
            if named: return named[0] if len(named) == 1 else None
    def passes(votes, gold):
        c = Counter(v for v in votes if v is not None)
        return c[gold] > max([n for o, n in c.items() if o != gold], default=0)
    Q = []  # plain-route questions of every set but the format sets: (set, id, {label: vote}, gold)
    for s in ["e62", "fresh", "abc", "shift", "cand", "cand2", "e61"]:
        if s == "fresh" and not os.path.exists("runs/e78_fresh/out/readouts.jsonl"): continue
        rows, got, route = load(s)
        for i, q in rows.items():
            if route[i] == "plain": Q.append((s, i, {k: vote(t, q["options"]) for k, t in got[i].items()}, q["intermediate"]))
    half = lambda s, i: int(hashlib.md5(i.split("|")[-1].encode()).hexdigest(), 16) % 2  # by the question, so that a question and its E61 form fall in one half
    base = [12, 24, 36, 37, 38, 39, 40, 44, 45, 46]
    rate = lambda qs, labels: float(np.mean([passes([v[k] for k in labels], gold) for _, _, v, gold in qs]))
    out = {"n_plain": len(Q), "by_set": dict(Counter(s for s, *_ in Q))}
    for h in (0, 1):
        fit, test = [x for x in Q if half(x[0], x[1]) == h], [x for x in Q if half(x[0], x[1]) != h]
        cand = {x: rate(fit, [v for v in base if v != x] + [29]) for x in PLAIN}
        best = max(cand, key=cand.get)
        out[f"half{h}"] = {"chosen": best, "fit_rates": {str(k): round(v, 4) for k, v in cand.items()}, "fit_v10": round(rate(fit, base), 4),
                           "test_v10": round(rate(test, base), 4), "test_drop": round(rate(test, [v for v in base if v != best]), 4), "test_drop_p2": round(rate(test, [v for v in base if v != best] + [29]), 4), "n_test": len(test)}
        print(f"{cyan}chosen on half {h}: drop gen {best}; on the other half ({len(test)}): v10 {out[f'half{h}']['test_v10']:.3f}, drop {out[f'half{h}']['test_drop']:.3f}, drop + p2 {out[f'half{h}']['test_drop_p2']:.3f}{endc}")
        print(f"{gray}  fit-half rates of drop X + p2: {out[f'half{h}']['fit_rates']} (v10 {out[f'half{h}']['fit_v10']}){endc}")
    out["all"] = {str(x): round(rate(Q, [v for v in base if v != x] + [29]), 4) for x in PLAIN} | {"v10": round(rate(Q, base), 4)}
    json.dump(out, open("runs/e78/crossfit.json", "w"), indent=1)
    print(out["all"])

if STAGE == "judge":
    draw, variant = sys.argv[2], sys.argv[3]
    for s in sys.argv[4:]:
        rows, got, route = load(s)
        D = f"runs/e78/v{draw}_{variant}_{s}"
        os.makedirs(D, exist_ok=True)
        with open(f"{D}/rows.jsonl", "w") as f: f.writelines(json.dumps(q | {"id": i}, ensure_ascii=False) + "\n" for i, q in rows.items())
        qs = data.read_questions(f"{D}/rows.jsonl")
        subs = [{"id": i, "readouts": [{"layer": k, "tokens": t} for k, t in lineup(variant, got[i], route[i])]} for i in qs]
        card = evaluate(subs, name=D, model="gpt-6-luna", questions=qs, out_dir=D)
        print(f"{green}{D}: {card['overall']}, {card['run']['judge_calls_made']} new calls{endc}", flush=True)

def boot(d, n=4000):
    b = [d[k].mean() for k in np.random.default_rng(0).integers(0, len(d), (n, len(d)))]
    return [round(float(d.mean()), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]

if STAGE == "score":
    draw, variants, out = sys.argv[2], sys.argv[3:], {}
    for s in RUNS | {"e61": None}:
        if not os.path.exists(f"runs/e78/v{draw}_v10_{s}/results.jsonl"): continue
        rows, _, route = load(s)
        res = {v: {r["id"]: bool(r["pass"]) for r in jl(f"runs/e78/v{draw}_{v}_{s}/results.jsonl")} for v in ["v10", *variants] if os.path.exists(f"runs/e78/v{draw}_{v}_{s}/results.jsonl")}
        fam = lambda i: rows[i]["family"]
        for g in sorted({fam(i) for i in rows}) + ["all"] + ["route:" + r for r in ("chat", "plain", "sum")]:
            ids = [i for i in rows if g == "all" or fam(i) == g or g == "route:" + route[i]]
            if not ids: continue
            base = np.array([res["v10"][i] for i in ids], float)
            cell = {"n": len(ids), "v10": round(base.mean(), 3)}
            for v in res:
                if v == "v10": continue
                new = np.array([res[v][i] for i in ids], float)
                cell[v] = round(new.mean(), 3)
                cell[f"{v}-v10"] = boot(new - base)
            out[f"{s}:{g}"] = cell
    json.dump(out, open(f"runs/e78/scores_d{draw}.json", "w"), indent=1)
    for k, c in out.items():
        print(f"| {k} | {c['n']} | {c['v10']:.3f} | " + " | ".join(f"{v} {c[v]:.3f} ({c[f'{v}-v10'][0]:+.3f} [{c[f'{v}-v10'][1]:+.3f}, {c[f'{v}-v10'][2]:+.3f}])" for v in variants if v in c) + " |")
