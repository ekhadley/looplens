#%% E67: pursuit readouts (e67_read.py) scored against the plain top 10 of the same lens at the same lines.
#   python e67_score.py table                         every lens and arm under the luna table, both forms -> runs/e67/table.json
#   python e67_score.py luna <lens> <arm> <forms> [skip]   the arm and the baseline with gpt-6-luna (lines 43-47 of a question as one submission; calls in runs/e67_luna/) -> runs/e67/luna_<lens>_<arm>_<forms>.json
# A case is "<form>|<set>|<id>": form orig (the question's own options) or col (E61's form: one distractor replaced by the final answer; group 1 only).
# Per case: the option each line at 43-47 votes for. Scores: "line" = the share of lines at 45-47 that vote for the gold (each line as its own submission), "trio" = the 3 lines at 45-47 voting together
# (the gold needs strictly the most votes), "early" = the per-line share at 43-44. A family's score is its mean over cases, a group's the unweighted mean of its families (B: 58/42 of entity and processing).
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, U, TableJudge, stratum, data
from lens_eval import scoring
from lens_eval.run import evaluate
from e61_opts import with_answer
from e67_read import FAMS, VISITS, ARMS

READ = t.load("runs/e67/read.pt")
VOCAB = tok.batch_decode([[i] for i in range(len(U))])
NORM = [scoring._norm(x) for x in VOCAB]
G1 = ("mmh", "chain", "sh-3hop", "multihop", "arith2-eq")
GROUPS = {"group1": {f: 1 / 5 for f in G1}, "assoc": {"assoc": 1}, "rba": {"rba": 1}, "B": {"readout-entity": 0.58, "readout-processing": 0.42}, "broad": {"broad": 1}, "processing": {"readout-processing": 1}}

def cases():
    out = {}
    for s in FAMS:
        for i, q in data.read_questions(f"data/{s}.jsonl").items():
            if f"{s}|{i}" not in READ: continue
            q = q | {"set": s, "key": f"{s}|{i}", "family": stratum(q) if q["family"] == "readout" else q["family"]}
            out[f"orig|{s}|{i}"] = q | {"form": "orig"}
            w = with_answer(q) if q["family"] in G1 else None
            if w: out[f"col|{s}|{i}"] = w | {"form": "col"}
    return {k: q | {"id": k} for k, q in out.items()}

CASES = cases()

def tokens(q, lens, arm):
    """{visit: 10 tokens} at 43-47."""
    return {v: [VOCAB[i] for i in row] for v, row in zip(VISITS, READ[q["key"]][lens][arm].tolist())}

def table_votes(judge, lens, arm):
    """{case: [option index each line at 43-47 votes for, -1 for none]} under the luna table."""
    out = {}
    for c, q in CASES.items():
        opts = [scoring._norm(o) for o in q["options"]]
        named = np.array([[[NORM[i] == o or (NORM[i], o) in judge.table for o in opts] for i in row] for row in READ[q["key"]][lens][arm].tolist()])  # [5, 10, options], as TableJudge.names
        out[c] = [scoring.layer_votes({0: {o: int(np.argmax(n[:, o])) for o in range(len(opts)) if n[:, o].any()}}).get(0, -1) if n.any() else -1 for n in named]
    return out

def per_case(votes):
    """{case: (line, trio, early)} from per-line option indices (or option strings, from luna's layer_votes)."""
    out = {}
    for c, v in votes.items():
        q = CASES[c]
        gold = q["options"].index(q["intermediate"]) if isinstance(v[0], int) else q["intermediate"]
        hit = [x == gold for x in v]
        trio = Counter(x for x in v[2:] if x not in (-1, None))
        out[c] = (np.mean(hit[2:]), float(trio[gold] > max((n for o, n in trio.items() if o != gold), default=0)), np.mean(hit[:2]))
    return out

def families(form, ids):
    by = defaultdict(list)
    for c in ids:
        if CASES[c]["form"] == form: by[CASES[c]["family"]].append(c)
    return by

def score(P, by, w, k):
    return float(sum(wt * np.mean([P[c][k] for c in by[f]]) for f, wt in w.items()))

def paired(Pa, Pb, by, w, k, n_boot=2000):
    """b minus a on a group, with a 95% bootstrap interval resampling cases within each family."""
    rng = np.random.default_rng(0)
    d = {f: np.array([Pb[c][k] - Pa[c][k] for c in by[f]]) for f in w}
    boots = sum(wt * d[f][rng.integers(0, len(d[f]), (n_boot, len(d[f])))].mean(1) for f, wt in w.items())
    return float(sum(wt * d[f].mean() for f, wt in w.items())), np.percentile(boots, [2.5, 97.5]).round(3).tolist()

def report(P, ids, arms, out):
    """Print and collect, per form and group, each arm's scores and its paired difference from base."""
    for form in ("orig", "col"):
        by = families(form, ids)
        for g, w in GROUPS.items():
            w = {f: wt / sum(x for f2, x in w.items() if f2 in by) for f, wt in w.items() if f in by}  # a group scored without some of its families (luna runs skip arith2-eq) is the weighted mean of the rest
            if not w: continue
            for k, name in enumerate(("line", "trio", "early")):
                row = {a: {"score": score(P[a], by, w, k), "diff": paired(P["base"], P[a], by, w, k)} for a in arms}
                out[f"{form}|{g}|{name}"] = row | {"n": {f: len(by[f]) for f in w}}
                if name != "early" or g == "group1":
                    print(f"{form:4s} {g:10s} {name:5s} base {row['base']['score']:.3f} | " + " | ".join(f"{a} {x['diff'][0]:+.3f} [{x['diff'][1][0]:+.3f},{x['diff'][1][1]:+.3f}]" for a, x in row.items() if a != "base"), flush=True)
        for f in sorted(by):
            out[f"{form}|fam|{f}"] = {a: [float(np.mean([P[a][c][k] for c in by[f]])) for k in range(3)] for a in arms} | {"n": len(by[f])}

def unknown(judge, lens, arm, form):
    qs = {c: q for c, q in CASES.items() if q["form"] == form}
    return judge.unknown(qs, [{"id": c, "readouts": [{"layer": v, "tokens": x} for v, x in tokens(q, lens, arm).items()]} for c, q in qs.items()])

if __name__ == "__main__" and sys.argv[1] == "table":
    judge = TableJudge()
    arms = ["base"] + ARMS
    out = {"judge": judge.model}
    for lens in ("logit", "jmean"):
        print(f"== {lens}, luna table {judge.model}")
        P = {a: per_case(table_votes(judge, lens, a)) for a in pbar(arms, desc=lens)}
        out[lens] = {"unknown": {a: {form: unknown(judge, lens, a, form) for form in ("orig", "col")} for a in arms}}
        print("never judged by luna: " + " ".join(f"{a} {x['orig']:.1%}/{x['col']:.1%}" for a, x in out[lens]["unknown"].items()))
        report(P, CASES, arms, out[lens])
    json.dump(out, open("runs/e67/table.json", "w"), indent=1)

#%% gpt-6-luna
def luna_run(lens, arm, forms, skip):
    qs = {c: q for c, q in CASES.items() if q["form"] in forms and q["family"] not in skip}
    subs = [{"id": c, "readouts": [{"layer": v, "tokens": x} for v, x in tokens(q, lens, arm).items()]} for c, q in qs.items()]
    card = ThreadPoolExecutor().submit(evaluate, subs, name="e67_luna", model="gpt-6-luna", questions=qs, out_dir="runs/e67_luna").result()
    print(f"{lens} {arm} {forms}: {card['run']['judge_calls_made']} calls made, {card['run']['judge_calls_reused']} reused, ${card['run']['judge_cost_usd']}", flush=True)
    rows = {r["id"]: r for r in map(json.loads, open("runs/e67_luna/results.jsonl"))}
    json.dump(rows, open(f"runs/e67_luna/results_{lens}_{arm}_{'_'.join(forms)}.json", "w"))
    return rows

if __name__ == "__main__" and sys.argv[1] == "luna":
    lens, arm, forms, skip = sys.argv[2], sys.argv[3], tuple(sys.argv[4].split(",")), tuple(sys.argv[5].split(",")) if len(sys.argv) > 5 else ()
    R = {a: luna_run(lens, a, forms, skip) for a in ("base", arm)}
    ok = [c for c in R["base"] if all(R[a][c]["status"] == "judged" for a in R)]
    print(f"{len(ok)} of {len(R['base'])} cases judged in both runs")
    P = {a: per_case({c: [R[a][c]["layer_votes"].get(str(v)) for v in VISITS] for c in ok}) for a in R}
    out = {"lens": lens, "arm": arm}
    report(P, ok, list(R), out)
    json.dump(out, open(f"runs/e67/luna_{lens}_{arm}_{'_'.join(forms)}.json", "w"), indent=1)  # skip: families left out, comma-separated
