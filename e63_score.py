#%% E63: one-state demotion rules, scored as whole lineups on the answer-in-options (collision) form of the multi-step questions and on guard sets.
#   python e63_score.py table                    every rule under the luna table -> runs/e63/table.json (per family pass counts, paired differences, cross-fit parameters)
#   python e63_score.py unknown <rule> ...               the share of a rule's tokens that the luna table has never seen against their options
#   python e63_score.py report <forms> <rule> ...        rules scored as submissions with gpt-6-luna (calls kept in runs/e63_luna/) against the unchanged lineup: per family,
#                                                        macro means, bootstrap intervals, where the lines vote -> runs/e63/luna_<forms>.json. forms: col,guard or col,orig,guard
# A rule is "<name>[.<N>][.<parameter>]": base, a1, a3, c, d, b.<N>.<lambda>, e.<N>.<m>, with N the next-token lens (logit or next).
# A line is F's top 30 tokens (e63_read.py) with some removed or reordered, cut to 10. "Word" is a token after the judge's normalization (scoring._norm).
import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, U, TableJudge, stratum, data
from lens_eval import scoring
from lens_eval.run import evaluate
from e61_opts import with_answer

SETS = ("clean", "broad", "cand", "cand2", "shift", "arith2")
VOCAB = tok.batch_decode([[i] for i in range(len(U))])
NORM = [scoring._norm(x) for x in VOCAB]
READ = {s: t.load(f"runs/e63/read/{s}.pt") for s in SETS}
LUNA_ARITH = ("arith2-eq",)  # the render judged with gpt-6-luna: plain `{e} = `
TRANSLATION = ("multilingual", "mlh", "mlt")  # the final answer is the gold in another language, and one token can name both options: scored apart, and not judged with gpt-6-luna
os.makedirs("runs/e63", exist_ok=True)

def family(s, q):
    if s == "clean" and q["family"] == "readout": return stratum(q)
    return q["family"]

def half(q):
    return q["split"] if q.get("split") in ("dev", "holdout") else ("dev", "holdout")[int(hashlib.md5(q["id"].encode()).hexdigest(), 16) % 2]

def cases():
    """{case id: question} in three forms. col: a multi-step question with one distractor replaced by its final answer. orig: the same question with its own options.
    guard: a question with no usable final answer (one-step questions, and the story families). The case id is <form>|<set>|<question id>."""
    out = {}
    for s in SETS:
        for i, q in data.read_questions(f"data/{s}.jsonl").items():
            if i not in READ[s]: continue
            q = q | {"set": s, "qid": i, "family": family(s, q), "half": half(q)}
            w = with_answer(q)
            if w: out[f"col|{s}|{i}"], out[f"orig|{s}|{i}"] = w | {"form": "col"}, q | {"form": "orig"}
            else: out[f"guard|{s}|{i}"] = q | {"form": "guard"}
    return {k: q | {"id": k} for k, q in out.items()}

CASES = cases()
B_STANDIN = ("readout-entity", "readout-processing", "broad")

def line(row, k, rule):
    """The indices into F's top 30 that the rule keeps at line k, best first."""
    name, *rest = rule.split(".")
    F_lp, words = row["F_lp"][k], [NORM[i] for i in row["F_ids"][k].tolist()]
    keep = list(range(30))
    if name == "base": return keep
    N = rest[0] if rest else "logit"
    N_words = [NORM[i] for i in row[f"{N}_ids"][k].tolist()]
    if name in ("a1", "a3", "c"):
        ban = set(N_words[:3 if name == "a3" else 1]) - {words[0], ""}
        cut = [j for j in keep if words[j] in ban]
        if name == "c":  # as many other tokens of ranks 2-10 as a1 removes from the top 10, at random
            n = sum(j < 10 for j in cut)
            rng = np.random.default_rng(int(hashlib.md5(f"{row['key']}|{k}".encode()).hexdigest(), 16) % 2**32)
            pool = [j for j in range(1, 10) if j not in cut]
            cut = rng.choice(pool, min(n, len(pool)), replace=False).tolist() if n else []
        return [j for j in keep if j not in cut]
    if name in ("d", "d3", "d10"):
        ban = set(N_words[:int(name[1:] or 1)]) - {""}
        return [j for j in keep if words[j] not in ban]
    if name == "b":
        pen = float(rest[1]) * (row[f"{N}_at_F"][k] - row[f"{N}_lp"][k][9]).clamp(min=0)
        return (F_lp - pen).argsort(descending=True).tolist()
    if name == "e":
        w = N_words[0]
        mine, other = [j for j in keep if words[j] == w], [j for j in keep if words[j] != w]
        return other if w and mine and float(F_lp[mine[0]] - F_lp[other[0]]) < float(rest[1]) else keep
    if name == "e3":  # e's condition, and then N's top 3 words go
        w, ban = N_words[0], set(N_words[:3]) - {""}
        mine, other = [j for j in keep if words[j] == w], [j for j in keep if words[j] != w]
        return [j for j in keep if words[j] not in ban] if w and mine and float(F_lp[mine[0]] - F_lp[other[0]]) < float(rest[1]) else keep
    raise ValueError(rule)

def lines_of(row, rule):
    """(the line indices a rule reads, the rule without its lineup prefix). "v44+<rule>" reads only the lines at visits up to 44 on the chat and plain routes."""
    if not rule.startswith("v44+"): return list(range(len(row["visits"]))), rule
    return [k for k, v in enumerate(row["visits"]) if v <= 44 or row["route"] == "sum"], rule[4:]

def tokens(case, rule):
    """{visit: the line's 10 tokens} for a case under a rule."""
    row = READ[case["set"]][case["qid"]] | {"key": f"{case['set']}|{case['qid']}"}
    ks, rule = lines_of(row, rule)
    return {row["visits"][k]: [VOCAB[row["F_ids"][k][j]] for j in line(row, k, rule)[:10]] for k in ks}

#%% the luna table, applied to F's 30 tokens once per case: NAMES[case][k] = [30, options] bool
def names_matrix(judge):
    out = {}
    for cid, q in pbar(CASES.items(), desc="names"):
        row, opts = READ[q["set"]][q["qid"]], [scoring._norm(o) for o in q["options"]]
        out[cid] = np.array([[[bool(NORM[i]) and (NORM[i] == o or (NORM[i], o) in judge.table) for o in opts] for i in ids] for ids in row["F_ids"].tolist()])
    return out

def vote(named):
    """The option a line votes for: the one named at the best rank, -1 when none is named or two share the best rank (scoring.layer_votes). named is [10, options]."""
    hit = named.any(0)
    if not hit.any(): return -1
    first = np.where(hit, named.argmax(0), 99)
    return int(first.argmin()) if (first == first.min()).sum() == 1 else -1

def table_votes(rule, NAMES):
    """{case id: [the option index each line votes for]} under the luna table."""
    out = {}
    for cid, q in CASES.items():
        row = READ[q["set"]][q["qid"]] | {"key": f"{q['set']}|{q['qid']}"}
        ks, r = lines_of(row, rule)
        if r == "oracle":  # the ceiling of any demotion: no token counts as naming the final answer (collision form only)
            N = NAMES[cid].copy()
            if q["form"] == "col": N[:, :, q["options"].index(str(q["answer"]).strip())] = False
            out[cid] = [vote(N[k][:10]) if k in ks else -1 for k in range(len(row["visits"]))]
        else:
            out[cid] = [vote(NAMES[cid][k][line(row, k, r)[:10]]) if k in ks else -1 for k in range(len(row["visits"]))]
    return out

def passed(votes, q):
    gold = q["options"].index(q["intermediate"])
    count = Counter(v for v in votes if v >= 0)
    return count[gold] > max((n for o, n in count.items() if o != gold), default=0)

#%% scores. A group's score is the unweighted mean of its families' pass rates, over families with at least 20 cases (arith2's renders would otherwise swamp the rest).
def fams(form, ids):
    by = defaultdict(list)
    for cid in ids:
        if CASES[cid]["form"] == form: by[CASES[cid]["family"]].append(cid)
    return {f: v for f, v in by.items() if len(v) >= 20}

def groups(ids):
    col, orig = fams("col", ids), fams("orig", ids)
    guard = {f: v for f, v in fams("guard", ids).items() if f not in col}  # a multi-step family's few questions without a usable final answer are not a guard
    main = lambda fs: {f: v for f, v in fs.items() if f not in TRANSLATION}
    return {"col": main(col), "orig": main(orig), "B": {f: v for f, v in guard.items() if f in B_STANDIN}, "guard other": {f: v for f, v in guard.items() if f not in B_STANDIN}, "col translation": {f: v for f, v in col.items() if f in TRANSLATION}}

def macro(P, group):
    return float(np.mean([np.mean([P[c] for c in v]) for v in group.values()]))

def paired(Pa, Pb, group, n_boot=2000):
    """b minus a on a group, with a 95% bootstrap interval: cases resampled within each family, the two kept paired."""
    rng = np.random.default_rng(0)
    d = [np.array([Pb[c] - Pa[c] for c in v], dtype=float) for v in group.values()]
    boots = np.mean([x[rng.integers(0, len(x), (n_boot, len(x)))].mean(1) for x in d], 0)
    return float(np.mean([x.mean() for x in d])), np.percentile(boots, [2.5, 97.5]).round(3).tolist()

if __name__ == "__main__" and sys.argv[1] == "table":
    judge = TableJudge()
    NAMES = names_matrix(judge)
    G = groups(CASES)
    print({g: {f: len(v) for f, v in fs.items()} for g, fs in G.items()})
    LAMBDAS, MARGINS = (0.25, 0.5, 1, 2, 4), (0.5, 1, 2, 3, 5, 8)
    RULES = ["base", "oracle", "v44+base", "v44+oracle"] + [f"{r}.{N}" for N in ("logit", "next") for r in ("a1", "a3", "c", "d", "d3", "d10")]
    RULES += [f"{r}.{N}.{x}" for r, xs in (("b", LAMBDAS), ("e", MARGINS), ("e3", MARGINS)) for N in ("logit", "next") for x in xs] + [f"v44+e3.{N}.{x}" for N in ("logit", "next") for x in MARGINS]
    V = {r: table_votes(r, NAMES) for r in pbar(RULES, desc="rules")}
    P = {r: {c: passed(v, CASES[c]) for c, v in V[r].items()} for r in RULES}
    out = {"n": {g: {f: len(v) for f, v in fs.items()} for g, fs in G.items()}, "rules": {}, "crossfit": {}}
    print(f"{'rule':14s} " + " ".join(f"{g:>24s}" for g in G))
    for r in RULES:
        res = {g: {"score": macro(P[r], fs), "diff": paired(P["base"], P[r], fs), "fam": {f: int(sum(P[r][c] for c in v)) for f, v in fs.items()}} for g, fs in G.items()}
        out["rules"][r] = res
        print(f"{r:14s} " + " ".join(f"{x['score']:.3f} {x['diff'][0]:+.3f} [{x['diff'][1][0]:+.3f},{x['diff'][1][1]:+.3f}]" for x in res.values()), flush=True)
    # cross-fit: the parameter with the best mean of the collision score and the B stand-in score on one half is scored on the other half
    for stem, xs in (("b", LAMBDAS), ("e", MARGINS), ("e3", MARGINS), ("v44+e3", MARGINS)):
        for rules in ([f"{stem}.{N}.{x}" for x in xs] for N in ("logit", "next")):
            Pcf, chosen = {}, {}
            for fit, test in (("dev", "holdout"), ("holdout", "dev")):
                Gf = groups([c for c, q in CASES.items() if q["half"] == fit])
                best = max(rules, key=lambda r: macro(P[r], Gf["col"]) + macro(P[r], Gf["B"]))
                chosen[test] = best
                Pcf |= {c: P[best][c] for c, q in CASES.items() if q["half"] == test}
            name = ".".join(rules[0].split(".")[:2]) + ".cf"
            res = {g: {"score": macro(Pcf, fs), "diff": paired(P["base"], Pcf, fs)} for g, fs in G.items()}
            out["crossfit"][name] = {"chosen": chosen, **res}
            print(f"{name:14s} " + " ".join(f"{x['score']:.3f} {x['diff'][0]:+.3f} [{x['diff'][1][0]:+.3f},{x['diff'][1][1]:+.3f}]" for x in res.values()) + f"  {chosen}", flush=True)
    # where the unchanged lineup's lines vote, per group of visits: gold, the final answer (collision form only), another option, nothing
    shares = defaultdict(lambda: np.zeros(4))
    for cid, votes in V["base"].items():
        q = CASES[cid]
        if q["form"] != "col": continue
        gold, ans = q["options"].index(q["intermediate"]), q["options"].index(str(q["answer"]).strip())
        for v, o in zip(READ[q["set"]][q["qid"]]["visits"], votes):
            shares[q["family"], "early" if v < 42 else "42-44" if v < 45 else "45-47"][0 if o == gold else 1 if o == ans else 3 if o < 0 else 2] += 1
    out["line_shares_table"] = {f"{f}|{b}": (x / x.sum()).round(3).tolist() for (f, b), x in sorted(shares.items())}
    json.dump(out, open("runs/e63/table.json", "w"), indent=1)

#%% gpt-6-luna
def luna_cases(forms):
    return {c: q for c, q in CASES.items() if q["form"] in forms and q["family"] not in TRANSLATION and (q["set"] != "arith2" or q["family"] in LUNA_ARITH) and (q["form"] != "guard" or q["family"] in B_STANDIN)}

def luna_run(rule, forms=("col", "guard")):
    """The rule scored as a submission on the collision cases and the B stand-in (and the original-options form on request). Returns {case id: result row}."""
    qs = luna_cases(forms)
    subs = [{"id": c, "readouts": [{"layer": v, "tokens": x} for v, x in tokens(q, rule).items()]} for c, q in qs.items()]
    out_dir = "runs/e63_luna"  # one folder for every rule, so a readout that a rule leaves unchanged is judged once (the evaluator reuses a call with the same prompt)
    card = ThreadPoolExecutor().submit(evaluate, subs, name="e63_luna", model="gpt-6-luna", questions=qs, out_dir=out_dir).result()
    print(f"{rule} {forms}: {card['run']['judge_calls_made']} calls made, {card['run']['judge_calls_reused']} reused, ${card['run']['judge_cost_usd']}", flush=True)
    rows = [json.loads(l) for l in open(f"{out_dir}/results.jsonl")]
    json.dump({"rule": rule, "forms": forms, "calls_made": card["run"]["judge_calls_made"], "rows": rows}, open(f"{out_dir}/results_{rule}_{'_'.join(forms)}.json", "w"))
    return {r["id"]: r for r in rows}

if __name__ == "__main__" and sys.argv[1] == "unknown":
    judge = TableJudge()
    for rule in sys.argv[2:]:
        for form in ("col", "orig", "guard"):
            qs = luna_cases((form,))
            subs = [{"id": c, "readouts": [{"layer": v, "tokens": x} for v, x in tokens(q, rule).items()]} for c, q in qs.items()]
            print(f"{rule} {form}: {len(qs)} cases, luna has never judged {judge.unknown(qs, subs):.1%} of the tokens against their options")

if __name__ == "__main__" and sys.argv[1] == "report":
    forms = tuple(sys.argv[2].split(","))
    R = {rule: luna_run(rule, forms) for rule in ["base"] + sys.argv[3:]}
    ok = [c for c in R["base"] if all(R[r][c]["status"] == "judged" for r in R)]
    print(f"{len(ok)} of {len(R['base'])} cases judged in every run")
    G = {g: fs for g, fs in groups(ok).items() if fs}
    P = {r: {c: bool(R[r][c]["pass"]) for c in ok} for r in R}
    out = {"n": {g: {f: len(v) for f, v in fs.items()} for g, fs in G.items()}, "rules": {}}
    for r in R:
        res = {g: {"score": macro(P[r], fs), "diff": paired(P["base"], P[r], fs), "fam": {f: int(sum(P[r][c] for c in v)) for f, v in fs.items()}} for g, fs in G.items()}
        out["rules"][r] = res
        print(f"{r:14s} " + " ".join(f"{g} {x['score']:.3f} {x['diff'][0]:+.3f} [{x['diff'][1][0]:+.3f},{x['diff'][1][1]:+.3f}]" for g, x in res.items()))
        for g, x in res.items(): print(f"    {g}: " + " ".join(f"{f} {k}/{len(G[g][f])}" for f, k in x["fam"].items()))
    # where each run's lines vote on the collision cases
    for r in R:
        shares = defaultdict(lambda: np.zeros(4))
        for c in ok:
            q = CASES[c]
            if q["form"] != "col": continue
            for v in READ[q["set"]][q["qid"]]["visits"]:
                o = R[r][c]["layer_votes"].get(str(v))
                shares[q["family"], "early" if v < 42 else "42-44" if v < 45 else "45-47"][0 if o == q["intermediate"] else 1 if o == str(q["answer"]).strip() else 3 if o is None else 2] += 1
        out["rules"][r]["line_shares"] = {f"{f}|{b}": (x / x.sum()).round(3).tolist() for (f, b), x in sorted(shares.items())}
    json.dump(out, open(f"runs/e63/luna_{'_'.join(forms)}.json", "w"), indent=1)
