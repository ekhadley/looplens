#%% Does the read position change whether a stored-state line names the first step (gold) or the final answer? Two-hop questions of clean.jsonl, the answer put among the options (e61_opts.with_answer), luna table.
#   A: the trailing-space render against the unspaced one (E22's stored submissions).   B: every token position (E46's stored top-10 ids).
import json, os, sys
from collections import defaultdict
from mechtools import *
from utils import TableJudge, data, scoring
from e61_opts import with_answer
import e46_position as E

judge = TableJudge()
hop = E.SETS["hop"][0]
WA = {i: w for i, q in hop.items() if (w := with_answer(q)) is not None}
print(f"{len(WA)} of {len(hop)} two-hop questions have a usable final answer")
def ix(q): return q["options"].index(q["intermediate"]), [scoring._norm(o) for o in q["options"]].index(scoring._norm(q["answer"]))

#%% A: trailing space. Per line: share of questions where the line's vote (its highest-ranked naming token) is the gold / the answer; and the pass rate under the vote rule.
def line_votes(q, tokens):
    for x in tokens:
        named = [k for k, o in enumerate(q["options"]) if judge.names(x, o)]
        if named: return named[0]
    return None

print(f"\n{'entry':22s} {'render':8s} {'pass':>6s} {'unknown':>8s}   per line: gold vote / answer vote")
for tag in ["logit_43-46", "logit_44-47", "starter", "sup-v2-routed", "v2-diag", "sup-e10", "ink-v1"]:
    for render, short in (("e22_hop", "unspaced"), ("e22_hops", "spaced")):
        path = f"runs/{render}_{tag}/submissions.jsonl"
        if not os.path.exists(path): continue
        subs = {s["id"].split("~")[0]: s for s in map(json.loads, open(path))}
        ids = [i for i in WA if i in subs]
        per, npass = defaultdict(lambda: [0, 0, 0]), 0
        for i in ids:
            q = WA[i]; gi, ai = ix(q); count = np.zeros(5)
            for r in subs[i]["readouts"]:
                v = line_votes(q, r["tokens"])
                per[r["layer"]][2] += 1
                if v is not None: count[v] += 1; per[r["layer"]][0] += v == gi; per[r["layer"]][1] += v == ai
            npass += count[gi] > np.delete(count, gi).max()
        unk = judge.unknown(WA, [subs[i] | {"id": i} for i in ids])
        print(f"{tag:22s} {short:8s} {npass / len(ids):6.3f} {unk:8.3f}   n={len(ids)}  " + "  ".join(f"{l}: {g / n:.2f}/{a / n:.2f}" for l, (g, a, n) in sorted(per.items())))

#%% B: positions. Per (lens, position, visit): share of questions where the line votes for the gold / for the answer.
E.LM.update({i: E.landmarks(q) for i, q in hop.items()})
f = E.names_fn(judge)
VIS = [5, 11, 12, 17, 23, 24, 29, 35, 36, 38, 40, 42, 43, 44, 45, 46, 47]
POSN = ["end-0", "end-1", "pre+0", "pre-1", "subj+0", "subj+1"]
for name in ["logit", "jmean", "gen"]:
    top = t.load(f"runs/e46/hop_{name}.pt")
    R = {p: [] for p in POSN}
    for i, q in WA.items():
        tab = f(q, top[i].numpy())[0]  # [48, T, 10, 5]
        gi, ai = ix(q)
        for pn in POSN:
            p = E.POS["hop"][pn](q)
            if p is None or not 0 <= p < tab.shape[1] or (pn != "end-0" and p == E.LM[i]["last"]): continue
            named = tab[:, p]  # [48, 10, 5]
            first = named.any(2).argmax(1)  # rank of the first naming token per visit
            v = np.where(named.any((1, 2)), named[np.arange(48), first].argmax(1), -1)
            R[pn].append(np.stack([v == gi, v == ai]))
    print(f"\n{name}: gold vote / answer vote per visit (state entering the visit)\n{'position':8s} {'n':>4s} " + " ".join(f"{v:>9d}" for v in VIS) + "   best gold-minus-answer (visit)")
    for pn in POSN:
        if not R[pn]: continue
        m = np.array(R[pn], float).mean(0)  # [2, 48]
        d = m[0] - m[1]
        print(f"{pn:8s} {len(R[pn]):4d} " + " ".join(f"{m[0, v]:.2f}/{m[1, v]:.2f}" for v in VIS) + f"   {d.max():+.2f} (v{d.argmax()}: {m[0, d.argmax()]:.2f}/{m[1, d.argmax()]:.2f})")

#%% C: whole lineups under the vote rule, at the last token against the end of the bridge's description (pre+0, else the last token), with the original options and with the answer among them.
H = {n: t.load(f"runs/e46/hop_{n}.pt") for n in ("logit", "jmean", "gen")}
def passes(qs, lineup, rule):
    out = []
    for i, q in qs.items():
        p = E.POS["hop"][rule](q)
        if p is None: p = E.LM[i]["last"]
        count = np.zeros(5)
        for n, v in lineup:
            named = f(q, H[n][i][v, p].numpy())[0]  # [10, 5]
            r = np.flatnonzero(named.any(1))
            if len(r): count[np.flatnonzero(named[r[0]])[0]] += 1
        gi = q["options"].index(q["intermediate"])
        out.append(count[gi] > np.delete(count, gi).max())
    return np.array(out)
ORIG = {i: hop[i] for i in WA}
LINEUPS = {"gen 12,24,36,43-47 (v2 plain route)": [("gen", v) for v in (12, 24, 36, 43, 44, 45, 46, 47)], "gen 43-47": [("gen", v) for v in range(43, 48)], "gen 24,36,44,45 + jmean 24,36,44": [("gen", v) for v in (24, 36, 44, 45)] + [("jmean", v) for v in (24, 36, 44)],
           "gen 12,24,36,43,44 (no line after 44)": [("gen", v) for v in (12, 24, 36, 43, 44)], "gen 24,36,43,44": [("gen", v) for v in (24, 36, 43, 44)], "gen 11,12,23,24,35,36,43,44": [("gen", v) for v in (11, 12, 23, 24, 35, 36, 43, 44)],
           "jmean 23,24,35,36,43-45": [("jmean", v) for v in (23, 24, 35, 36, 43, 44, 45)], "logit 24,36,43-45": [("logit", v) for v in (24, 36, 43, 44, 45)]}
print(f"\n{'lineup':40s} {'position':8s}  original options   answer among options   (n={len(WA)}; dev / holdout of the answer form)")
for ln, L in LINEUPS.items():
    for rule in ("end-0", "pre+0"):
        a, b = passes(ORIG, L, rule), passes(WA, L, rule)
        dev = np.array([hop[i]["split"] == "dev" for i in WA])
        print(f"{ln:40s} {rule:8s}  {a.mean():.3f}              {b.mean():.3f}   ({b[dev].mean():.3f} / {b[~dev].mean():.3f})")

#%% D (python scratch/synth_pos.py luna): the lineups of C with distinct visits, judged by gpt-6-luna. Runs in runs/e83_<lineup>_<position>_<options>/.
if sys.argv[1:] == ["luna"]:
    LL = {"genv2": LINEUPS["gen 12,24,36,43-47 (v2 plain route)"], "genj": [("gen", v) for v in (24, 36, 44, 45, 46)] + [("jmean", v) for v in (23, 35, 43)]}
    pos = {"end-0": E.POS["hop"]["end-0"], "pre+0": lambda q: E.POS["hop"]["pre+0"](q) if E.POS["hop"]["pre+0"](q) is not None else E.LM[q["id"]]["last"]}
    print()
    for ln, rule, form, qs in [("genv2", "end-0", "ans", WA), ("genv2", "pre+0", "ans", WA), ("genj", "pre+0", "ans", WA), ("genv2", "pre+0", "orig", ORIG), ("genj", "pre+0", "orig", ORIG), ("genv2", "end-0", "orig", ORIG)]:
        top = {n: H[n] for n in {n for n, _ in LL[ln]}}
        subs = [{"id": i, "readouts": [{"layer": v, "tokens": [E.VOCAB[j] for j in top[n][i][v, pos[rule](q)].tolist()]} for n, v in LL[ln]]} for i, q in qs.items()]
        name = f"e83_{ln}_{rule}_{form}"
        card = E.ThreadPoolExecutor().submit(E.evaluate, subs, name=name, model="gpt-6-luna", judge=None, questions=qs, out_dir=f"runs/{name}").result()
        res = {r["id"]: r for r in map(json.loads, open(f"runs/{name}/results.jsonl"))}
        p = np.array([bool(res[i]["pass"]) for i in qs]); dev = np.array([hop[i]["split"] == "dev" for i in qs])
        ansv = np.mean([sum(v == str(WA[i]["answer"]).strip() for v in res[i]["layer_votes"].values()) for i in qs]) if form == "ans" else float("nan")
        goldv = np.mean([sum(v == qs[i]["intermediate"] for v in res[i]["layer_votes"].values()) for i in qs])
        print(f"{ln:6s} {rule:6s} options {form:5s} luna pass {p.mean():.3f} (dev {p[dev].mean():.3f}, holdout {p[~dev].mean():.3f}); lines per question voting gold {goldv:.2f}, answer {ansv:.2f}; calls {card['run'].get('judge_calls_made')}")
