#%% E105: the two-route entry's lineup rechecked line by line, from stored readouts (no model run, no paid judge call).
#   python e105_recount.py votes     the luna table's vote of every stored line on every question -> runs/e105/votes.pt (imports utils, a few GB)
#   python e105_recount.py           the tables, from runs/e105/votes.pt -> runs/e105/report.txt, runs/e105/tables.json
# Lines per question: the stored-state lines of v11m's NDIF runs (gen 12, 24, 36 on plain text, gen 44), and every box reader at every visit it was read at (runs/e96/box/).
# A question passes when the gold has strictly more votes than any other option. Two option conditions: "orig" (the set's own options) and "ans" (the final answer in place of a distractor).
import glob
import sys
from collections import Counter, defaultdict

from mechtools import *

from e61_opts import with_answer
from e96_sets import RUNS

OUT = "runs/e105"
GEN = ("gen12", "gen24", "gen36", "gen44")
NOW = ("fwp-r16@26", "fwp-r16@29", "e96-w-r16@37", "e96-w-r16@38", "e96-wn-r16@39", "e96-wn-r16@40")  # the restart lines of the entry on the board (lineup A+FWp)
E92T = ("e92-emoji", "e92-taller", "e92-convert", "e92-rhyme", "e92-speaker", "e92-food", "e92-weather")
E93STRONG, E93END = ("saying", "parallel", "contrast", "sequence", "group", "riddle", "qa"), ("endanimal", "endcolor", "endfood", "endjob", "endnumber", "endplace", "endtime")
SAW_E93 = ("e96-b", "e102c-", "e102e-")  # readers trained on E93's rows (all kinds but contrast and endjob)

if sys.argv[1:] == ["votes"]:
    from utils import TableJudge, data
    from e84_check import n_sp
    from e102_lineups import vote
    judge = TableJudge()
    box = {}  # (set, reader) -> {id: {visit: tokens}}
    for f in glob.glob("runs/e96/box/*/*_c0_tokens.json"):
        name = os.path.basename(f)[: -len("_c0_tokens.json")]
        s = next((s for s in [f"e96s_{x}" for x in ("e93tr", "e93sel", "umgen", "um", "abc", "broad", "cand2", "cand", "chain", "e84", "e92", "shift")] + ["e98"] if name.startswith(s + "_")), None)
        if s and s != "e96s_e93sel": box[s, name[len(s) + 1:]] = f
    Q, V = [], {"orig": defaultdict(dict), "ans": defaultdict(dict)}  # V[condition][line] = {question index: option index voted for, -1 for none}
    def add(q: dict, s: str, fam: str, route, lines: dict):
        n, g = len(Q), q["options"].index(q["intermediate"])
        qa = with_answer(q)
        Q.append({"id": q["id"], "set": s, "family": fam, "route": route, "gold": g, "one": n_sp(q["intermediate"]) == 1, "ans": qa["options"].index(str(q["answer"]).strip()) if qa else -1})
        for line, toks in lines.items():
            V["orig"][line][n] = vote(toks, q["options"], judge.names)
            if qa: V["ans"][line][n] = vote(toks, qa["options"], judge.names)
    for s, runs in RUNS.items():
        keep = {q["id"] for q in map(json.loads, open(f"data/e96s_{s}.jsonl"))}
        rows, reads = {}, {}
        for r in runs:
            rows |= {q["id"]: q for q in map(json.loads, open(f"runs/{r}/rows.jsonl")) if q["id"] in keep}
            reads |= {x["id"]: x["readouts"] for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl")) if x["id"] in keep}
        toks = {rd: json.load(open(f)) for (s2, rd), f in box.items() if s2 == f"e96s_{s}"}
        for i, q in pbar(rows.items(), desc=s):
            lines = {f"gen{x['layer']}": x["tokens"] for x in reads[i] if x["layer"] in (12, 24, 36, 44)}
            lines |= {f"{rd}@{v}": tk for rd, d in toks.items() for v, tk in d[i].items()}
            add(q, s, "broad" if s == "broad" else q["family"], {7: "chat", 10: "plain"}[len(reads[i])], lines)
    for s, tag in (("e96s_e93tr", "e93"), ("e98", "e98")):  # restart lines only: no NDIF run, so no stored-state line
        toks = {rd: json.load(open(f)) for (s2, rd), f in box.items() if s2 == s}
        for q in pbar(list(map(json.loads, open(f"data/{s}.jsonl"))), desc=s):
            add(q, tag, f"{tag}:{q['groups']['kind']}", None, {f"{rd}@{v}": tk for rd, d in toks.items() for v, tk in d[q["id"]].items()})
    os.makedirs(OUT, exist_ok=True)
    t.save({"Q": Q, "V": {c: dict(v) for c, v in V.items()}, "judge": judge.model}, f"{OUT}/votes.pt")
    print(f"{green}{len(Q)} questions, {len(V['orig'])} lines, {sum(q['ans'] >= 0 for q in Q)} questions with the final answer as an option; judge {judge.model}{endc}")
    sys.exit()

#%% load: vote matrices [line, question], -2 where the line was not read on the question
S = t.load(f"{OUT}/votes.pt")
Q, LINES = S["Q"], sorted(S["V"]["orig"])
IX = {l: k for k, l in enumerate(LINES)}
M = {c: np.full((len(LINES), len(Q)), -2, dtype=np.int8) for c in S["V"]}
for c, v in S["V"].items():
    for l, d in v.items(): M[c][IX[l], list(d)] = list(d.values())
gold, ansopt = np.array([q["gold"] for q in Q]), np.array([q["ans"] for q in Q])
fam, route, one, qset = (np.array([q[k] for q in Q]) for k in ("family", "route", "one", "set"))
kind = np.array([f.split(":")[-1] for f in fam])
GROUPS = {  # name -> mask of questions; one-token golds only where a set has longer ones
    "local": np.isin(qset, [s for s in RUNS if s != "e92"]) & one,
    "e92 test kinds": np.isin(fam, E92T) & one,
    "e93 strong plan": (qset == "e93") & np.isin(kind, E93STRONG),
    "e93 end-with-X": (qset == "e93") & np.isin(kind, E93END),
    "e98 pattern": fam == "e98:pattern", "e98 transl, scene": np.isin(fam, ["e98:transl", "e98:scene"]),
}
report = []
def emit(s=""):
    print(s); report.append(re.sub(r"\x1b\[[0-9;]*m", "", s))

def passed(lines, cond="orig") -> np.ndarray:
    """Whether each question passes with these lines (a line not read on a question casts no vote there)."""
    v = M[cond][[IX[l] for l in lines]]  # [line, question]
    counts = np.stack([(v == o).sum(0) for o in range(5)])  # [option, question]
    g = counts[gold, np.arange(len(Q))]
    counts[gold, np.arange(len(Q))] = -1
    return g > counts.max(0)

def entry(restart=NOW, gen=GEN, extra=()) -> list:
    """The lines of an entry: gen 12, 24, 36 vote only on plain-route questions, which the vote matrix already says (-2 on chat)."""
    return [*gen, *restart, *extra]

emit(f"{len(Q)} questions, {len(LINES)} lines; judge {S['judge']}; with the final answer as an option: {(ansopt >= 0).sum()}")
emit("groups: " + ", ".join(f"{g} {m.sum()}" for g, m in GROUPS.items()) + f"; local with the answer as an option {(GROUPS['local'] & (ansopt >= 0)).sum()}")
tables = {}

#%% T1: every line's gold votes and wrong votes, by group (share of the group's questions that the line was read on)
emit(f"\n{bold}T1. Per line: gold-vote rate / wrong-vote rate by group (blank: not read there). 'ans' columns: the final answer among the options, share voting gold / the answer{endc}")
cols = list(GROUPS)
emit(f"{'line':22s} " + " ".join(f"{g[:17]:>17s}" for g in cols) + f" {'local ans: gold/ans':>20s} {'e92test ans':>12s}")
tables["lines"] = {}
for l in [*GEN, *NOW, *[x for x in LINES if x not in GEN + NOW]]:
    row, cells = {}, []
    for g, m in GROUPS.items():
        v = M["orig"][IX[l]][m]
        v = v[v > -2]
        if len(v) < 30: cells.append(f"{'':>17s}"); continue
        gg = gold[m][M["orig"][IX[l]][m] > -2]
        row[g] = (float((v == gg).mean()), float(((v >= 0) & (v != gg)).mean()), len(v))
        cells.append(f"{row[g][0]:8.2f} /{row[g][1]:5.2f}  ")
    for g in ("local", "e92 test kinds"):
        m = GROUPS[g] & (ansopt >= 0) & (M["ans"][IX[l]] > -2)
        if m.sum() < 50: cells.append(f"{'':>12s}"); continue
        v = M["ans"][IX[l]][m]
        row[g + " ans"] = (float((v == gold[m]).mean()), float((v == ansopt[m]).mean()), int(m.sum()))
        cells.append(f"{row[g + ' ans'][0]:10.2f} /{row[g + ' ans'][1]:5.2f}" + ("    " if g == "local" else ""))
    tables["lines"][l] = row
    emit(f"{l:22s} " + " ".join(cells) + (f"  {gray}<- in the entry{endc}" if l in GEN + NOW else ""))

#%% T2: the entry with stored-state lines left out, and each line's marginal effect
def summary(lines, cond="orig") -> dict:
    p = passed(lines, cond)
    return {g: int(p[m & ((ansopt >= 0) if cond == "ans" else True)].sum()) for g, m in GROUPS.items()}
FULL = ("local", "e92 test kinds")  # the groups with stored-state lines
def table(named: dict, title: str, key: str):
    emit(f"\n{bold}{title}{endc}")
    base = {c: passed(next(iter(named.values())), c) for c in M}
    hdr = f"{'lineup':44s} " + " ".join(f"{g[:13]:>13s}" for g in FULL) + "   | answer among options: " + " ".join(f"{g[:13]:>13s}" for g in FULL[:2]) + "   | local +/- vs first: orig, ans"
    emit(hdr)
    emit(f"{gray}{'n':44s} " + " ".join(f"{GROUPS[g].sum():13d}" for g in FULL) + "   |                        " + " ".join(f"{(GROUPS[g] & (ansopt >= 0)).sum():13d}" for g in FULL[:2]) + endc)
    tables[key] = {}
    for name, lines in named.items():
        o, a = summary(lines), summary(lines, "ans")
        d = []
        for c in ("orig", "ans"):
            m = GROUPS["local"] & ((ansopt >= 0) if c == "ans" else True)
            p = passed(lines, c)
            d.append(f"+{(p & ~base[c] & m).sum()}/-{(~p & base[c] & m).sum()}")
        tables[key][name] = {"orig": o, "ans": a}
        emit(f"{name:44s} " + " ".join(f"{o[g]:13d}" for g in FULL) + "   |                        " + " ".join(f"{a[g]:13d}" for g in FULL[:2]) + "   | " + ", ".join(d))

cur = entry()
table({"the entry (A+FWp)": cur, "without gen 12, 24, 36": entry(gen=("gen44",)), "without gen 44": entry(gen=GEN[:3]), "restart lines only": entry(gen=()),
       "without gen 12": entry(gen=("gen24", "gen36", "gen44")), "without gen 24": entry(gen=("gen12", "gen36", "gen44")), "without gen 36": entry(gen=("gen12", "gen24", "gen44")),
       **{f"without {l}": [x for x in cur if x != l] for l in NOW}}, "T2. The entry with lines left out (questions passed, one-token golds, luna table)", "cuts")

emit(f"\n{bold}T2b. Per family, where a cut moves 3 or more questions: the entry / without gen 12, 24, 36 / without gen 44 / restart only (orig; then ans where the family has it){endc}")
variants = [cur, entry(gen=("gen44",)), entry(gen=GEN[:3]), entry(gen=())]
tables["cuts_by_family"] = {}
for f in dict.fromkeys(fam[GROUPS["local"] | (qset == "e92")]):
    m = (fam == f) & one
    o = [int(passed(v)[m].sum()) for v in variants]
    ma = m & (ansopt >= 0)
    a = [int(passed(v, "ans")[ma].sum()) for v in variants] if ma.sum() >= 10 else None
    if max(o) - min(o) >= 3 or (a and max(a) - min(a) >= 3):
        tables["cuts_by_family"][f] = {"n": int(m.sum()), "orig": o, "n_ans": int(ma.sum()), "ans": a}
        emit(f"{f:14s} {Counter(route[m]).most_common(1)[0][0]:5s} n {m.sum():4d}  " + " / ".join(f"{x:4d}" for x in o) + (f"     ans n {ma.sum():4d}  " + " / ".join(f"{x:4d}" for x in a) if a else ""))

#%% T3: the free slots. One line added to the entry at an unused visit (27, 28, 41), and the entry without gen 12, 24, 36 with one line added
FREE = [l for l in LINES if l not in GEN and int(l.split("@")[1]) in (27, 28, 41)]
heldout_ok = lambda l: not l.startswith(SAW_E93)
def gain(lines, base, m, cond="orig"):
    p, b = passed(lines, cond), passed(base, cond)
    return int((p & ~b & m).sum()), int((~p & b & m).sum())
emit(f"\n{bold}T3. One line added at an unused visit: questions gained / lost against the entry. e93 columns count only for readers that never trained on E93 (others marked *){endc}")
emit(f"{'added line':22s} " + " ".join(f"{g[:17]:>17s}" for g in GROUPS) + f" {'local ans':>12s}")
tables["add_one"] = {}
for l in FREE:
    row = {g: gain(cur + [l], cur, m) for g, m in GROUPS.items()} | {"local ans": gain(cur + [l], cur, GROUPS["local"] & (ansopt >= 0), "ans")}
    tables["add_one"][l] = row
    emit(f"{l:22s} " + " ".join(f"{'+%d/-%d' % row[g]:>17s}" for g in GROUPS) + f" {'+%d/-%d' % row['local ans']:>12s}" + ("" if heldout_ok(l) else "  *"))

#%% T4: the reader at each visit. Every reader's line at a visit put in place of the entry's line there (or, at 27, 28, 41, added), scored on the whole entry
emit(f"\n{bold}T4. Another reader at one of the entry's restart visits: net questions against the entry (gained minus lost), orig; * = trained on E93{endc}")
emit(f"{'replacement line':28s} " + " ".join(f"{g[:17]:>17s}" for g in GROUPS) + f" {'local ans':>12s}")
tables["swap_one"] = {}
for old in NOW:
    v = old.split("@")[1]
    for l in [x for x in LINES if x not in GEN and x.split("@")[1] == v and x != old]:
        new = [l if x == old else x for x in cur]
        row = {g: gain(new, cur, m) for g, m in GROUPS.items()} | {"local ans": gain(new, cur, GROUPS["local"] & (ansopt >= 0), "ans")}
        tables["swap_one"][l] = row
        emit(f"{l:28s} " + " ".join(f"{row[g][0] - row[g][1]:+17d}" for g in GROUPS) + f" {row['local ans'][0] - row['local ans'][1]:+12d}" + ("" if heldout_ok(l) else "  *"))

#%% T5: a lineup search, cross-fit by family. Greedy: start from nothing, add the line (distinct visits, at most 10 per route) that most raises the mean pass rate over the choosing
# families; score on the other families. Pool: every stored line of a reader that never trained on E93 (so E93's kinds are held out for every candidate), with or without the gen lines.
rng = np.random.default_rng(0)
FAMS = [f for f in dict.fromkeys(fam) if ((fam == f) & one).sum() >= 20]
FM = {f: (fam == f) & one for f in FAMS}
def rate(lines, fams, cond="orig") -> float:
    p = passed(lines, cond)
    return float(np.mean([p[FM[f] & ((ansopt >= 0) if cond == "ans" else True)].mean() for f in fams if (FM[f] & ((ansopt >= 0) if cond == "ans" else True)).sum() >= 10]))
def greedy(pool, fams, start=(), limit=10) -> list:
    chosen = list(start)
    P = {l: None for l in pool}
    while len({l.split("@")[1] if "@" in l else l for l in chosen}) < limit:
        used = {l.split("@")[1] if "@" in l else l[3:] for l in chosen}
        cand = [l for l in pool if (l.split("@")[1] if "@" in l else l[3:]) not in used]
        if not cand: break
        best = max(cand, key=lambda l: rate(chosen + [l], fams))
        if rate(chosen + [l for l in [best]], fams) <= rate(chosen, fams) + 1e-9 and chosen: break
        chosen.append(best)
    return chosen
POOL = [l for l in LINES if l in GEN or heldout_ok(l)]
emit(f"\n{bold}T5. Greedy lineup search over {len(POOL)} lines of readers that never trained on E93, {len(FAMS)} families (20 or more one-token questions){endc}")
full = greedy(POOL, FAMS)
emit(f"chosen on every family (in-sample): {full}\n  mean family pass rate {rate(full, FAMS):.3f} against the entry's {rate(cur, FAMS):.3f}; with the answer among the options {rate(full, FAMS, 'ans'):.3f} against {rate(cur, FAMS, 'ans'):.3f}")
cf, picks = [], Counter()
for k in range(20):
    half = set(rng.choice(FAMS, len(FAMS) // 2, replace=False))
    rest = [f for f in FAMS if f not in half]
    g = greedy(POOL, sorted(half))
    picks.update(g)
    cf.append((rate(g, rest) - rate(cur, rest), rate(g, rest, "ans") - rate(cur, rest, "ans")))
cf = np.array(cf)
emit(f"cross-fit over 20 splits of the families (chosen on half, scored on the other half), difference to the entry: orig {cf[:, 0].mean():+.3f} ({np.percentile(cf[:, 0], 2.5):+.3f} to {np.percentile(cf[:, 0], 97.5):+.3f}), ans {cf[:, 1].mean():+.3f} ({np.percentile(cf[:, 1], 2.5):+.3f} to {np.percentile(cf[:, 1], 97.5):+.3f})")
emit("lines chosen most often over the 20 splits: " + ", ".join(f"{l} {n}" for l, n in picks.most_common(16)))
tables["search"] = {"in_sample": full, "crossfit": cf.tolist(), "picks": dict(picks)}

#%% T6: the free slots filled. With gen 12, 24, 36 gone both routes read the same seven lines and have three free slots, at visits 27, 28 and 41 (the only unused visits with box readouts).
U = entry(gen=("gen44",))
SEL = (qset == "e93") & np.isin(kind, ["contrast", "endjob"])  # E93's kinds that no reader trained on
COLS = {"local": GROUPS["local"], "e92 test": GROUPS["e92 test kinds"], "e93 strong": GROUPS["e93 strong plan"], "e93 end-X": GROUPS["e93 end-with-X"], "e93 sel": SEL, "pattern": GROUPS["e98 pattern"],
        **{f: (fam == f) & one for f in ("g-lang", "g-emo", "g-held", "g-user", "g-poem", "um", "sc-qa", "mmh")}}
ANS = {"local ans": GROUPS["local"] & (ansopt >= 0), "e92 ans": GROUPS["e92 test kinds"] & (ansopt >= 0)}
def line(name, lines, star=""):
    p, pa = passed(lines), passed(lines, "ans")
    tables["fills"][name] = {c: int(p[m].sum()) for c, m in COLS.items()} | {c: int(pa[m].sum()) for c, m in ANS.items()}
    emit(f"{name:46s} " + " ".join(f"{p[m].sum():>10d}" for m in COLS.values()) + " | " + " ".join(f"{pa[m].sum():>9d}" for m in ANS.values()) + star)
P2, P3 = [l for l in FREE if l.split("@")[1] in ("27", "28") and "c0" not in l], [l for l in FREE if l.endswith("@41")]
rd = lambda l: l.split("@")[0]
FILLS = {"the entry": cur, "U: without gen 12, 24, 36": U,
         "U + v11m's readers (e87p2 27, 28; e87v 41)": U + ["rsg-e87p2-r16@27", "rsg-e87p2-r16@28", "rsg-e87v-r16@41"],
         "U + arm A's (e96-wp 27, 28; e96-wn 41)": U + ["e96-wp-r16@27", "e96-wp-r16@28", "e96-wn-r16@41"],
         "U + arm D's (e102d-p 27, 28; e102d-n 41)": U + ["e102d-p-r16@27", "e102d-p-r16@28", "e102d-n-r16@41"],
         "U + e87p2 27, e102d-p 28, e102d-n 41": U + ["rsg-e87p2-r16@27", "e102d-p-r16@28", "e102d-n-r16@41"],
         "U + e87p2 27, e102d-p 28, e87v 41": U + ["rsg-e87p2-r16@27", "e102d-p-r16@28", "rsg-e87v-r16@41"],
         "U + fwp 27, 28; e96-w 41 (same readers)": U + ["fwp-r16@27", "fwp-r16@28", "e96-w-r16@41"],
         "U + arm C's (e102c-p 27, 28; e102c-n 41) *": U + ["e102c-p-r16@27", "e102c-p-r16@28", "e102c-n-r16@41"],
         "U + e102e-p 27, 28; e102c-w 41 *": U + ["e102e-p-r16@27", "e102e-p-r16@28", "e102c-w-r16@41"],
         "e102ce's readers, the entry's slots *": [*GEN, "e102e-p-r16@26", "e102e-p-r16@29", "e102c-w-r16@37", "e102c-w-r16@38", "e102c-n-r16@39", "e102c-n-r16@40"]}
emit(f"\n{bold}T6. The free slots filled (questions passed; * = a reader that trained on E93, so only 'e93 sel' is held out for it){endc}")
emit(f"{'lineup':46s} " + " ".join(f"{c:>10s}" for c in COLS) + " | " + " ".join(f"{c:>9s}" for c in ANS))
emit(f"{gray}{'n':46s} " + " ".join(f"{m.sum():>10d}" for m in COLS.values()) + " | " + " ".join(f"{m.sum():>9d}" for m in ANS.values()) + endc)
tables["fills"] = {}
for name, lines in FILLS.items(): line(name, lines)

# every fill of the three slots from readers that never trained on E93, chosen on half the families and scored on the other half
TRIPLES = [[a, b, c] for a in P2 if a.endswith("@27") and heldout_ok(a) for b in P2 if b.endswith("@28") and heldout_ok(b) for c in P3 if heldout_ok(c)]
PT = np.stack([passed(U + tr) for tr in TRIPLES])  # [triple, question]
PA = np.stack([passed(U + tr, "ans") for tr in TRIPLES])
fr = lambda P, fams, a=False: np.mean([P[..., FM[f] & ((ansopt >= 0) if a else True)].mean(-1) for f in fams if (FM[f] & ((ansopt >= 0) if a else True)).sum() >= 10], 0)
pc, pu = passed(cur), passed(U)
pca = passed(cur, "ans")
best = int(np.argmax(fr(PT, FAMS)))
emit(f"\n{len(TRIPLES)} fills of 27, 28, 41 from readers that never trained on E93; mean pass rate over {len(FAMS)} families: the entry {fr(pc, FAMS):.3f}, U {fr(pu, FAMS):.3f}, fills {fr(PT, FAMS).min():.3f} to {fr(PT, FAMS).max():.3f} (median {np.median(fr(PT, FAMS)):.3f}); best in-sample {TRIPLES[best]}")
emit(f"with the answer among the options: the entry {fr(pca, FAMS, True):.3f}, fills {fr(PA, FAMS, True).min():.3f} to {fr(PA, FAMS, True).max():.3f} (median {np.median(fr(PA, FAMS, True)):.3f})")
cf, picks = [], Counter()
for k in range(200):
    half = set(rng.choice(FAMS, len(FAMS) // 2, replace=False))
    rest = [f for f in FAMS if f not in half]
    i = int(np.argmax(fr(PT, sorted(half))))
    picks.update(TRIPLES[i])
    cf.append((fr(PT[i], rest) - fr(pc, rest), fr(PA[i], rest, True) - fr(pca, rest, True), np.median(fr(PT, rest)) - fr(pc, rest)))
cf = np.array(cf)
q = lambda x: f"{x.mean():+.3f} ({np.percentile(x, 2.5):+.3f} to {np.percentile(x, 97.5):+.3f})"
emit(f"cross-fit over 200 splits of the families (fill chosen on half, scored on the other half), difference to the entry in mean family pass rate: orig {q(cf[:, 0])}, ans {q(cf[:, 1])}; the median fill, no choosing: orig {q(cf[:, 2])}")
emit("lines chosen most often: " + ", ".join(f"{l} {n}" for l, n in picks.most_common(12)))
tables["fill_search"] = {"n": len(TRIPLES), "best_in_sample": TRIPLES[best], "crossfit": {"orig": q(cf[:, 0]), "ans": q(cf[:, 1]), "median_fill": q(cf[:, 2])}, "picks": dict(picks)}

#%% T7: per family, the entry's lines and the candidate fill lines: gold-vote rate (wrong-vote rate where it is 0.10 or more)
SHOW = [*GEN, *NOW, "rsg-e87p2-r16@27", "e102d-p-r16@28", "e102d-n-r16@41", "rsg-e87v-r16@41"]
emit(f"\n{bold}T7. Per family: gold-vote rate of each line of the entry and of four candidate fill lines; (w) marks a wrong-vote rate of 0.10 or more{endc}")
emit(f"{'family':14s} {'n':>4s} " + " ".join(f"{l.replace('-r16', '').replace('rsg-', '')[:9]:>9s}" for l in SHOW))
tables["family_lines"] = {}
for f in FAMS:
    m = FM[f]
    cells, row = [], {}
    for l in SHOW:
        v = M["orig"][IX[l]][m]
        ok = v > -2
        if ok.sum() < 10: cells.append(f"{'':>9s}"); continue
        g, w = float((v[ok] == gold[m][ok]).mean()), float(((v[ok] >= 0) & (v[ok] != gold[m][ok])).mean())
        row[l] = (g, w)
        cells.append(f"{g:6.2f}{'(w)' if w >= 0.10 else '   '}")
    tables["family_lines"][f] = row
    emit(f"{f:14s} {m.sum():4d} " + " ".join(cells))

#%% T8: the stored-state lines under gpt-6-luna. Runs of this lineup that gpt-6-luna has judged keep each line's vote: E102's judged families (box readers in v11m's NDIF readouts) and
# E104's NDIF runs of the entry with its sum route off (own options, and the final answer among them). A recount on a subset approximates judging the subset (E88's caveat).
def luna(runs: list, drop: set) -> tuple:
    rows = [r for d in runs for r in map(json.loads, open(f"{d}/results.jsonl")) if r["status"] == "judged"]
    def ok(r):
        c = Counter(o for v, o in r["layer_votes"].items() if int(v) not in drop)
        return c[r["correct_option"]] > max([n for o, n in c.items() if o != r["correct_option"]], default=0)
    assert all(ok(r) == bool(r["pass"]) for r in rows) or drop
    return sum(map(ok, rows)), len(rows)
SETS8 = {"E102's judged families (box readers in v11m's NDIF readouts)": sorted(glob.glob("runs/e96_sub/gpt-6-luna/*_A+FWp")),
         "E104 sums, own options (NDIF)": [f"runs/e104_{x}_nogate" for x in ("sums", "eq", "renders")],
         "E104 sums, the answer among the options (NDIF)": [f"runs/e104_ans/{x}_off" for x in ("sums", "eq", "renders")]}
emit(f"\n{bold}T8. gpt-6-luna's stored votes recounted: the lineup / without gen 12, 24, 36 / without gen 44 / restart lines only{endc}")
tables["luna"] = {}
for name, runs in SETS8.items():
    luna(runs, set())
    r = [luna(runs, d) for d in (set(), {12, 24, 36}, {44}, {12, 24, 36, 44})]
    tables["luna"][name] = [x[0] for x in r] + [r[0][1]]
    emit(f"{name:62s} n {r[0][1]:5d}   " + " / ".join(f"{x[0]:5d}" for x in r))

json.dump(tables, open(f"{OUT}/tables.json", "w"), indent=1)
open(f"{OUT}/report.txt", "w").write("\n".join(report) + "\n")
