#%% E108: lines and lineups of restart readers on the held-out rows of data/e107_tr.jsonl, from the box's stored top 10 (runs/e108_dl/e108/box/e55sel_<reader>_tokens.json, downloaded from
# eekay/looplens-acts e108/box). A line is a reader at one of its visits. Its vote on a row is the option of its first top-10 token that is one of an option's tokens (data/e107_targets.json),
# the box trainer's proxy; a lineup passes a row if the gold has more votes than any other option. Rates are means over the kinds of a group of each kind's rate over all its held-out rows.
#   python e108_lineups.py    -> runs/e108/tables.json and printed tables; readers whose file is not there yet are left out
import itertools

from transformers import AutoTokenizer

from mechtools import *

D = "runs/e108_dl/e108/box"
rows = [q for q in map(json.loads, open("data/e107_tr.jsonl")) if q["split"] == "sel"]
T = json.load(open("data/e107_targets.json"))
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
dec = tok.batch_decode([[i] for i in range(len(tok))])
ids, kind, gold = [q["id"] for q in rows], np.array([q["e55kind"] for q in rows]), np.array([T[q["id"]]["gold_index"] for q in rows])
opts = [[{dec[j] for j in o} for o in T[i]["options"]] for i in ids]
NOPT = max(len(o) for o in opts)

E92A, E92B = ["alphafirst", "color", "heavier", "opposite", "place", "riddle", "seqnum", "unscramble"], ["animal", "count", "numfact", "pass", "pronoun", "row", "sport"]
LEFT = {"A": {"planned": ["plan", "dplan", "poem"], "ctx": ["ctx"], "E92a": E92A}, "B": {"sums": ["a2", "a2c", "wp", "chain"], "hop": ["hop"], "E92b": E92B}}  # split -> the groups it leaves out
XK = {"x-E92": [f"x-{k}" for k in ("emoji", "taller", "convert", "rhyme", "speaker", "food", "weather")], "x-rhymes": ["x-g-poem", "x-poem"], "x-pattern": ["x-pattern"], "x-transl,scene": ["x-transl", "x-scene"]}
ONE = {"one-step": ["one", "typo", "multi"]}
ALLK = {k: v for s in "AB" for k, v in LEFT[s].items()} | ONE | XK
groups = lambda s: LEFT[s] | {f"{k} (trained)": v for k, v in LEFT["B" if s == "A" else "A"].items()} | ONE | XK  # a split's left-out groups first, then the groups it trains on and the kinds no run trains on
RUNS = {"v1": [6, 11], "v2": [14, 17, 18], "v3": [20, 23, 26, 29], "v4": [32, 35, 38, 41, 42, 44], "r1": [29, 38], "r2": [17]}
V5 = [11, 17, 26, 32, 38]

L = {}  # (reader, visit) -> [rows] the option voted for, -1 if none
def load(name: str) -> bool:
    f = f"{D}/e55sel_{name}_tokens.json"
    if not os.path.exists(f): return False
    d = json.load(open(f))
    for v in d[ids[0]]: L[name, int(v)] = np.array([next((j for w in d[i][v] for j, o in enumerate(opts[k]) if w in o), -1) for k, i in enumerate(ids)])
    return True
have = [n for n in [f"e107-{s}-{run}-r{r}" for s in "AB" for run in RUNS for r in ((0, 1, 4) if run[0] == "r" else (16,))] + [f"e108-{s}-{a}-r16" for s in "AB" for a in ("lam0", "cap300", "all", "seed1", "seed2", "seq2")]
        + ["e108-F-s0-r16", "e108-F-s1-r16", "entry", "model"] if load(n)]
print(f"{len(rows)} held-out rows; readers read: {have}")
base = lambda s, v, r=16: (f"e107-{s}-{next(run for run, vs in RUNS.items() if v in vs and (run[0] == 'r') == (r != 16))}-r{r}", v)  # E107's reader of a split at a visit and rank

def macro(x: np.ndarray, kinds: list) -> float:
    return float(np.mean([x[kind == k].mean() for k in kinds]))
def line(key: tuple, kinds: list) -> tuple:
    """A line's gold-vote and wrong-vote rates on a group."""
    v = L[key]
    return macro(v == gold, kinds), macro((v >= 0) & (v != gold), kinds)
def passed(keys: list) -> np.ndarray:
    """[rows] whether the lineup of these lines passes: the gold has more votes than any other option."""
    c = np.zeros((len(rows), NOPT + 1))
    for key in keys: np.add.at(c, (np.arange(len(rows)), L[key]), 1)  # a silent line's vote lands in the last column, which is dropped
    c = c[:, :NOPT]
    g = c[np.arange(len(rows)), gold]
    c[np.arange(len(rows)), gold] = -1
    return g > c.max(1)
def table(title: str, cols: dict, gs: dict, f) -> dict:
    """cols {name: x}, gs {group: kinds}: prints f(x, kinds) per group and column."""
    print(f"\n{bold}{title}{endc}\n{'':26s}" + " ".join(f"{n:>11s}" for n in cols))
    out = {}
    for g, ks in gs.items():
        out[g] = {n: f(x, ks) for n, x in cols.items()}
        print(f"{g:26s}" + " ".join(f"{out[g][n]:>11s}" if isinstance(out[g][n], str) else f"{out[g][n]:11.2f}" for n in cols))
    return out
out = {}

#%% 1. each rank-16 line of E107: gold votes / wrong votes
for s in "AB":
    cols = {str(v): base(s, v) for vs in list(RUNS.values())[:4] for v in vs if base(s, v) in L}
    if cols: out[f"lines {s}"] = table(f"Split {s}, rank 16, each line by edit visit: gold-vote / wrong-vote rate (the rest are silent). The first groups are the ones this split leaves out", cols, groups(s), lambda key, ks: "{:.2f}/{:.2f}".format(*line(key, ks)))

#%% 2. lineups of E107's rank-16 lines
SETS = {"26,29,38,41": [26, 29, 38, 41], "26,29,32,35": [26, 29, 32, 35], "11,17,26,29": [11, 17, 26, 29], "6,11,14,17": [6, 11, 14, 17], "11,17,32,35": [11, 17, 32, 35], "V5": V5, "11 at 6-35": [6, 11, 14, 17, 18, 20, 23, 26, 29, 32, 35],
        "all 15": [6, 11, 14, 17, 18, 20, 23, 26, 29, 32, 35, 38, 41, 42, 44]}
for s in "AB":
    cols = {n: [base(s, v) for v in vs] for n, vs in SETS.items() if all(base(s, v) in L for v in vs)}
    if cols:
        out[f"lineups {s}"] = table(f"Split {s}, lineups of rank-16 lines at these visits: pass rate", cols, groups(s), lambda keys, ks: macro(passed(keys), ks))
        out[f"any {s}"] = table(f"Split {s}: share of rows on which at least one line of the lineup votes for the gold", cols, groups(s), lambda keys, ks: macro(np.any([L[k] == gold for k in keys], 0), ks))

#%% 3. how alike two lines are on the left-out rows: the correlation of "votes for the gold" between lines, by the passes of their visits
band = lambda v: "pass 1" if v < 18 else "pass 2" if v < 30 else "pass 3" if v < 42 else "coda"
for s in "AB":
    keys = [base(s, v) for v in SETS["all 15"] if base(s, v) in L]
    m = np.isin(kind, [k for ks in LEFT[s].values() for k in ks])
    pairs = defaultdict(list)
    for a, b in itertools.combinations(keys, 2):
        pairs[" x ".join(sorted({band(a[1]), band(b[1])}))].append(np.corrcoef(L[a][m] == gold[m], L[b][m] == gold[m])[0, 1])
    for seed in ("seed1", "seed2"):  # the same visit, another seed
        for v in V5:
            if (f"e108-{s}-{seed}-r16", v) in L and base(s, v) in L: pairs["same visit, other seed"].append(np.corrcoef(L[f"e108-{s}-{seed}-r16", v][m] == gold[m], L[base(s, v)][m] == gold[m])[0, 1])
    out[f"alike {s}"] = {k: float(np.mean(v)) for k, v in pairs.items()}
    print(f"\n{bold}Split {s}: mean correlation between two lines of 'votes for the gold' on the left-out rows{endc}\n" + ", ".join(f"{k}: {np.mean(v):.2f} ({len(v)} pairs)" for k, v in sorted(pairs.items())))

#%% 4. lines added one at a time, earliest visit first and latest first: the pass rate on the left-out groups by the number of lines
for s in "AB":
    keys = [base(s, v) for v in SETS["11 at 6-35"] if base(s, v) in L]
    if len(keys) == 11:
        ks = [k for g in LEFT[s].values() for k in g]
        out[f"count {s}"] = {name: [macro(passed(order[:n]), ks) for n in range(1, 12)] for name, order in (("earliest first", keys), ("latest first", keys[::-1]), ("spread", [keys[i] for i in (5, 0, 10, 2, 8, 3, 7, 1, 9, 4, 6)]))}
        print(f"\n{bold}Split {s}, left-out kinds: pass rate of the first n lines at visits 6 to 35{endc}\n" + "\n".join(f"{name:15s}" + " ".join(f"{x:.2f}" for x in xs) for name, xs in out[f"count {s}"].items()))

#%% 5. rank: the lineup of three lines at 17, 29 and 38
for s in "AB":
    cols = {f"rank {r}": [base(s, v, r) for v in (17, 29, 38)] for r in (0, 1, 4, 16) if all(base(s, v, r) in L for v in (17, 29, 38))}
    if cols: out[f"rank {s}"] = table(f"Split {s}: pass rate of the three lines at 17, 29 and 38, by rank", cols, groups(s), lambda keys, ks: macro(passed(keys), ks))

#%% 6. the recipe arms at visits 11, 17, 26, 32, 38: mean line (gold / wrong) and the five-line lineup
for s in "AB":
    arms = {"base": [base(s, v) for v in V5]} | {a: [(f"e108-{s}-{a}-r16", v) for v in V5] for a in ("seed1", "seed2", "lam0", "cap300", "all", "seq2")}
    cols = {a: keys for a, keys in arms.items() if all(k in L for k in keys)}
    if len(cols) > 1:
        out[f"arm lines {s}"] = table(f"Split {s}, recipe arms: mean over the five lines of gold-vote / wrong-vote rate", cols, groups(s), lambda keys, ks: "{:.2f}/{:.2f}".format(*np.mean([line(k, ks) for k in keys], 0)))
        out[f"arm lineups {s}"] = table(f"Split {s}, recipe arms: pass rate of the five-line lineup", cols, groups(s), lambda keys, ks: macro(passed(keys), ks))
        seeds = [a for a in ("base", "seed1", "seed2") if a in cols]
        if len(seeds) == 3:
            mix = {"base, 5 lines": cols["base"], "3 seeds, 15 lines": [k for a in seeds for k in cols[a]], "one visit per seed, 5 lines": [cols[seeds[i % 3]][i] for i in range(5)]}
            out[f"seeds {s}"] = table(f"Split {s}: lines of three seeds together", mix, groups(s), lambda keys, ks: macro(passed(keys), ks))

#%% 7. readers with no kind left out, beside the entry's nine restart lines (which trained on these kinds in chains of warm starts): every kind
cols = {n: keys for n, keys in {"entry, 9 lines": [("entry", v) for v in (26, 27, 28, 29, 37, 38, 39, 40, 41)], "full s0, 5": [("e108-F-s0-r16", v) for v in V5], "full s1, 5": [("e108-F-s1-r16", v) for v in V5],
                                "full s0+s1, 10": [(f"e108-F-s{i}-r16", v) for i in (0, 1) for v in V5], "no edit": [("model", 26)]}.items() if all(k in L for k in keys)}
if cols:
    out["full lineups"] = table("Readers with no kind left out and the entry's lines: lineup pass rate", cols, ALLK, lambda keys, ks: macro(passed(keys), ks))
    out["full lines"] = table("The same: mean over the lines of gold-vote / wrong-vote rate", cols, ALLK, lambda keys, ks: "{:.2f}/{:.2f}".format(*np.mean([line(k, ks) for k in keys], 0)))
os.makedirs("runs/e108", exist_ok=True)
json.dump(out, open("runs/e108/tables.json", "w"), indent=1)
