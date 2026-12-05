#%% E110: lineups of the rebuilt restart readers on held-out rows, from the boxes' stored top 10 tokens (eekay/looplens-acts e110/box, downloaded to runs/e110_dl/e110/box; E108's files
# in runs/e108_dl/e108/box for the entry's lines and the 21-unit reader on the rows that data/e107_tr.jsonl has). A line is a reader at one of its visits. Its vote on a row is the option of
# its first top-10 token that is one of an option's tokens; a lineup passes a row if the gold has more votes than any other option (e108_lineups.py's rules). A group's rate is the mean over
# its kinds of the kind's rate, on the rows that every lineup of the table has a readout for.
#   python e110_lineups.py    -> runs/e110/tables.json and printed tables; lineups whose files are not there yet are left out
import glob

from mechtools import *

from utils import tok, U, scoring

D, D8 = "runs/e110_dl/e110/box", "runs/e108_dl/e108/box"
T = json.load(open("data/e110v_targets.json"))
dec = tok.batch_decode([[i] for i in range(len(U))])
by_norm = defaultdict(set)
for piece in dec: by_norm[scoring._norm(piece)].add(piece)
A9, B9 = [26, 28, 37, 39, 41], [27, 29, 38, 40]
LINEUPS = {"board 6": [("entry", v) for v in (26, 29, 37, 38, 39, 40)], "e105fill 9": [("entry", v) for v in sorted(A9 + B9)], "21 units, 5": [("e108-F-s0-r16", v) for v in (11, 17, 26, 32, 38)],
           "val, 5": [("e110v-a-r16", v) for v in A9], "val b, 4": [("e110v-b-r16", v) for v in B9], "board 4": [("entry", v) for v in (29, 38, 39, 40)], "val, 9": [("e110v-a-r16", v) for v in A9] + [("e110v-b-r16", v) for v in B9],
           "final, 9": [("e110f-a-r16", v) for v in A9] + [("e110f-b-r16", v) for v in B9], "no edit": [("model", 26)]}
OLD = [("entry", 37), ("entry", 38)]  # the board entry's lines at 37 and 38 (rsw: v10's reader after couplets), the two lines that name a word the prompt says to keep in mind
LINEUPS["board 6 + 3"] = LINEUPS["board 6"] + [("e110f-b-r16", 27), ("e110f-a-r16", 28), ("e110f-a-r16", 41)]  # the board entry's six restart lines, and the final reader in the three other slots
LINEUPS |= {"val 7 + rsw": OLD + [k for k in LINEUPS["val, 9"] if k[1] not in (37, 38)], "final 7 + rsw": OLD + [k for k in LINEUPS["final, 9"] if k[1] not in (37, 38)]}
E92 = ["alphafirst", "color", "heavier", "opposite", "place", "riddle", "seqnum", "unscramble", "animal", "count", "numfact", "pass", "pronoun", "row", "sport"]
E92T, G = ["emoji", "taller", "convert", "rhyme", "speaker", "food", "weather"], ["g-topic", "g-user", "g-emo", "g-lang", "g-art", "g-mlt"]
CORE = {"sums": ["a2", "a2c", "wp", "chain"], "two-hop": ["hop"], "one-step": ["one", "typo", "multi"], "context": ["ctx"], "planned words": ["plan", "dplan"], "couplets": ["poem"], "E92's 15": E92, "END rows": ["end"]}
NEW = {k: [k] for k in ("belief", "ctxhop", "deduce", "syntax", "moral", "factfix", "xlate")}
x = lambda ks: [f"x-{k}" for k in ks]
GROUPS = {"v": {"stanza (held out)": ["x-stanza"], "outcome (held out)": ["x-outcome"], "E84's families": x(G), "g-held": ["x-g-held"], "E92's test kinds": x(E92T), "transl, scene": ["x-transl", "x-scene"],
                "rhymes": ["x-g-poem", "x-poem"], "pattern": ["x-pattern"]} | NEW | CORE,
          "f": CORE | NEW | {"stanza": ["stanza"], "outcome": ["outcome"], "E84's families": G, "E92's test kinds": E92T, "transl, scene": ["transl", "scene"], "g-poem": ["g-poem"], "pattern": ["pattern"],
                             "g-held (untrained)": ["x-g-held"], "bank poems (untrained)": ["x-poem"]}}

tokens = defaultdict(dict)  # reader -> {row id: {visit: top 10}}
for f in glob.glob(f"{D8}/e55sel_*_tokens.json") + glob.glob(f"{D}/*_tokens.json"):
    reader = os.path.basename(f).removesuffix("_tokens.json").split("_", 1)[1]
    if any(reader == r for keys in LINEUPS.values() for r, _ in keys): tokens[reader] |= json.load(open(f))
print("readers with readouts:", {r: len(d) for r, d in tokens.items()})

def vote(top: list, options: list) -> int:
    return next((j for w in top for j, o in enumerate(options) if w in o), -1)

def passed(keys: list, q: dict, options: list, gold: int) -> bool:
    votes = Counter(v for r, visit in keys if (v := vote(tokens[r][q["id"]][str(visit)], options)) >= 0)
    return votes[gold] > max((n for o, n in votes.items() if o != gold), default=0)

def table(title: str, rows: list, groups: dict, names: list, hard=False) -> dict:
    """Pass rate per group and lineup on the rows that every one of the lineups has."""
    names = [n for n in names if all(r in tokens for r, _ in LINEUPS[n])]
    rows = [q for q in rows if all(q["id"] in tokens[r] for n in names for r, _ in LINEUPS[n]) and (not hard or "hard_options" in q)]
    print(f"\n{bold}{title}{endc}\n{'':24s}{'rows':>6s}" + "".join(f"{n:>14s}" for n in names))
    out = {}
    for g, kinds in groups.items():
        per = defaultdict(lambda: defaultdict(list))
        for q in rows:
            if q["e55kind"] not in kinds: continue
            options = [by_norm[scoring._norm(o)] for o in q["hard_options"]] if hard else [{dec[j] for j in o} for o in T[q["id"]]["options"]]
            gold = 0 if hard else T[q["id"]]["gold_index"]
            for n in names: per[n][q["e55kind"]].append(passed(LINEUPS[n], q, options, gold))
        if not per: continue
        out[g] = {n: float(np.mean([np.mean(v) for v in per[n].values()])) for n in names} | {"rows": sum(len(v) for v in per[names[0]].values())}
        print(f"{g:24s}{out[g]['rows']:6d}" + "".join(f"{out[g][n]:14.2f}" for n in names))
    return out

load = lambda p: [q for q in map(json.loads, open(p)) if q["split"] == "sel"]
V, F = load("data/e110v_tr.jsonl"), load("data/e110f_tr.jsonl")
out = {"unseen": table("Kinds the validation reader never trained on, then the kinds it trained on (held-out rows): lineup pass rate", V, GROUPS["v"], ["no edit", "board 4", "board 6", "e105fill 9", "21 units, 5", "val b, 4", "val, 5", "val, 9", "val 7 + rsw"]),
       "final": table("The final reader, which trains on every kind but g-held and the bank's poems (held-out rows): lineup pass rate", F, GROUPS["f"], ["board 6", "e105fill 9", "21 units, 5", "val, 9", "final, 9", "final 7 + rsw", "board 6 + 3"]),
       "hard": table("xlate and stanza with the other words of the sentence or the other line ends as options", V, {"stanza (held out)": ["x-stanza"], "xlate": ["xlate"]}, ["board 4", "board 6", "e105fill 9", "21 units, 5", "val b, 4", "val, 5", "val, 9"], hard=True)}
json.dump(out, open("runs/e110/tables.json", "w"), indent=1)
