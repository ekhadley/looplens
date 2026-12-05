#%% E115: lineups with the final recipe's readers at other edit visits (e115-a at 34 and 36, e115-b at 33 and 35, e115-c at 43 and 45, e115-d at 42 and 46; eekay/looplens-acts e115/box,
# downloaded to runs/e115_dl/e115/box), by e110_lineups.py's rules on the held-out rows of data/e112f_tr.jsonl (imported through e112_lineups.py, which prints E110's and E112's tables first).
# Every lineup is the board entry's six restart lines and three of the new lines.
#   python e115_lineups.py    -> runs/e115/tables.json; prints each lineup's passes over all rows and over the later-word kinds, best first, and a per-kind table of a few
import itertools

import e112_lineups as M
from e112_lineups import *

for f in glob.glob("runs/e115_dl/e115/box/*_tokens.json"): L.tokens[os.path.basename(f).removesuffix("_tokens.json").split("_", 1)[1]] |= json.load(open(f))
N = {33: "e115-b-r16", 34: "e115-a-r16", 35: "e115-b-r16", 36: "e115-a-r16", 42: "e115-d-r16", 43: "e115-c-r16", 45: "e115-c-r16", 46: "e115-d-r16"}
N = {v: r for v, r in N.items() if r in L.tokens}
L.LINEUPS |= {"e112k": L.LINEUPS["board 6 + F 3"]} | {"b6+" + ",".join(map(str, vs)): M.B6 + [(N[v], v) for v in vs] for vs in itertools.combinations(N, 3)}
names = ["board 6", "e110k", "e112k"] + [n for n in L.LINEUPS if n.startswith("b6+")]
LATER = ("plan", "dplan", "poem", "end", "stanza", "x-poem", "g-poem", "pick", "later", "listlast", "pattern", "xlate", "factfix")  # the gold is a word the model writes later
rows = [q for q in M.F if all(q["id"] in L.tokens[r] for n in names for r, _ in L.LINEUPS[n])]
ok = {n: np.array([L.passed(L.LINEUPS[n], q, [{L.dec[j] for j in o} for o in L.T[q["id"]]["options"]], L.T[q["id"]]["gold_index"]) for q in rows]) for n in names}
later = np.array([q["e55kind"] in LATER for q in rows])
print(f"\n{bold}{len(rows)} held-out rows, {later.sum()} of later-word kinds: passes, and against e112k rows gained / lost{endc}")
for n in sorted(names, key=lambda n: -ok[n].sum()): print(f"{n:16s} all {ok[n].sum():5d}  later-word {ok[n][later].sum():4d}  +{(ok[n] & ~ok['e112k']).sum():3d} / -{(~ok[n] & ok['e112k']).sum():3d}")
best = sorted([n for n in names if n.startswith("b6+")], key=lambda n: -ok[n].sum())
out = table("Per kind", M.F, M.OLDK | M.NEW7 | M.FAM | {"g-held": ["g-held"], "mcdm (untrained)": ["x-mcdm"]}, ["board 6", "e110k", "e112k", "b6+34,35,36"] + [n for n in best if n != "b6+34,35,36"][:4])
json.dump(out | {"passes": {n: int(ok[n].sum()) for n in names}, "rows": len(rows)}, open("runs/e115/tables.json", "w"), indent=1)
