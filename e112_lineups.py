#%% E112: lineups of the second-round restart readers, by e110_lineups.py's rules (imported: it prints E110's tables first), from the boxes' stored top 10 tokens
# (eekay/looplens-acts e112/box, downloaded to runs/e112_dl/e112/box). V (e112v-a, e112v-b) never trained on the families of data/frozen or on g-held; F (e112f-a, e112f-b) trains on them.
#   python e112_lineups.py    -> runs/e112/tables.json and printed tables; lineups whose files are not there yet are left out
import e110_lineups as L
from e110_lineups import *

for f in glob.glob("runs/e112_dl/e112/box/*_tokens.json"): L.tokens[os.path.basename(f).removesuffix("_tokens.json").split("_", 1)[1]] |= json.load(open(f))
L.T |= json.load(open("data/e112f_targets.json"))
B6, OLD, A9, B9 = L.LINEUPS["board 6"], L.OLD, L.A9, L.B9
nine = lambda x: [(f"{x}-a-r16", v) for v in A9] + [(f"{x}-b-r16", v) for v in B9]
L.LINEUPS |= {"e110k": L.LINEUPS["board 6 + 3"], "e110j": L.LINEUPS["final 7 + rsw"]}
for name, x in [("V", "e112v"), ("F", "e112f")]:
    L.LINEUPS |= {f"{name} 9": nine(x), f"{name} 7 + rsw": OLD + [k for k in nine(x) if k[1] not in (37, 38)], f"board 6 + {name} 3": B6 + [(f"{x}-b-r16", 27), (f"{x}-a-r16", 28), (f"{x}-a-r16", 41)]}
print("readers with readouts:", {r: len(d) for r, d in L.tokens.items()})

FZ = [q | {"e55kind": q["family"]} for q in map(json.loads, open("data/frozen/e84f.jsonl"))]
NEW7 = {k: [k] for k in ("yesno", "persona", "pragma", "mbelief", "listlast", "later", "pick")}
OLDK = L.GROUPS["f"] | {"stanza": ["stanza"], "outcome": ["outcome"]}
FAM = {k: [k] for k in ("g-role", "g-cat", "g-code")}
names = lambda x: ["no edit", "board 6", "e110k", "e110j", f"board 6 + {x} 3", f"{x} 7 + rsw", f"{x} 9"]
V, F = L.load("data/e112v_tr.jsonl"), L.load("data/e112f_tr.jsonl")
out = {"frozen": table("The families of data/frozen, all rows: no reader here trained on them", FZ, FAM | {"mcdm": ["mcdm"]}, names("V")),
       "new": table("The seven new kinds, held-out rows: V trained on them, the others did not", V, NEW7, names("V")),
       "old": table("E110's kinds, held-out rows", V, OLDK, names("V")),
       "final": table("The final reader, held-out rows of every kind", F, OLDK | NEW7 | FAM | {"g-held": ["g-held"], "mcdm (untrained)": ["x-mcdm"]}, ["board 6", "e110k", "e110j", "board 6 + F 3", "F 7 + rsw", "F 9"])}
json.dump(out, open("runs/e112/tables.json", "w"), indent=1)
