#%% E103: the third part of e102_table.py alone (held-out plan kinds, the plurality of the six restart lines, luna table), for lineups with no full-suite json.
#   python scratch/e102_heldout.py <lineup>[,<lineup> ...] -> runs/e103/heldout.md
import glob
import sys
from mechtools import *
from utils import TableJudge
from e102_lineups import LINEUPS, vote
from collections import Counter

NAMES = sys.argv[1].split(",")
out = []
def emit(s=""):
    print(s); out.append(s)

judge = TableJudge()
emit("### Held-out plan kinds: the six restart lines' plurality, luna table\n")
emit("| kind | " + " | ".join(NAMES) + " |"); emit("|---" * (len(NAMES) + 1) + "|")
SLOT = {"rsp": (26, 29), "rsg": (37, 38), "rsn": (39, 40)}
BASE = {"rsp": "rsg-e87p2-r16", "rsg": "rsg-r16", "rsn": "rsg-e87v-r16"}
for s, kinds in (("e96s_e93sel", ("contrast", "endjob")), ("e98", ("transl", "pattern", "scene"))):
    qs = {q["id"]: q for q in map(json.loads, open(f"data/{s}.jsonl")) if q["groups"]["kind"] in kinds}
    row = {k: [] for k in kinds}
    for n in NAMES:
        L = BASE | LINEUPS.get(n, {})
        reads = {}
        for slot, rd in L.items():
            f = glob.glob(f"runs/e96/box/*/{s}_{rd}_c0_tokens.json")
            assert len(f) == 1, (s, rd, f)
            reads[slot] = json.load(open(f[0]))
        for k in kinds:
            ids = [i for i, q in qs.items() if q["groups"]["kind"] == k]
            ok = 0
            for i in ids:
                q = qs[i]
                c = Counter(x for slot, vs in SLOT.items() for v in vs if (x := vote(reads[slot][i][str(v)], q["options"], judge.names)) >= 0)
                g = q["options"].index(q["intermediate"])
                ok += c[g] > max((m for o, m in c.items() if o != g), default=0)
            row[k].append(f"{ok / len(ids):.2f}")
    for k in kinds: emit(f"| {s.replace('e96s_', '')} {k} ({sum(q['groups']['kind'] == k for q in qs.values())}) | " + " | ".join(row[k]) + " |")
os.makedirs("runs/e103", exist_ok=True)
open("runs/e103/heldout.md", "w").write("\n".join(out) + "\n")
