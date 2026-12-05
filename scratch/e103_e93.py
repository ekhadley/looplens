#%% E103: the plurality of the six restart lines (rsp 26 29, rsg 37 38, rsn 39 40; luna table) on all 14 kinds of data/e93tr.jsonl, for v11m-box, v11m+FWp, A and A+FWp, from E100's box readouts and E103's (A's e96-wp, e96-wn).
#   PYTHONPATH=. python scratch/e103_e93.py -> runs/e103/e93_all.md
from collections import Counter

from mechtools import *

from utils import TableJudge
from e102_lineups import vote

LINEUPS = {"v11m-box": {"rsp": "rsg-e87p2-r16", "rsg": "rsg-r16", "rsn": "rsg-e87v-r16"}}
LINEUPS["v11m+FWp"] = LINEUPS["v11m-box"] | {"rsp": "fwp-r16"}
LINEUPS["A"] = {"rsp": "e96-wp-r16", "rsg": "e96-w-r16", "rsn": "e96-wn-r16"}
LINEUPS["A+FWp"] = LINEUPS["A"] | {"rsp": "fwp-r16"}
SLOT = {"rsp": (26, 29), "rsg": (37, 38), "rsn": (39, 40)}
STRONG = ("saying", "qa", "group", "sequence", "contrast", "riddle", "parallel")
judge = TableJudge()
qs = {q["id"]: q for q in map(json.loads, open("data/e93tr.jsonl"))}
def path(rd):
    f = [f for d in ("runs/e100/box", "runs/e103/box") if os.path.exists(f := f"{d}/e93tr_{rd}_c0_tokens.json")]
    assert len(f) == 1, (rd, f)
    return f[0]
reads = {rd: json.load(open(path(rd))) for rd in {r for L in LINEUPS.values() for r in L.values()}}
kinds = sorted({q["groups"]["kind"] for q in qs.values()}, key=lambda k: (k.startswith("end"), k not in STRONG, k))
out = ["| kind | " + " | ".join(LINEUPS) + " |", "|---" * (len(LINEUPS) + 1) + "|"]
tot = {n: [0, 0] for n in LINEUPS}
for k in kinds:
    ids = [i for i, q in qs.items() if q["groups"]["kind"] == k]
    cells = []
    for n, L in LINEUPS.items():
        ok = 0
        for i in ids:
            q = qs[i]
            c = Counter(x for slot, vs in SLOT.items() for v in vs if (x := vote(reads[L[slot]][i][str(v)], q["options"], judge.names)) >= 0)
            g = q["options"].index(q["intermediate"])
            ok += c[g] > max((m for o, m in c.items() if o != g), default=0)
        cells.append(f"{ok / len(ids):.2f} ({ok})")
        tot[n][0 if k in STRONG else 1] += ok
    out.append(f"| {k} ({len(ids)}) | " + " | ".join(cells) + " |")
out.append("| strong-plan kinds, questions passed | " + " | ".join(str(tot[n][0]) for n in LINEUPS) + " |")
out.append("| end-with-X kinds, questions passed | " + " | ".join(str(tot[n][1]) for n in LINEUPS) + " |")
print("\n".join(out))
os.makedirs("runs/e103", exist_ok=True)
open("runs/e103/e93_all.md", "w").write("\n".join(out) + "\n")
