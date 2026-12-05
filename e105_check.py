#%% E105: NDIF runs of two entries on the same questions, started together, compared with the luna table: questions passed per group and family, with each set's own options and
# with the final answer among them, and each line's gold and wrong votes.
#   python e105_check.py <run> <run>     e.g. e105_check_e104afwp e105_check_e105fill (harness.py make and run) -> runs/e105/check.json
import sys
from collections import Counter

from mechtools import *

from utils import TableJudge
from e61_opts import with_answer
from e102_lineups import vote

judge = TableJudge()
A, B = sys.argv[1:3]
qs = {q["id"]: q for q in map(json.loads, open(f"runs/{A}/rows.jsonl"))}
reads = {r: {x["id"]: x["readouts"] for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl"))} for r in (A, B)}
assert all(set(reads[r]) == set(qs) for r in reads)

def passed(readouts: list, q: dict) -> bool:
    c = Counter(v for x in readouts if (v := vote(x["tokens"], q["options"], judge.names)) >= 0)
    g = q["options"].index(q["intermediate"])
    return c[g] > max((n for o, n in c.items() if o != g), default=0)

P = {r: {i: passed(reads[r][i], q) for i, q in qs.items()} for r in reads}
QA = {i: qa for i, q in qs.items() if (qa := with_answer(q))}
PA = {r: {i: passed(reads[r][i], qa) for i, qa in QA.items()} for r in reads}
out = {"unknown": {r: judge.unknown(qs, [{"id": i, "readouts": x} for i, x in reads[r].items()]) for r in reads}, "groups": {}, "families": {}}
print(f"{len(qs)} questions; luna has never judged " + ", ".join(f"{u:.1%} of {r}'s tokens" for r, u in out["unknown"].items()))
print(f"{bold}{'':22s} {'n':>4s} {A[-10:]:>10s} {B[-10:]:>10s} {'gained':>7s} {'lost':>5s}   | answer among the options: {'n':>4s} {A[-10:]:>10s} {B[-10:]:>10s}{endc}")
def row(name: str, ids: list, key: str):
    a, b = [P[A][i] for i in ids], [P[B][i] for i in ids]
    ia = [i for i in ids if i in QA]
    out[key][name] = {"n": len(ids), A: sum(a), B: sum(b), "n_ans": len(ia), f"{A} ans": sum(PA[A][i] for i in ia), f"{B} ans": sum(PA[B][i] for i in ia)}
    print(f"{name:22s} {len(ids):4d} {sum(a):10d} {sum(b):10d} {sum(y and not x for x, y in zip(a, b)):7d} {sum(x and not y for x, y in zip(a, b)):5d}   |" + (f"{'':27s}{len(ia):4d} {sum(PA[A][i] for i in ia):10d} {sum(PA[B][i] for i in ia):10d}" if ia else ""))
row("all", list(qs), "groups")
for g in dict.fromkeys(q["e106_group"] for q in qs.values()): row(g, [i for i, q in qs.items() if q["e106_group"] == g], "groups")
print()
for f in dict.fromkeys(q["family"] for q in qs.values()): row(f, [i for i, q in qs.items() if q["family"] == f], "families")

print(f"\n{bold}per line: gold-vote rate / wrong-vote rate over all questions the line was read on{endc}")
out["lines"] = {}
for r in reads:
    V = {}
    for i, q in qs.items():
        g = q["options"].index(q["intermediate"])
        for x in reads[r][i]: V.setdefault(x["layer"], []).append((v := vote(x["tokens"], q["options"], judge.names)) == g and 1 or (v >= 0 and -1 or 0))
    out["lines"][r] = {v: (float(np.mean(np.array(x) == 1)), float(np.mean(np.array(x) == -1)), len(x)) for v, x in sorted(V.items())}
    print(f"{r:24s} " + "  ".join(f"{v}: {a:.2f}/{b:.2f}" for v, (a, b, n) in out["lines"][r].items()))
os.makedirs("runs/e105", exist_ok=True)
json.dump(out, open("runs/e105/check.json", "w"), indent=1)
