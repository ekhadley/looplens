#%% E89: how v11m fails on a family, from its NDIF run judged with gpt-6-luna (runs/<run>/results.jsonl, out/readouts.jsonl).
#   python e89_fails.py <run> <family> [examples]
# Prints the kinds of outcome (passed; gold named but tied or outvoted; only wrong options named; no option named), each line's share of votes for the gold, a wrong option
# and nothing, and for failing questions the top 5 tokens of every line.
import sys
from collections import Counter

from mechtools import *

RUN, FAM, N = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 8
rows = {q["id"]: q for q in map(json.loads, open(f"runs/{RUN}/rows.jsonl")) if q["family"] == FAM}
res = {r["id"]: r for r in map(json.loads, open(f"runs/{RUN}/results.jsonl")) if r["id"] in rows}
reads = {s["id"]: s["readouts"] for s in map(json.loads, open(f"runs/{RUN}/out/readouts.jsonl")) if s["id"] in rows}

def outcome(r: dict) -> str:
    v, g = r.get("votes") or {}, r["correct_option"]
    return "passed" if r["pass"] else "gold named, tied or outvoted" if v.get(g) else "only wrong options named" if v else "no option named"

kinds = Counter(outcome(r) for r in res.values())
print(f"{bold}{RUN} {FAM}: {len(res)} questions{endc}  " + ", ".join(f"{k} {n}" for k, n in kinds.most_common()))
lines = {}
for i, r in res.items():
    for x in reads[i]:
        v = (r.get("layer_votes") or {}).get(str(x["layer"]))
        lines.setdefault((len(reads[i]), x["layer"]), Counter())["gold" if v == r["correct_option"] else "wrong" if v else "none"] += 1
for (route, layer), c in sorted(lines.items()):
    n = sum(c.values())
    print(f"  route of {route:2d} lines, line {layer:2d}: gold {c['gold'] / n:.2f}  wrong {c['wrong'] / n:.2f}  none {c['none'] / n:.2f}  (n {n})")
for i in [i for i, r in res.items() if not r["pass"]][:N]:
    q, r = rows[i], res[i]
    print(f"\n{cyan}{i}{endc} gold {q['intermediate']!r} options {q['options']} votes {r.get('votes')}" + (f" reply {q['reply']!r}" if "reply" in q else ""))
    print(f"  ...{q['prompt'][-160:]!r}")
    for x in reads[i]: print(f"  {x['layer']:2d} {x['tokens'][:6]}")
