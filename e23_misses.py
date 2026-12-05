#%% E23: which two-step arithmetic items mingly's lens (e23_mingly.py) and our a2x-L (visits 42-47) miss, per render, and both on the harder options of data/arith2h.jsonl.
#   python e23_misses.py
# Needs runs/lineups/arith2_mingly-v1_tokens.json (e23_mingly.py) and the e23_* runs it and e23_probe.py made. arith2h has arith2's ids and states, so it reuses their tokens.
import json
import shutil
from collections import Counter

from mechtools import *

from lineups import QS, lines, add_sup, score_lineup

add_sup("a2x-L")
MINGLY = lines("mingly-v1", [24, 34, 36, 42, 43, 44, 45, 46, 47])
A2 = lines("a2x-L", range(42, 48))
for src in ["mingly-v1", "a2x-L"]:
    if not os.path.exists(f"runs/lineups/arith2h_{src}_tokens.json"): shutil.copy(f"runs/lineups/arith2_{src}_tokens.json", f"runs/lineups/arith2h_{src}_tokens.json")

res = {}
for s in ["arith2", "arith2b", "arith2h"]:
    for name, L in [("mingly-v1", MINGLY), ("a2x-L_42-47", A2)]:
        res[s, name] = score_lineup(L, s, f"e23_{s}_{name}_luna-table")
        res[s, name, "votes"] = {r["id"]: r["votes"] for r in map(json.loads, open(f"runs/e23_{s}_{name}_luna-table/results.jsonl"))}

def digits(q): return f"{len(q['intermediate'])}-digit"
summary = {}
for s in ["arith2", "arith2b", "arith2h"]:
    for r in dict.fromkeys(q["render"] for q in QS[s].values()):
        ids = [i for i, q in QS[s].items() if q["render"] == r]
        m, a = res[s, "mingly-v1"], res[s, "a2x-L_42-47"]
        both, only_m, only_a = sum(m[i] and a[i] for i in ids), sum(m[i] and not a[i] for i in ids), sum(a[i] and not m[i] for i in ids)
        print(f"{s:7s} {r:6s} mingly {sum(m[i] for i in ids)}/402  a2 {sum(a[i] for i in ids)}/402  both pass {both}, only mingly {only_m}, only a2 {only_a}")
        for name, p in [("mingly", m), ("a2", a)]:
            miss = [i for i in ids if not p[i]]
            by_kind = Counter(QS[s][i]["groups"]["kind"] for i in miss)
            by_digits = Counter(digits(QS[s][i]) for i in miss)
            # what a miss votes for: no vote at all, the final answer, an operand, a near value (gold +-1, 2, 10), or another distractor
            def why(i):
                q, v = QS[s][i], res[s, "a2x-L_42-47" if name == "a2" else "mingly-v1", "votes"][i]
                if not v: return "no vote"
                top = max(v, key=v.get)
                if top == q["intermediate"]: return "gold tied"
                if top == q["answer"]: return "final answer"
                if abs(int(top) - int(q["intermediate"])) in (1, 2, 10): return "near value"
                return "other distractor"
            summary[f"{s}/{r}/{name}"] = {"passed": len(ids) - len(miss), "miss_kind": dict(by_kind), "miss_digits": dict(by_digits), "miss_why": dict(Counter(map(why, miss)))}
            if r in ("eq", "tight", "ceq", "eqn"):
                print(f"    {name:6s} misses by shape {dict(by_kind.most_common())}; by gold size {dict(by_digits)}; vote {dict(Counter(map(why, miss)))}")
print("gold sizes in the 402:", Counter(digits(q) for q in QS["arith2"].values() if q["render"] == "eq"))
json.dump(summary, open("runs/lineups/e23_misses.json", "w"), indent=1)
