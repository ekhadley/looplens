#%% E92: the restart arm on the held-out kinds, scored as e92_train.py scores the stored-state arms, and lineups that mix the two kinds of line. No GPU.
#   python e92_score.py      reads runs/e92/restart/e92test_<reader>_tokens.json (e92_box_restart.py read) and runs/e92/arms/<arm>.pt -> prints the tables, runs/e92/score.json
# A line votes for the option that the first of its top 10 tokens names (the leaderboard's string match: the token and the option are equal after scoring._norm); a question
# passes when the gold has strictly the most votes. Readers: e92rs-r16 (trained on E92's 15 training kinds), v11rsg (v11m's rsg, v10's reader), model (no edit).
import sys
from collections import defaultdict

import torch as t

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval.scoring import _norm

VISITS = [24, 30, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46]  # e92_train.py's

rows = {q["id"]: q for q in map(json.loads, open("data/e92.jsonl")) if q["split"] == "test"}
order = [q["id"] for q in map(json.loads, open("data/e92.jsonl"))]
test_idx = {i: k for k, i in enumerate(order) if i in rows}

def vote(tokens, options):
    opts = [_norm(o) for o in options]
    for tk in tokens:
        if _norm(tk) in opts: return opts.index(_norm(tk))
    return -1

lines = {}  # (reader, visit) -> {id: vote}
for r in ["e92rs-r16", "v11rsg", "model"]:
    tk = json.load(open(f"runs/e92/restart/e92test_{r}_tokens.json"))
    for i, by_v in tk.items():
        for v, top in by_v.items():
            lines.setdefault((r, int(v)), {})[i] = vote(top, rows[i]["options"])
for arm in ["gen", "one15-0", "logit"]:
    votes = t.load(f"runs/e92/arms/{arm}.pt")["votes"]
    for kv, v in enumerate(VISITS):
        lines[(arm, v)] = {i: int(votes[k, kv]) for i, k in test_idx.items()}

def passes(lineup):
    """{kind: pass rate} for a lineup [(reader, visit)]."""
    out = defaultdict(list)
    for i, q in rows.items():
        c = Counter(lines[l][i] for l in lineup if lines[l][i] >= 0)
        gi = q["options"].index(q["intermediate"])
        out[q["groups"]["kind"]].append(c[gi] > max([n for j, n in c.items() if j != gi], default=0))
    return {k: float(np.mean(v)) for k, v in sorted(out.items())}

LINEUPS = {
    "model 37-41 (no edit)": [("model", v) for v in range(37, 42)],
    "v11rsg 37-40": [("v11rsg", v) for v in range(37, 41)],
    "e92rs 37-40": [("e92rs-r16", v) for v in range(37, 41)],
    "v11rsg 37-40 + gen 44": [("v11rsg", v) for v in range(37, 41)] + [("gen", 44)],
    "e92rs 37-40 + gen 44": [("e92rs-r16", v) for v in range(37, 41)] + [("gen", 44)],
    "e92rs 37-40 + one15 44": [("e92rs-r16", v) for v in range(37, 41)] + [("one15-0", 44)],
    "e92rs 37-41 + one15 42-46": [("e92rs-r16", v) for v in range(37, 42)] + [("one15-0", v) for v in range(42, 47)],
    "gen 42-46": [("gen", v) for v in range(42, 47)],
    "one15 42-46": [("one15-0", v) for v in range(42, 47)],
}
per_line = {f"{r} {v}": float(np.mean([lines[(r, v)][i] == q["options"].index(q["intermediate"]) for i, q in rows.items()])) for r, v in lines if r in ("e92rs-r16", "v11rsg", "model")}
print("per-line gold rate over all held-out rows: " + ", ".join(f"{k} {x:.2f}" for k, x in sorted(per_line.items())))
kinds = sorted({q["groups"]["kind"] for q in rows.values()})
print(f"{'lineup':28s} {'mean':>6s} " + " ".join(f"{k:>8s}" for k in kinds))
out = {}
for name, lu in LINEUPS.items():
    p = passes(lu)
    out[name] = p
    print(f"{name:28s} {np.mean(list(p.values())):6.3f} " + " ".join(f"{p[k]:8.2f}" for k in kinds))
json.dump({"per_line": per_line, "lineups": out}, open("runs/e92/score.json", "w"), indent=1)
