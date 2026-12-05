#%% E22, scoring on Tav: the v2 entry on the two renders that space_c.py makes (data/e22_hop.jsonl, data/e22_hops.jsonl),
# from the box's last-token states in runs/sup/<set>_states.safetensors. space_c_calib.py scores calib.py's entries on them.
import sys

from mechtools import *

import lineups
from lineups import SETS, QS, GOLD, GROUPS, V2, add_sup, readouts, votes, passes, gate_groups, score_entry, lines
from utils import data
from space_c import RENDERS, ACTS

JUDGE = sys.argv[2] if len(sys.argv) > 2 else "luna-table"
J = "" if JUDGE == "luna-table" else "_luna"

def register(s):
    """Add a render to lineups' sets, read from its box states only, with groups by source and the headline's two-hop half (workspace-bench and fresh)."""
    if s in SETS or not os.path.exists(f"data/{s}.jsonl"): return
    SETS[s] = (f"data/{s}.jsonl", None)
    QS[s] = data.read_questions(f"data/{s}.jsonl")
    GOLD[s] = np.array([q["options"].index(q["intermediate"]) for q in QS[s].values()])
    src = np.array([q["source"] for q in QS[s].values()])
    GROUPS[s] = {"headline": src != "new", "wsb": src == "wsb", "fresh": src == "fresh", "new": src == "new", "all": src != ""}
for s in RENDERS: register(s)
add_sup("gen2-L-a1", "a2x-L")

def paired(a, b, n_boot=10000):
    """b minus a for paired pass arrays, with a 95% bootstrap interval over questions."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = np.random.default_rng(0).integers(0, len(a), (n_boot, len(a)))
    return b.mean() - a.mean(), np.percentile((b - a)[idx].mean(1), [2.5, 97.5])

def gold_hits(src, s):
    """[48]: the share of questions whose top 10 at each visit names the gold, exact after strip and lowercase (as scratch/visit_curves.py)."""
    T, nm = readouts(src, s), lambda x: str(x).strip().lower()
    return np.array([[any(nm(w) == nm(q["intermediate"]) for w in T[i].get(v, [])) for v in range(48)] for i, q in QS[s].items()]).mean(0)

#%% python space_c_score.py v2 [judge]: the v2 entry as submitted on both renders, scored as a submission. Plain text takes gen2-L-a1 at 12, 24, 36 and 43-47, and a2x-L at 42-47
# where gate44 (on the state entering visit 44 at the last token) says two-step arithmetic. Also how often the gate fires, and per-visit gold hits of three lenses.
if sys.argv[1:2] == ["v2"]:
    out = {}
    for s in RENDERS:
        gate = gate_groups(s)
        print(f"{cyan}{s}: gate44 groups {Counter(gate.tolist()).most_common()}; fires (arith2) on {int((gate == 'arith2').sum())} of {len(gate)}{endc}")
        p = score_entry(V2, s, f"{s}_sup-v2-routed{J}", judge_model=JUDGE)
        out[s] = np.array([p[i] for i in QS[s]])
        print(f"{s} v2 entry: " + " ".join(f"{g} {int(out[s][m].sum())}/{int(m.sum())}" for g, m in GROUPS[s].items()))
    for g, m in GROUPS["e22_hop"].items():
        d, ci = paired(out["e22_hop"][m], out["e22_hops"][m])
        print(f"{green}{g}: unspaced {out['e22_hop'][m].mean():.3f}, spaced {out['e22_hops'][m].mean():.3f}, spaced minus unspaced {d:+.3f} (95% {ci[0]:+.3f} to {ci[1]:+.3f}); only unspaced {int((out['e22_hop'][m] > out['e22_hops'][m]).sum())}, only spaced {int((out['e22_hops'][m] > out['e22_hop'][m]).sum())}{endc}")
    hits = {f"{src} {s}": gold_hits(src, s).tolist() for src in ["logit", "gen2-L-a1", "a2x-L"] for s in RENDERS}
    for k, h in hits.items():
        print(f"gold in top 10, {k}: " + " ".join(f"{v}:{x:.2f}" for v, x in enumerate(h)))
    json.dump({"pass": {s: p.tolist() for s, p in out.items()}, "ids": list(QS["e22_hop"]), "hits": hits, "gate": {s: gate_groups(s).tolist() for s in RENDERS}}, open(f"runs/lineups/e22_v2{J}.json", "w"))
