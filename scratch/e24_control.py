#%% E24 control: is the arithmetic route's gain from adding an e24 site line specific to the new site, or does any seventh line from a2x-L's entering states do as well?
# Scored as the routed v2 entry on the six plain arithmetic renders (luna table), summed per expression and bootstrapped over expressions (each expression appears in every render).
import sys


from mechtools import *

sys.argv = ["e24.py"]
sys.path.insert(0, ".")
from e24 import QS, GROUPS, SPLIT, routed, lineups

V2 = lineups.V2
RENDERS = {"arith2": ["arith2-eq", "arith2-ceq", "arith2-c"], "arith2b": ["arith2-tight", "arith2-eqn", "arith2-ceqn"]}
expr = {s: np.array([i.split("-", 2)[2] for i in QS[s]]) for s in RENDERS}
keys = sorted(set(expr["arith2"]))
split = dict(zip(expr["arith2"], SPLIT["arith2"]))

def per_expr(lineup):
    """[expression, render]: pass of the routed entry with lineup as its arithmetic route."""
    out = np.zeros((len(keys), 6))
    col = 0
    for s, gs in RENDERS.items():
        p = routed(V2 | {"arith2": lineup})(s)
        for g in gs:
            m = GROUPS[s][g]
            d = dict(zip(expr[s][m], p[m]))
            out[:, col] = [d[k] for k in keys]
            col += 1
    return out

base = per_expr(V2["arith2"])
rng = np.random.default_rng(0)
idx = rng.integers(0, len(keys), (10000, len(keys)))
print(f"base: {base.sum(0).astype(int).tolist()} of {len(keys)} per render (eq, ceq, c, tight, eqn, ceqn)")
for name, extra in [("e24-a2-moe@37", ("e24-a2-moe", 37)), ("e24-a2-moe@13", ("e24-a2-moe", 13)), ("e24-a2-leave@17", ("e24-a2-leave", 17)), ("e24-a2-leave@29", ("e24-a2-leave", 29))] + [(f"a2x-L@{v}", ("a2x-L", v)) for v in (12, 13, 17, 24, 25, 29, 36, 37, 40, 41)]:
    p = per_expr(V2["arith2"] + [extra])
    d = (p - base).sum(1)  # per expression, renders summed
    hold = np.array([split[k] == "holdout" for k in keys])
    ci = np.percentile(d[idx].mean(1), [2.5, 97.5]) / 6
    print(f"+ {name:18s} per render {(p - base).sum(0).astype(int).tolist()}  mean per render-item {d.mean() / 6:+.4f} [{ci[0]:+.4f}, {ci[1]:+.4f}]  dev {d[~hold].sum():+.0f} holdout {d[hold].sum():+.0f}", flush=True)
