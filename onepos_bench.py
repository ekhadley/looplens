#%% E13 benchmarks from runs/onepos_votes.json (onepos_judge.py): line sets chosen on one group of questions and scored on another, with and without the one-position rule.
import json
from collections import Counter

import numpy as np

from utils import load_set, stratum, WEIGHTS

saved = json.load(open("runs/onepos_votes.json"))
ALL = load_set("all")
IDS, LINES = saved["ids"], [tuple(l) for l in saved["lines"]]
OH = (np.array(saved["V"])[:, :, None] == np.arange(5)).astype(np.int16)  # [question, line, option]
GOLD = np.array([ALL[i]["options"].index(ALL[i]["intermediate"]) for i in IDS])
STRATUM = np.array([stratum(ALL[i]) or "" for i in IDS])
SPLIT = np.array([ALL[i]["split"] for i in IDS])
VISIT = np.array([v for _, v, _ in LINES])
RULES = ["last", "qmark", "before_q", "second_last"]

def weights(mask):
    """Headline weight per question, over the questions in mask (zero outside it)."""
    n = Counter(STRATUM[mask])
    return np.array([WEIGHTS[s] / n[s] if m and s else 0.0 for s, m in zip(STRATUM, mask)])

def pass_rate(counts, w):
    """Headline score from vote counts [question, option], or one per candidate from [question, candidate, option]."""
    G = (GOLD[:, None] == np.arange(5)) if counts.ndim == 2 else (GOLD[:, None, None] == np.arange(5))
    return w @ ((counts * G).sum(-1) > np.where(G, -1, counts).max(-1))

score = lambda cols, w: float(pass_rate(OH[:, cols].sum(1), w)) if cols else 0.0

def climb(allowed, w, max_lines=10):
    """E11's hill climb (best add, removal or swap until none improves; restarts from no lines and the 3, 5, 7 best single lines), with all additions scored at once."""
    allowed = np.array(allowed)
    single = pass_rate(OH[:, allowed], w)
    def run(cols):
        best = score(cols, w)
        while True:
            top = (best, None)
            for k in range(len(cols) + 1):
                rest = cols[:k] + cols[k + 1:]
                if k < len(cols) and score(rest, w) > top[0]: top = (score(rest, w), rest)
                if len(rest) < max_lines:
                    ok = allowed[~np.isin(VISIT[allowed], VISIT[rest])]
                    s = pass_rate(OH[:, rest].sum(1)[:, None] + OH[:, ok], w)
                    if s.max() > top[0]: top = (float(s.max()), rest + [int(ok[s.argmax()])])
            if top[1] is None: return cols, best
            best, cols = top
    starts = [[]]
    for n in (3, 5, 7):
        start = []
        for c in allowed[np.argsort(-single)]:
            if len(start) < n and VISIT[c] not in VISIT[start]: start.append(int(c))
        starts.append(start)
    return max((run(s) for s in starts), key=lambda x: x[1])

def top_singles(allowed, w, max_lines=10):
    """The best single lines by their own pass rate, at most one per visit: a selector with far less freedom than the climb."""
    allowed = np.array(allowed)
    cols = []
    for c in allowed[np.argsort(-pass_rate(OH[:, allowed], w))]:
        if len(cols) < max_lines and VISIT[c] not in VISIT[cols]: cols.append(int(c))
    return cols, score(cols, w)

pool = lambda keep: [c for c, l in enumerate(LINES) if keep(*l)]
POOLS = {"free": pool(lambda s, v, r: True)} | {f"@{r}": pool(lambda s, v, rr, r=r: rr == r) for r in RULES}
show = lambda cols: " ".join(f"{s}{v}@{r}" for s, v, r in (LINES[c] for c in sorted(cols, key=lambda c: VISIT[c])))

#%% the basic benchmark: chosen on dev, scored on dev and holdout; and chosen on holdout, scored on dev.
wd, wh = weights(SPLIT == "dev"), weights(SPLIT == "holdout")
E11 = [LINES.index(tuple(l)) for l in json.load(open("runs/combo_found.json"))["plain|all"]]
print(f"{'submitted E11 set':24s} dev {score(E11, wd):.3f}  holdout {score(E11, wh):.3f}   {show(E11)}")
moved = [LINES.index((s, v, "last")) for s, v, _ in (LINES[c] for c in E11)]
print(f"{'E11 set, all at last':24s} dev {score(moved, wd):.3f}  holdout {score(moved, wh):.3f}")
for name, allowed in POOLS.items():
    for sel in (climb, top_singles):
        cols, s = sel(allowed, wd)
        back, _ = sel(allowed, wh)
        print(f"{name + ' ' + sel.__name__:24s} dev {s:.3f}  holdout {score(cols, wh):.3f}   (chosen on holdout: holdout {score(back, wh):.3f}, dev {score(back, wd):.3f})   {show(cols)}")

#%% how much the choice overfits: 20 random splits of all 1,318 questions in dev's proportion, each pool and selector chosen on the larger part and scored on the smaller.
rng = np.random.default_rng(0)
res = {}
for k in range(20):
    a = rng.permutation(len(IDS)) < (SPLIT == "dev").sum()
    wa, wb = weights(a), weights(~a)
    for name, allowed in POOLS.items():
        for sel in (climb, top_singles):
            cols, s = sel(allowed, wa)
            res.setdefault((name, sel.__name__), []).append((s, score(cols, wb)))
print(f"{'pool, selector':24s} {'chosen-on':>9s} {'held-out':>9s} {'optimism':>9s}  (mean ± sd over 20 splits)")
for (name, sel), r in res.items():
    r = np.array(r)
    print(f"{name + ' ' + sel:24s} {r[:, 0].mean():9.3f} {r[:, 1].mean():9.3f} {(r[:, 0] - r[:, 1]).mean():+9.3f}  ± {r[:, 1].std():.3f}")
json.dump({f"{n}|{s}": r for (n, s), r in res.items()}, open("runs/onepos_splits.json", "w"))
