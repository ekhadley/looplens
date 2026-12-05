#%% E13: entries that read one token position per question. Everything here is offline: per-line votes under the luna table from combo.py (runs/combo_votes.json,
# the 1,191 questions the test set held before the fresh two-hop questions), and the gpt-6-luna runs of calib.py (runs/clean_<entry>, runs/fresh_<entry>).
# A line is one visit of one lens read at one token rule. A lineup is a set of at most 10 lines with distinct visits; a one-position lineup has one rule for all its lines.
import json
from collections import Counter

import numpy as np

WEIGHTS = {"readout-entity": 0.58 / 2, "readout-processing": 0.42 / 2, "multihop": 1 / 2}  # utils.WEIGHTS: B is readout, C is two-hop (E12)
RULES = ["last", "qmark", "before_q", "second_last"]

def stratum(q):
    """utils.stratum"""
    if q["family"] == "readout": return "readout-entity" if q["groups"]["kind"] in ("athlete", "landmark", "musician") else "readout-processing"
    return "multihop" if q["family"] == "multihop" and q["source"] != "new" else None

rows = [json.loads(l) for l in open("data/clean.jsonl")]
old = [q for q in rows if q["source"] != "fresh"]
saved = json.load(open("runs/combo_votes.json"))
LINES = [tuple(l) for l in saved["lines"]]
Q = [q for q in old if q["split"] == "dev"] + [q for q in old if q["split"] == "holdout"]
V = np.array(saved["votes"]["dev/plain"] + saved["votes"]["holdout/plain"])  # [question, line], the option index a line votes for, or -1
assert V.shape == (len(Q), len(LINES)) and sum(q["split"] == "dev" for q in Q) == len(saved["votes"]["dev/plain"]), V.shape
ONEHOT = V[:, :, None] == np.arange(5)
GOLD = np.array([q["options"].index(q["intermediate"]) for q in Q])
STRATA = np.array([stratum(q) or "" for q in Q])
DEV = np.array([q["split"] == "dev" for q in Q])
VISIT = np.array([v for _, v, _ in LINES])

def passes(cols, extra=None):
    """[question] or, with extra [k] line indices, [question, k]: whether gold has strictly the most votes among the lines cols (plus one extra line each)."""
    count = ONEHOT[:, cols].sum(1)
    count = count[:, None] + ONEHOT[:, extra] if extra is not None else count[:, None]
    g = np.take_along_axis(count, GOLD[:, None, None], 2)[..., 0]
    rest = np.where(np.arange(5) == GOLD[:, None, None], -1, count).max(2)
    return (g > rest) if extra is not None else (g > rest)[:, 0]

def weights(mask):
    """Headline weight per question over the questions in mask: each stratum's weight spread evenly over its questions there."""
    w = np.zeros(len(Q))
    for s, x in WEIGHTS.items():
        w[mask & (STRATA == s)] = x / (mask & (STRATA == s)).sum()
    return w

def search(mask, allowed, max_lines=10):
    """Hill climb on the questions in mask: add, remove or swap one line while the headline rises, lines from allowed with distinct visits.
    Restarted from no lines and from the 3, 5 and 7 best single lines, as in combo.py: from one line a second can only add ties, so a climb from no lines stops early."""
    w, allowed = weights(mask), np.array(allowed)
    def climb(cols):
        best = float(w @ passes(cols)) if cols else 0.0
        while True:
            moves = []
            for k in range(len(cols) + 1):
                rest = cols[:k] + cols[k + 1:]
                if k < len(cols): moves.append((float(w @ passes(rest)) if rest else 0.0, rest))
                free = allowed[~np.isin(VISIT[allowed], VISIT[rest])]
                if len(rest) < max_lines and len(free):
                    s = w @ passes(rest, free)
                    moves.append((float(s.max()), rest + [int(free[s.argmax()])]))
            top = max(moves, key=lambda m: m[0])
            if top[0] <= best + 1e-9: return best, sorted(cols, key=lambda c: VISIT[c])
            best, cols = top
    single, starts = allowed[np.argsort(-(w @ passes([], allowed)))], [[]]
    for n in (3, 5, 7):
        start = []
        for c in single:
            if len(start) < min(n, max_lines) and VISIT[c] not in VISIT[start]: start.append(int(c))
        starts.append(start)
    return max((climb(s) for s in starts), key=lambda x: x[0])[1]
score = lambda mask, cols: float(weights(mask) @ passes(cols))
by_stratum = lambda mask, cols: " ".join(f"{s.split('-')[-1][:5]} {passes(cols)[mask & (STRATA == s)].sum()}/{(mask & (STRATA == s)).sum()}" for s in WEIGHTS)
show = lambda cols: " ".join(f"{LINES[c][0]}{LINES[c][1]}" + ("" if len({LINES[d][2] for d in cols}) == 1 else f"@{LINES[c][2]}") for c in cols)
pool = lambda sources, rules: [c for c, (s, v, r) in enumerate(LINES) if s in sources and r in rules]
print("questions per stratum, dev / holdout:", {s: (int((DEV & (STRATA == s)).sum()), int((~DEV & (STRATA == s)).sum())) for s in WEIGHTS})

#%% no selection: the same visits read at each rule. The E10 entry's visits with the sup lens, and the submitted lineup's (lens, visit) pairs with every line forced to one rule.
E10 = [("sup", v) for v in [4, 20, 24, 37, 43, 44, 45, 46]]
SUBMITTED = [("sup", 4, "before_q"), ("sup", 20, "last"), ("sup", 34, "last"), ("ink", 36, "last"), ("jlens", 41, "second_last"), ("sup", 43, "qmark"), ("ink", 44, "last"), ("sup", 45, "last"), ("jlens", 46, "second_last"), ("sup", 47, "before_q")]
ALL = np.ones(len(Q), bool)
print(f"submitted lineup, mixed rules: dev {score(DEV, [LINES.index(l) for l in SUBMITTED]):.3f} holdout {score(~DEV, [LINES.index(l) for l in SUBMITTED]):.3f} | holdout {by_stratum(~DEV, [LINES.index(l) for l in SUBMITTED])}")
for rule in RULES:
    a, b = [LINES.index((s, v, rule)) for s, v in E10], [LINES.index((s, v, rule)) for s, v, _ in SUBMITTED]
    print(f"{rule:12s} E10 visits: all {score(ALL, a):.3f} ({by_stratum(ALL, a)}) | submitted pairs: dev {score(DEV, b):.3f} holdout {score(~DEV, b):.3f} ({by_stratum(~DEV, b)})")

#%% chosen on dev, scored on holdout: one rule for every line against a rule per line, for three pools of lenses.
for name, sources in [("sup", ["sup"]), ("sup+ink", ["sup", "ink"]), ("all four", ["sup", "ink", "jlens", "logit"]), ("jlens+logit", ["jlens", "logit"])]:
    for rules in [[r] for r in RULES] + [RULES]:
        cols = search(DEV, pool(sources, rules))
        print(f"{name:12s} {'mixed' if len(rules) > 1 else rules[0]:12s} dev {score(DEV, cols):.3f} holdout {score(~DEV, cols):.3f} ({by_stratum(~DEV, cols)})  {show(cols)}")

#%% how much the freedom to choose costs out of sample: 20 random halves of all questions (stratified), lineup chosen on one half and scored on the other.
# last: lines at the last token only. one rule: the best of the four one-rule lineups on the choosing half. mixed: a rule per line.
rng = np.random.default_rng(0)
SRC = ["sup", "ink", "jlens", "logit"]
out = {k: [] for k in ("last", "one rule", "mixed", "last, 5 lines", "fixed E10 visits")}
picked = Counter()
for _ in range(20):
    a = np.zeros(len(Q), bool)
    for s in WEIGHTS:
        idx = np.flatnonzero(STRATA == s)
        a[rng.permutation(idx)[:len(idx) // 2]] = True
    b = ~a & (STRATA != "")
    one = {r: search(a, pool(SRC, [r])) for r in RULES}
    best = max(RULES, key=lambda r: score(a, one[r]))
    picked[best] += 1
    for k, cols in [("last", one["last"]), ("one rule", one[best]), ("mixed", search(a, pool(SRC, RULES))), ("last, 5 lines", search(a, pool(SRC, ["last"]), max_lines=5)), ("fixed E10 visits", [LINES.index((s, v, "last")) for s, v in E10])]:
        out[k].append((score(a, cols), score(b, cols)))
for k, v in out.items():
    v = np.array(v)
    print(f"{k:18s} chosen half {v[:, 0].mean():.3f}  other half {v[:, 1].mean():.3f} (sd {v[:, 1].std():.3f})  optimism {np.mean(v[:, 0] - v[:, 1]):+.3f}")
print("rule picked by 'one rule':", dict(picked))

#%% single lines: the share of each stratum's questions (dev and holdout) on which a line alone votes gold, per rule, for the sup lens and the logit lens at late visits.
for source in ["sup", "logit"]:
    for s in WEIGHTS:
        print(f"{source} {s}")
        for rule in RULES:
            print(f"  {rule:12s} " + " ".join(f"v{v}:{(V[STRATA == s, LINES.index((source, v, rule))] == GOLD[STRATA == s]).mean():.2f}" for v in [24, 36, 41, 43, 44, 45, 46, 47]))

#%% the gpt-6-luna runs of the calibration entries (calib.py), holdout only, with the fresh two-hop questions: which entries read one position, and how they do on kinds of question no lens was trained on.
by_id = {q["id"]: q for q in rows}
ONE_POS = {"starter": "last", "ink-v1": "last", "sup-e10": "last", "combo": "mixed", "pranav-v1": "last + '?'", "pranav-cursor": "two positions summed", "sqq-template": "?", "mohith-v0.1": "?", "mohith-v0.2a": "?", "mohith-v0.5": "?"}
cand, broad = json.load(open("runs/calib_table_cand.json")), json.load(open("runs/calib_table_broad.json"))
for e, pos in ONE_POS.items():
    res = {}
    for run in (f"clean_{e}", f"fresh_{e}"):
        res |= {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
    hold = {s: [res[i] for i, q in by_id.items() if q["split"] == "holdout" and stratum(q) == s and i in res] for s in WEIGHTS}
    arith = [k for k in broad[e] if k.startswith("arith")]
    other = [k for k in broad[e] if k not in arith]
    print(f"{e:14s} {pos:20s} holdout {sum(WEIGHTS[s] * np.mean(v) for s, v in hold.items()):.3f} (" + " ".join(f"{s.split('-')[-1][:5]} {sum(v)}/{len(v)}" for s, v in hold.items()) + f") | broad, 17 unseen kinds {sum(broad[e][k][0] for k in other)}/{sum(broad[e][k][1] for k in other)}, 3 arith kinds {sum(broad[e][k][0] for k in arith)}/{sum(broad[e][k][1] for k in arith)} | " + " ".join(f"{k} {p}/{n}" for k, (p, n) in cand[e].items()))
