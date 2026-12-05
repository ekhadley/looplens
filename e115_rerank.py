#%% E115: rules that re-rank or drop the lines of submission_e112j from the scores behind them (e115_box_logits.py's file, downloaded to runs/e115_dl/e115/box): each line's top 100 tokens
# with log-probabilities, the unedited model's log-probability of the same tokens, and each line's mean and spread per token over 3,000 training rows.
# A rule gives every line a new top ten from its 100 candidates; a line votes for the option of its first token that is one of an option's tokens (exact tokens), and a row passes if the
# gold has more votes than any other option. Held-out rows of data/e112f_tr.jsonl, the entry's ten lines (nine restart lines and gen 44). No judge.
#   python e115_rerank.py    -> runs/e115/rerank.json and a printed table
from mechtools import *

import numpy as np
from safetensors.numpy import load_file
from transformers import AutoTokenizer

D = "runs/e115_dl/e115/box"
f = load_file(f"{D}/e115_logits.safetensors")
order = json.load(open(f"{D}/e115_logits_rows.json"))
rows = {q["id"]: q for q in map(json.loads, open("data/e112f_tr.jsonl")) if q["split"] == "sel"}
T = json.load(open("data/e112f_targets.json"))
tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
ids, lp, mlp = f["ids"][:, :10].astype(np.int64), f["lp"][:, :10].astype(np.float32), f["mlp"].astype(np.float32)  # [rows, 10 lines, 100]
N, NL, K = ids.shape
line = np.arange(NL)[None, :, None]
mean = f["prior_mean"][line, ids]
std = np.sqrt(np.maximum(f["prior_sq"][line, ids] - mean ** 2, 1e-4))
gold = np.array([T[i]["gold_index"] for i in order])
opt = np.full(ids.shape, -1, dtype=np.int64)  # the option each candidate token belongs to, -1 for none
for n, i in enumerate(order):
    for j, o in enumerate(T[i]["options"]): opt[n][np.isin(ids[n], o)] = j
PAT = {"sequences": ("listlast", "pattern"), "line ends": ("plan",), "rhymes": ("poem", "stanza", "x-poem", "g-poem"), "sums, two-hop, one-step": ("a2", "a2c", "wp", "chain", "hop", "one", "typo", "multi")}
def group(q):
    if q["e55kind"] == "dplan" and q["groups"]["kind"] in ("seq", "idiom"): return "sequences"
    return next((g for g, ks in PAT.items() if q["e55kind"] in ks), "other")
G = np.array([group(rows[i]) for i in order])

def passed(score, keep=None):
    """score [rows, lines, 100]: a line's ten highest candidates are its readout. keep [rows, lines]: the lines reported."""
    top = np.argsort(-score, -1, kind="stable")[..., :10]
    o = np.take_along_axis(opt, top, -1)
    vote = np.where((o >= 0).any(-1), np.take_along_axis(o, (o >= 0).argmax(-1)[..., None], -1)[..., 0], -1)
    if keep is not None: vote = np.where(keep, vote, -1)
    counts = np.stack([(vote == j).sum(1) for j in range(5)], 1)
    g = counts[np.arange(N), gold]
    counts[np.arange(N), gold] = -1
    return g > counts.max(1)

def merged():
    """Each candidate's score is the log of the summed probability of the line's candidates that are the same word (case and leading space aside)."""
    out = np.empty_like(lp)
    dec = {}
    for n in range(N):
        for l in range(NL):
            words = [dec.setdefault(i, tok.decode([i]).strip().lower()) for i in ids[n, l].tolist()]
            total = defaultdict(float)
            for w, p in zip(words, np.exp(lp[n, l])): total[w] += p
            out[n, l] = [np.log(total[w]) - 1e-4 * k for k, w in enumerate(words)]  # the first of a word's tokens stays ahead of the others
    return out

RULES = {"as submitted": (lp, None)}
for b in (0.25, 0.5, 1.0): RULES[f"minus {b} x the token's mean score"] = (lp - b * mean, None)
RULES["z-score against the token's mean and spread"] = ((lp - mean) / std, None)
for a in (0.1, 0.25, 0.5, 1.0): RULES[f"minus {a} x the unedited model's score"] = (lp - a * mlp, None)
for a in (0.25, 1.0): RULES[f"minus {a} x the model's score, lines 26-29 only"] = (lp - a * mlp * (line < 4), None)
RULES["same-word tokens summed"] = (merged(), None)
for th in (0.2, 0.4, 0.6, 0.8): RULES[f"drop a line whose first token is under p {th}"] = (lp, np.exp(lp[..., 0]) >= th)
ent = -(np.exp(lp) * lp).sum(-1)
for th in (1.0, 2.0): RULES[f"drop a line with entropy over {th}"] = (lp, ent <= th)
RULES["drop a line whose first token is the unedited model's"] = (lp, ids[..., 0] != f["ids"][:, 10, :1].astype(np.int64))
RULES["restart lines only"] = (lp, np.broadcast_to(np.arange(NL)[None] < 9, (N, NL)))
ok = {n: passed(*r) for n, r in RULES.items()}
base = ok["as submitted"]
gs = ["sequences", "line ends", "rhymes", "sums, two-hop, one-step", "other"]
print(f"{'rule':56s}{'all':>7s}{'gain':>6s}{'loss':>6s}" + "".join(f"{g[:13]:>15s}" for g in gs))
print(f"{'rows':56s}{N:7d}{'':12s}" + "".join(f"{(G == g).sum():15d}" for g in gs))
for n, o in ok.items(): print(f"{n:56s}{o.sum():7d}{(o & ~base).sum():6d}{(~o & base).sum():6d}" + "".join(f"{o[G == g].sum():15d}" for g in gs))
in10, in100 = (opt[..., :10] == gold[:, None, None]).any((1, 2)), (opt == gold[:, None, None]).any((1, 2))
print(f"\nfailures as submitted: {(~base).sum()}; the gold is among some line's first ten tokens on {(in10 & ~base).sum()} and among some line's 100 on {(in100 & ~base).sum()}")
json.dump({"rows": N, "passes": {n: int(o.sum()) for n, o in ok.items()}, "groups": {n: {g: int(o[G == g].sum()) for g in gs} for n, o in ok.items()}}, open("runs/e115/rerank.json", "w"), indent=1)

#%% The one rule that gains, in more detail: the weight on the unedited model's score, which lines it is applied to, a split-half check, and the gain per kind
SETS = {"all ten lines": line < 10, "restart lines": line < 9, "lines 26-29": line < 4, "lines 37-41": (line >= 4) & (line < 9)}
fine = {(s, a): passed(lp - a * mlp * m) for s, m in SETS.items() for a in (0.05, 0.1, 0.15, 0.2, 0.25, 0.35, 0.5)}
half = np.random.default_rng(0).random(N) < 0.5
print(f"\n{'lines':16s}{'weight':>7s}{'all':>7s}{'gain':>6s}{'loss':>6s}{'half A':>8s}{'half B':>8s}   (as submitted: {base.sum()}, {base[half].sum()}, {base[~half].sum()})")
for (s, a), o in fine.items(): print(f"{s:16s}{a:7.2f}{o.sum():7d}{(o & ~base).sum():6d}{(~o & base).sum():6d}{o[half].sum():8d}{o[~half].sum():8d}")
pick = {h: max(fine, key=lambda k: fine[k][m].sum()) for h, m in (("A", half), ("B", ~half))}
print(f"chosen on half A {pick['A']}: on half B {fine[pick['A']][~half].sum()} against {base[~half].sum()}; chosen on half B {pick['B']}: on half A {fine[pick['B']][half].sum()} against {base[half].sum()}")
best = fine[max(fine, key=lambda k: fine[k].sum())]
kinds = np.array([rows[i]["e55kind"] for i in order])
print(f"\nper kind, the best of these ({max(fine, key=lambda k: fine[k].sum())}): kind, rows, as submitted, with the rule")
for kd in sorted(set(kinds), key=lambda kd: -abs(int(best[kinds == kd].sum()) - int(base[kinds == kd].sum())))[:22]: print(f"  {kd:12s}{(kinds == kd).sum():6d}{base[kinds == kd].sum():6d}{best[kinds == kd].sum():6d}")
