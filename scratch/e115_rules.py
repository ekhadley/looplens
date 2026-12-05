#%% E115: rules applied to the stored top-10 tokens of submission_e112j's nine restart lines (box readouts, exact tokens, e110_lineups.py's vote and plurality) on held-out rows:
# cutting a line's list, dropping its first token, removing the unedited model's own top tokens or the prompt's words, on every line or on some. No judge, no gen 44.
#   PYTHONPATH=. python scratch/e115_rules.py
import e112_lineups as M
from e112_lineups import *

KEYS = L.LINEUPS["F 7 + rsw"]
rows = [q for q in M.F if all(q["id"] in L.tokens[r] for r, _ in KEYS)]
has_model = [q["id"] in L.tokens["model"] for q in rows]
print(f"{len(rows)} rows, {sum(has_model)} with the unedited model's readout; lines {KEYS}")
norm = lambda t: t.strip().lower()
PAT = {"sequences": ("listlast", "pattern"), "seq (dplan)": (), "line ends": ("plan",), "rhymes": ("poem", "stanza", "x-poem", "g-poem"), "sums, two-hop, one-step": ("a2", "a2c", "wp", "chain", "hop", "one", "typo", "multi")}
def group(q):
    if q["e55kind"] == "dplan": return "seq (dplan)" if q["groups"]["kind"] in ("seq", "idiom") else "other"
    return next((g for g, ks in PAT.items() if q["e55kind"] in ks), "other")
G = np.array([group(q) for q in rows])
lines = [[L.tokens[r][q["id"]][str(v)] for r, v in KEYS] for q in rows]
model = [[norm(t) for t in L.tokens["model"][q["id"]]["26"]] if h else [] for q, h in zip(rows, has_model)]
words = [set(re.findall(r"[a-z0-9']+", q["prompt"].lower())) for q in rows]
opts = [([{L.dec[j] for j in o} for o in L.T[q["id"]]["options"]], L.T[q["id"]]["gold_index"]) for q in rows]

def score(rule):
    ok = []
    for k in range(len(rows)):
        options, gold = opts[k]
        votes = Counter(v for top in rule(lines[k], k) if (v := L.vote(top, options)) >= 0)
        ok.append(votes[gold] > max((n for o, n in votes.items() if o != gold), default=0))
    return np.array(ok)

some = lambda f, idx: lambda ls, k: [f([l], k)[0] if i in idx else l for i, l in enumerate(ls)]  # a rule on the lines at these indices only (0-8 in visit order: 37, 38, then 26-29, 39-41)
RULES = {"as submitted": lambda ls, k: ls}
for n in (1, 2, 3, 5): RULES[f"first {n} tokens"] = lambda ls, k, n=n: [l[:n] for l in ls]
RULES["drop first token"] = lambda ls, k: [l[1:] for l in ls]
RULES["drop first token, lines 26-29"] = some(RULES["drop first token"], (2, 3, 4, 5))
RULES["drop first token, 5 lines"] = some(RULES["drop first token"], (2, 3, 4, 5, 6))
for n in (1, 3, 10): RULES[f"no model top {n}"] = lambda ls, k, n=n: [[t for t in l if norm(t) not in model[k][:n]] for l in ls]
RULES["no model top 1, lines 26-29"] = some(RULES["no model top 1"], (2, 3, 4, 5))
RULES["no model top 1, 5 lines"] = some(RULES["no model top 1"], (2, 3, 4, 5, 6))
RULES["no prompt words"] = lambda ls, k: [[t for t in l if norm(t) not in words[k]] for l in ls]
RULES["letters or digits only"] = lambda ls, k: [[t for t in l if re.search(r"[A-Za-z0-9]", t) and not t.startswith("<|")] for l in ls]
RULES["drop a line whose first token is not a word"] = lambda ls, k: [l for l in ls if re.search(r"[A-Za-z0-9]", l[0]) and not l[0].startswith("<|")]
ok = {n: score(f) for n, f in RULES.items()}
base = ok["as submitted"]
any10 = np.array([any(L.vote([t], opts[k][0]) == opts[k][1] for l in lines[k] for t in l) for k in range(len(rows))])
maj10 = np.array([sum(any(L.vote([t], opts[k][0]) == opts[k][1] for t in l) for l in lines[k]) >= 5 for k in range(len(rows))])
print(f"\nfailures as submitted: {(~base).sum()}; the gold is in some line's ten tokens on {(any10 & ~base).sum()} of them, and in five or more lines' on {(maj10 & ~base).sum()}")
gs = ["sequences", "seq (dplan)", "line ends", "rhymes", "sums, two-hop, one-step", "other"]
print(f"\n{'rule':46s}{'all':>7s}{'gain':>6s}{'loss':>6s}" + "".join(f"{g[:12]:>14s}" for g in gs))
print(f"{'rows':46s}{len(rows):7d}{'':12s}" + "".join(f"{(G == g).sum():14d}" for g in gs))
for n, o in ok.items(): print(f"{n:46s}{o.sum():7d}{(o & ~base).sum():6d}{(~o & base).sum():6d}" + "".join(f"{o[G == g].sum():14d}" for g in gs))
for g in gs: print(f"gold in some line's ten tokens, failures of {g}: {(any10 & ~base & (G == g)).sum()} of {(~base & (G == g)).sum()}")
