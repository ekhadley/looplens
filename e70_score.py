#%% E70: tables from the per-line verdicts of e70_contrast.py.  python e70_score.py table | luna<draw>  [lines, default 43,44,45,46]
# Per lens: passes per family of the 43-46 submission (the gold has more line votes than any other option) for the unchanged lines and each arm, the primary arm's paired difference
# with a bootstrap interval, the best arm chosen on one half of the questions and scored on the other, and the share of lines 45-47 that vote for the gold on rba and assoc (E67's measure).
import sys
import zlib
from collections import Counter
from glob import glob

from mechtools import *

META = json.load(open("runs/e70/unknown.json"))
FAM, GOLD = META["family"], META["gold"]
M7 = ("assoc", "rba", "mmh", "mlh", "poem")  # the families M7 names
NEXTTOK = ("c-entity", "c-proc", "c-hop", "broad", "broad-arith")
PRIMARY = "fmt-ml-l1.0-k50"
SUB = tuple(sys.argv[2].split(",")) if len(sys.argv) > 2 else ("43", "44", "45", "46")  # the lines of the submission that is scored

V = {}  # {lens:arm: {id: {line: the option it votes for}}}
for path in glob(f"runs/e70/{sys.argv[1]}/*/results.jsonl"):
    name, arm = path.split("/")[3].split("_")[-2:]
    V.setdefault(f"{name}:{arm}", {}).update({r["id"]: r.get("layer_votes") for r in map(json.loads, open(path))})
for k in [k for k, v in V.items() if None in v.values()]:  # an arm with questions the judge did not return (status judge_failed) is left out whole
    print(f"left out, {sum(x is None for x in V[k].values())} questions not judged: {k}")
    del V[k]

def passed(votes, i):
    count = Counter(votes[v] for v in SUB if v in votes)
    return count[GOLD[i]] > max([n for o, n in count.items() if o != GOLD[i]], default=0)

P = {k: {i: passed(votes, i) for i, votes in v.items()} for k, v in V.items()}

def rate(ok, fams, ids=None):
    """Mean over families of the pass rate, on the questions in ids."""
    return float(np.mean([np.mean([ok[i] for i in ok if FAM[i] == f and (ids is None or i in ids)]) for f in fams]))

def boot(a, b, fams, n=2000):
    """95% interval of rate(a) - rate(b) over fams, resampling questions within each family."""
    rng, d = np.random.default_rng(0), {f: np.array([a[i] - b[i] for i in a if FAM[i] == f], float) for f in fams}
    draws = [np.mean([rng.choice(x, len(x)).mean() for x in d.values()]) for _ in range(n)]
    return np.percentile(draws, [2.5, 97.5])

line_gold = lambda votes, f, lines: float(np.mean([votes[i].get(v) == GOLD[i] for i in votes if FAM[i] == f for v in lines]))
fams = [f for f in dict.fromkeys(FAM.values()) if f]
half = {i: zlib.crc32(i.encode()) % 2 for i in FAM}
for lens in sorted({k.split(":")[0] for k in P}):
    arms = {k.split(":")[1]: v for k, v in P.items() if k.startswith(lens + ":")}
    base = arms["base"]
    have = [f for f in fams if any(FAM[i] == f for i in base)]
    print(f"\n## {lens}\n| arm | " + " | ".join(f"{f} ({sum(FAM[i] == f for i in base)})" for f in have) + " | M7 mean | next-token mean | rba 45-47 | assoc 45-47 |\n|" + "---|" * (len(have) + 5))
    for arm, ok in sorted(arms.items(), key=lambda kv: -rate(kv[1], M7)):
        print(f"| {arm} | " + " | ".join(str(sum(ok[i] for i in ok if FAM[i] == f)) for f in have) + f" | {rate(ok, M7):.3f} | {rate(ok, NEXTTOK):.3f} | {line_gold(V[f'{lens}:{arm}'], 'rba', ('45', '46', '47')):.2f} | {line_gold(V[f'{lens}:{arm}'], 'assoc', ('45', '46', '47')):.2f} |")
    if PRIMARY in arms:
        p = arms[PRIMARY]
        for name, group in (("M7 families", M7), ("next-token families", NEXTTOK)):
            lo, hi = boot(p, base, group)
            print(f"primary - base, {name}: {rate(p, group) - rate(base, group):+.3f} ({lo:+.3f} to {hi:+.3f})")
        print("primary, per family (gained / lost): " + ", ".join(f"{f} +{sum(p[i] and not base[i] for i in p if FAM[i] == f)}/-{sum(base[i] and not p[i] for i in p if FAM[i] == f)}" for f in M7 + NEXTTOK))
    if len(arms) > 2:
        gains = []
        for h in (0, 1):
            A, B = {i for i in base if half[i] == h}, {i for i in base if half[i] != h}
            best = max((a for a in arms if a != "base"), key=lambda a: rate(arms[a], M7, A) + rate(arms[a], NEXTTOK, A))  # chosen on the sum, so that a gain bought on next-token questions is not chosen
            gains.append((best, rate(arms[best], M7, B) - rate(base, M7, B), rate(arms[best], NEXTTOK, B) - rate(base, NEXTTOK, B)))
        print("cross-fit best arm (chosen on one half by M7 mean + next-token mean, scored on the other): " + "; ".join(f"{b}: M7 {g:+.3f}, next-token {c:+.3f}" for b, g, c in gains))
if sys.argv[1] == "table":
    print("\nnever judged by luna: " + ", ".join(f"{k} {v:.1%}" for k, v in META["unknown"].items() if k.endswith(("base", PRIMARY))))
