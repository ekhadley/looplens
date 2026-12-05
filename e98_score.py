#%% E98: per-line and lineup pass rates on the delayed-plan bank (data/e98.jsonl) and the rhyme families (data/e98_rhyme.jsonl: g-poem and poem). No GPU.
#   python e98_score.py <judge> [lens ...]    judge: string (the leaderboard's string match) or table (the luna table, utils.TableJudge)
# Readouts: runs/e98/box/<set>_<reader>_tokens.json (restart readers, e98_box_restart.py read) and runs/e98/lines/<set>_<lens>_tokens.json (stored-state lines, e98_train.py),
# all {id: {visit: top 10}}, read at every prompt's last token. A line votes for the option whose naming token is ranked best (no vote if none, or if that token names two),
# as lens_eval.scoring does; a question passes a lineup when the gold has strictly the most votes, so a single line passes when it votes for the gold.
# Prints per-line pass rates for each kind, delay bin and commit bin, and the lineups of LINEUPS; writes runs/e98/score_<judge>.json.
import re
import sys
from glob import glob

from mechtools import *

from utils import TableJudge, scoring, tok
from e84_check import has_word

JUDGE = sys.argv[1]
HELD = ["transl", "pattern", "scene"]
TRAIN_KINDS = ["leadin", "defn", "calc", "seq", "idiom"]
rows = {q["id"]: q for s in ("e98", "e98_rhyme") for q in map(json.loads, open(f"data/{s}.jsonl"))}
# E95's hard version of g-poem: the gold against the 4 endings other than it that 64 samples of the model end on most often (one-token words of 2 letters or more, not in line one);
# questions with 4 such endings only, ids "hard|<id>", always judged by string match (scratch/e95_hard_e96.py's build).
S64 = json.load(open("runs/e95/samples64.json"))
n_sp = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"])
for q in [q for q in rows.values() if q["family"] == "g-poem"]:
    line = q["prompt"].rstrip("\n").split("\n")[-1]
    alts = [w for w, _ in Counter(x for x in S64[q["id"]]["sampled"] if x).most_common() if w != q["intermediate"] and w.isalpha() and len(w) >= 2 and n_sp(w) == 1 and not has_word(line, w)][:4]
    if len(alts) == 4: rows["hard|" + q["id"]] = q | {"id": "hard|" + q["id"], "family": "g-poem hard", "options": [q["intermediate"], *alts]}
judge = TableJudge() if JUDGE == "table" else None
names = (lambda tk, o: judge.names(tk, o)) if judge else (lambda tk, o: scoring._norm(tk) == scoring._norm(o))

def vote(tokens: list[str], options: list[str], exact: bool = False) -> int:
    for tk in tokens:
        hit = [j for j, o in enumerate(options) if (scoring._norm(tk) == scoring._norm(o) if exact else names(tk, o))]
        if hit: return hit[0] if len(hit) == 1 else -1
    return -1

lines = {}  # (lens, visit) -> {id: option index voted, -1 none}
for path in sorted(glob("runs/e98/box/*_tokens.json") + glob("runs/e98/lines/*_tokens.json")):
    s, lens = re.match(r".*/(e98_rhyme|e98)_(.+)_tokens\.json", path).groups()
    if len(sys.argv) > 2 and lens not in sys.argv[2:] and lens not in ("rsg-r16", "rsg-e87v-r16", "rsg-e87p2-r16", "logit", "gen"): continue
    for i, by_v in json.load(open(path)).items():
        for v, top in by_v.items():
            lines.setdefault((lens, int(v)), {})[i] = vote(top, rows[i]["options"])
            if "hard|" + i in rows: lines[(lens, int(v))]["hard|" + i] = vote(top, rows["hard|" + i]["options"], exact=True)

# The text-only control: options ranked by how often each is the gold of a training row (E98's train rows and E93's) whose prompt ends on the same word, then by how often it is
# a training gold at all; the control votes for the top option when it is strictly first, so it is scored as one line.
last = lambda q: (re.findall(r"[A-Za-z0-9']+", q["prompt"]) or [""])[-1].lower()
train = [q for q in map(json.loads, open("data/e98.jsonl")) if q["split"] == "train"] + [q for q in map(json.loads, open("data/e93tr.jsonl")) if q["split"] == "train"]
by_cue, glob_n = defaultdict(Counter), Counter(scoring._norm(q["intermediate"]) for q in train)
for q in train: by_cue[last(q)][scoring._norm(q["intermediate"])] += 1
def control(q):
    key = [(by_cue[last(q)][scoring._norm(o)], glob_n[scoring._norm(o)]) for o in q["options"]]
    best = max(key)
    return key.index(best) if key.count(best) == 1 else -1
lines[("text-control", 0)] = {i: control(q) for i, q in rows.items()}

def cell(q):
    return q["family"].removeprefix("e98-")
def delay_bin(q):
    return None if "delay" not in q else "3-4" if q["delay"] <= 4 else "5-8" if q["delay"] <= 8 else "9+"
def commit_bin(q):
    c = q.get("commit")
    return None if c is None or c is True else "c<4" if c < 4 else "c4-7" if c < 8 else "c8"

def passes(lineup, ids):
    out = []
    for i in ids:
        q = rows[i]
        c = Counter(lines[l][i] for l in lineup if lines[l].get(i, -1) >= 0)
        gi = q["options"].index(q["intermediate"])
        out.append(c[gi] > max([n for j, n in c.items() if j != gi], default=0))
    return float(np.mean(out)) if out else float("nan")

groups = defaultdict(list)  # group name -> ids; e98 rows count in their kind, delay bin and commit bin
for i, q in rows.items():
    k = cell(q)
    if q["family"].startswith("e98-") and k not in HELD and q["split"] == "train": groups[k + "(tr)"].append(i)
    else: groups[k].append(i)
    if k in HELD:
        groups["held " + delay_bin(q)].append(i)
        groups["held " + commit_bin(q)].append(i)
    if k == "g-poem": groups["g-poem " + commit_bin(q)].append(i)
    if k == "g-poem hard": groups["hard " + commit_bin(q)].append(i)
order = [g for g in ["leadin", "defn", "calc", "seq", "idiom"] + [k + "(tr)" for k in TRAIN_KINDS] + HELD + ["held 3-4", "held 5-8", "held 9+", "held c<4", "held c4-7", "held c8", "g-poem", "poem", "g-poem c<4", "g-poem c4-7", "g-poem c8", "g-poem hard", "hard c<4", "hard c4-7"] if g in groups]
print("n: " + ", ".join(f"{g} {len(groups[g])}" for g in order))

LINEUPS = {
    "v10 rsg 37-40": [("rsg-r16", v) for v in (37, 38, 39, 40)],
    "e87v 39-40": [("rsg-e87v-r16", v) for v in (39, 40)],
    "e87p2 26,29": [("rsg-e87p2-r16", v) for v in (26, 29)],
    "v10 rsg 37-41": [("rsg-r16", v) for v in range(37, 42)], "e87v 37-41": [("rsg-e87v-r16", v) for v in range(37, 42)], "e87p2 26-29": [("rsg-e87p2-r16", v) for v in range(26, 30)],
    "v11m chat (rsg 37,38 e87v 39,40 p2 26,29 gen 44)": [("rsg-r16", 37), ("rsg-r16", 38), ("rsg-e87v-r16", 39), ("rsg-e87v-r16", 40), ("rsg-e87p2-r16", 26), ("rsg-e87p2-r16", 29), ("gen", 44)],
    "logit 42-46": [("logit", v) for v in range(42, 47)], "gen 42-46": [("gen", v) for v in range(42, 47)], "gen 44": [("gen", 44)],
    "logit 36-47": [("logit", v) for v in range(36, 48)], "gen 36-47": [("gen", v) for v in range(36, 48)],
}
for lens in sorted({l for l, _ in lines} - {"rsg-r16", "rsg-e87v-r16", "rsg-e87p2-r16", "logit", "gen", "model"}):
    vs = sorted(v for l, v in lines if l == lens)
    LINEUPS[f"{lens} {vs[0]}-{vs[-1]}" if len(vs) < 12 else f"{lens} 42-46"] = [(lens, v) for v in (vs if len(vs) < 12 else range(42, 47))]
LINEUPS = {k: lu for k, lu in LINEUPS.items() if all(l in lines for l in lu)}

w = max(len(g) for g in order)
def show(title, rows_):
    print(f"\n{bold}{title}{endc}\n{'':24s} " + " ".join(f"{g:>{max(6, len(g))}s}" for g in order))
    for name, f in rows_: print(f"{name:24s} " + " ".join(f"{f(groups[g]):>{max(6, len(g))}.2f}" for g in order))

per_line = {f"{l} {v}": {g: passes([(l, v)], groups[g]) for g in order} for l, v in sorted(lines)}
show("per line (a line passes a question when it votes for the gold)", [(f"{l} {v}", lambda ids, l=l, v=v: passes([(l, v)], ids)) for l, v in sorted(lines) if not (l in ("logit", "gen") or l.startswith("sup")) or 36 <= v <= 47])
lu = {name: {g: passes(x, groups[g]) for g in order} for name, x in LINEUPS.items()}
show("lineups", [(name[:24], lambda ids, x=x: passes(x, ids)) for name, x in LINEUPS.items()])
print("\nlineup names: " + "; ".join(LINEUPS))
json.dump({"n": {g: len(groups[g]) for g in order}, "per_line": per_line, "lineups": lu}, open(f"runs/e98/score_{JUDGE}.json", "w"), indent=1)
