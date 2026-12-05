#%% E91, Tav side: the lines of E91's coda readers, scored from per-line luna-table votes, alone and in lineups beside v11m's.
#   for r in <readers>; do cp runs/e91/box/*_${r}_tokens.json runs/e87/box/; python e87_mix.py lines $r; done      judge every line of each reader alone (e87_mix.py's SETS)
#   [LINES_JUDGE=gpt-6-luna] [E91_SETS=e84,um,umgen] python e91_score.py <reader> ...                                    the tables below -> runs/e91/score[_<judge>].json
# LINES_JUDGE takes the new readers' line votes from runs/e87_sub/<judge>/ (written by LINES_JUDGE=<judge> python e87_mix.py lines); v11m's and the stored lines stay luna-table's.
# Per line: the share of questions on which it votes for the gold and for another option, averaged over the families of S_one, S_new and the answer-among-options sets.
# Per reader, as whole entries (plurality vote, one-token golds, every route): its lines with the stored-state lines of v10's cut lineup (gen 44 on chat and sum, gen 12, 24, 36, 44 on
# plain; a stored line drops out where the reader has a line at its visit) and no restart lines, beside the stored lines alone and v11m (rsp 26, 29, rsg 37, 38, rsn 39, 40 and the stored lines; its sum route rsg 37-40 and the a2 lens at 44).
import sys
from collections import defaultdict

from mechtools import *

from utils import data
from e84_check import n_sp

TAB = "runs/e87_sub/luna-table"
SETS = {"e84": (["e84_v10", "e84p_v10"], "e84"), "um": (["evr_um_v10"], "um"), "umgen": (["evr_umgen_v10"], "umgen"), "abc": (["s4_v9_abc", "s4_v9c_chat"], "e62_abc"), "broad": (["s4_v9_broad", "s4_v9c_chat"], "broad"),
        "shift": (["s4_v9_shift", "s4_v9c_chat"], "shift"), "cand": (["s4_v9_cand", "s4_v9c_chat"], "cand"), "cand2": (["s4_v9_cand2", "s4_v9c_chat"], "cand2"), "chain": (["e62_v10"], "e62_chain"), "ans": (["e61_v10_swap"], None)}
HELD = json.load(open("runs/e51_score_one.json"))["HELD"]
FAMS_NEW = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-art", "g-mlt", "g-held", "g-poem"]
GUARD = ["arith2-eq", "readout", "multihop", "broad"]
OLD, RSN, RSP = "rsg-r16", "rsg-e87w-r16", "rsg-e87p2-r16"
NEWR = sys.argv[1:]
LJ = os.environ.get("LINES_JUDGE", "luna-table")
FIXED = {"jump": (38, 39, 40), "coda": (43, 45, 46)}  # Bleepest's visits for a jump; for a coda reader the coda visits around gen 44 (a readout's votes are keyed by visit, so no two lines share one)

def v10(s):
    """{id: question row}, {id: route} for a set, from v10's NDIF runs (sum: 5 lines; plain: a line at 12; else chat)."""
    if s == "ans":
        rows, reads = data.read_questions("runs/e61_v10_swap/rows.jsonl"), {r["id"]: r["readouts"] for r in map(json.loads, open("runs/e61_v10_swap/readouts.jsonl"))}
    else:
        rows, reads = {}, {}
        for run in SETS[s][0]:
            over = run == "s4_v9c_chat"
            if not over: rows |= data.read_questions(f"runs/{run}/rows.jsonl")
            reads |= {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl")) if not over or r["id"] in rows}
    return rows, {i: "sum" if len(reads[i]) == 5 else "plain" if reads[i][0]["layer"] == 12 else "chat" for i in rows}

Q = []  # (family, route, gold index, {(reader, visit): option index})
for s in os.environ.get("E91_SETS", ",".join(SETS)).split(","):
    rows, route = v10(s)
    votes = defaultdict(dict)
    for rd in [OLD, RSN, RSP, *NEWR]:
        for r in map(json.loads, open(f"{TAB if rd in (OLD, RSN, RSP) else 'runs/e87_sub/' + LJ}/{s}_{rd}_lines/results.jsonl")):
            for v, o in r["layer_votes"].items(): votes[r["id"]][rd, int(v)] = rows[r["id"]]["options"].index(o)
    for r in map(json.loads, open(f"{TAB}/{s}_{OLD}_cut/results.jsonl")):
        for v, o in r["layer_votes"].items():
            if int(v) in (12, 24, 36, 44): votes[r["id"]]["stored", int(v)] = rows[r["id"]]["options"].index(o)
    for i, q in rows.items():
        if n_sp(q["intermediate"]) != 1: continue
        Q.append(("broad" if s == "broad" else "ans:" + q["family"] if s == "ans" else q["family"], route[i], q["options"].index(q["intermediate"]), votes[i]))
fams = list(dict.fromkeys(q[0] for q in Q))
F = np.array([fams.index(q[0]) for q in Q])
gold = np.array([q[2] for q in Q])
ROUTE = np.array([q[1] for q in Q])
GROUPS = {"S_one": [f for f in HELD if f in fams], "S_new": [f for f in FAMS_NEW if f in fams], "ans": [f for f in fams if f.startswith("ans:") or f.startswith("sc-")]}

def V(line):
    return np.array([q[3].get(line, -1) for q in Q])

def passed(lines):
    c = sum((V(l)[:, None] == np.arange(5)).astype(int) for l in lines)
    g = c[np.arange(len(Q)), gold].copy()
    c[np.arange(len(Q)), gold] = -1
    return g > c.max(1)

def entry(by_route):
    """Pass per question for an entry given its lines per route."""
    p = {r: passed(ls) for r, ls in by_route.items()}
    return np.select([ROUTE == r for r in p], [p[r] for r in p])

def rates(p):
    by = {f: p[F == k].mean() for k, f in enumerate(fams)}
    return {g: round(float(np.mean([by[f] for f in fs])), 3) for g, fs in GROUPS.items()} | {"guards": int(p[np.isin(F, [fams.index(f) for f in GUARD if f in fams])].sum())}

def per_group(x):
    return {g: round(float(np.mean([x[F == fams.index(f)].mean() for f in fs])), 3) for g, fs in GROUPS.items()}

STORED = {"chat": [("stored", 44)], "plain": [("stored", v) for v in (12, 24, 36, 44)], "sum": [("stored", 44)]}
V11M = [(RSP, 26), (RSP, 29), (OLD, 37), (OLD, 38), (RSN, 39), (RSN, 40)]
out = {"lines": {}, "entries": {}}
print(f"{bold}{len(Q)} one-token questions; per line, gold-vote / other-vote rate by group{endc}")
for rd in NEWR:
    visits = sorted({v for q in Q for r, v in q[3] if r == rd})
    for v in visits:
        x = V((rd, v))
        out["lines"][f"{rd}@{v}"] = {"gold": per_group(x == gold), "other": per_group((x >= 0) & (x != gold))}
        print(f"{rd:14s} {v:3d}  gold {out['lines'][f'{rd}@{v}']['gold']}  other {out['lines'][f'{rd}@{v}']['other']}")
for name, lines in [("rsg 37-40 (v10's)", [(OLD, v) for v in (37, 38, 39, 40)]), ("rsn 39-40", [(RSN, 39), (RSN, 40)])]:
    x = [V(l) for l in lines]
    print(f"{gray}{name:14s} mean gold {per_group(np.mean([xi == gold for xi in x], 0))}{endc}")

ref = {"stored only": {r: STORED[r] for r in STORED}, "v11m": {"chat": V11M + STORED["chat"], "plain": V11M + STORED["plain"], "sum": [(OLD, v) for v in (37, 38, 39, 40)] + STORED["sum"]}}
for rd in NEWR:
    visits = sorted({v for q in Q for r, v in q[3] if r == rd})
    kind = "jump" if visits[0] < 42 else "coda"
    for tag, vs in [("all", visits), ("fixed", FIXED[kind])]:
        lines = [(rd, v) for v in vs]
        ref[f"{rd} {tag} {','.join(map(str, vs))}, no restart"] = {r: lines + [l for l in STORED[r] if l[1] not in vs] for r in STORED}
    if kind == "coda": ref[f"v11m + {rd} 43,45,46 on chat"] = ref["v11m"] | {"chat": V11M + [(rd, v) for v in FIXED[kind]] + STORED["chat"]}  # jump's 38-40 are v11m's restart visits
for name, spec in ref.items():
    out["entries"][name] = rates(entry(spec))
    print(f"{cyan}{name:40s} {out['entries'][name]}{endc}")
json.dump(out, open(f"runs/e91/score{'' if LJ == 'luna-table' else '_' + LJ}.json", "w"), indent=1)
