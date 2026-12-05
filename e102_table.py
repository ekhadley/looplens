#%% E102: the decision table for the next entry, lineups of v11m with its restart readers replaced, from e96_lineup.py's tables and the readers' box readouts on the held-out plan sets.
#   python e102_table.py <lineup>[,<lineup> ...]       e.g. v11m-box,A,C,D,C+E,D+E,D+FWp; first run e96_lineup.py luna-table <the same lineups> (and gpt-6-luna with FAMS for the families that move)
# Held-out kinds first (the user's rule of 2026-11-28 17:34 CST: rank by held-out score, then check the local suite):
# (1) plan kinds that no v11m NDIF run covers, as the plurality of the lineup's six restart lines alone (luna table): E93's 14 kinds (held out only for lineups whose readers never
#     trained on E93: v11m-box, A, D, fwp; not C or E, for which only contrast and endjob, E93's sel kinds, are held out), and E98's test kinds; and E92's seven test kinds from the full suite.
# (2) the full suite with the luna table: all questions, outside the rhyme families, and per family where any lineup moves by 3 or more questions against the first; (3) gpt-6-luna. -> runs/e102/decision.md
import glob
import sys
from collections import Counter

from mechtools import *

from utils import TableJudge
from e102_lineups import LINEUPS, vote

NAMES = sys.argv[1].split(",")
RHYME, E92T = {"g-poem", "g-poem-hard", "poem"}, {"e92-emoji", "e92-taller", "e92-convert", "e92-rhyme", "e92-speaker", "e92-food", "e92-weather"}
GUARDS = ("g-held", "g-user")
E93ALL = ("saying", "parallel", "contrast", "sequence", "group", "riddle", "qa", "endanimal", "endcolor", "endfood", "endjob", "endnumber", "endplace", "endtime")
SLOT = {"rsp": (26, 29), "rsg": (37, 38), "rsn": (39, 40)}
BASE = {"rsp": "rsg-e87p2-r16", "rsg": "rsg-r16", "rsn": "rsg-e87v-r16"}
SAW_E93 = ("e102c-", "e102e-")  # readers trained on E93's rows (all but its sel kinds)
out = []
def emit(s=""):
    print(s); out.append(s)

def covers(f: str) -> bool:
    return all(n in v for v in json.load(open(f)).values() for n in NAMES)
full = sorted((f for f in glob.glob("runs/e96/lineup_luna-table_*.json") if "FAMS" not in f and covers(f)), key=lambda f: sum(v["n"] for v in json.load(open(f)).values()))  # the covering table with the most questions
assert full, f"run e96_lineup.py luna-table {sys.argv[1]} first"
C = json.load(open(full[-1]))

judge = TableJudge()
emit("### Held-out kinds (questions passed, or the share for the plan kinds)\n")
emit("| | " + " | ".join(NAMES) + " |"); emit("|---" * (len(NAMES) + 1) + "|")
emit(f"| E93 held out for every reader | " + " | ".join("no" if any(rd.startswith(SAW_E93) for rd in (BASE | LINEUPS.get(n, {})).values()) else "yes" for n in NAMES) + " |")
fs = [f for f in C if f in E92T]
emit(f"| E92's 7 test kinds, full lineup ({sum(C[f]['n'] for f in fs)}) | " + " | ".join(str(sum(C[f][n] for f in fs)) for n in NAMES) + " |")
SETS3 = [("e96s_e93sel", ("contrast", "endjob")), ("e98", ("transl", "pattern", "scene"))]
if all(glob.glob(f"runs/e96/box/*/e96s_e93tr_{rd}_c0_tokens.json") for n in NAMES for rd in (BASE | LINEUPS.get(n, {})).values()):
    SETS3.insert(0, ("e96s_e93tr", E93ALL))
else:
    emit("| (E93's 14 kinds left out: some reader has no e96s_e93tr readouts) | " + " | ".join("" for _ in NAMES) + " |")
for s, kinds in SETS3:
    qs = {q["id"]: q for q in map(json.loads, open(f"data/{s}.jsonl")) if q["groups"]["kind"] in kinds}
    ok = {k: {} for k in kinds}
    for n in NAMES:
        reads = {}
        for slot, rd in (BASE | LINEUPS.get(n, {})).items():
            f = glob.glob(f"runs/e96/box/*/{s}_{rd}_c0_tokens.json")
            assert len(f) == 1, (s, rd, f)
            reads[slot] = json.load(open(f[0]))
        for k in kinds:
            ids = [i for i, q in qs.items() if q["groups"]["kind"] == k]
            m = 0
            for i in ids:
                q = qs[i]
                c = Counter(x for slot, vs in SLOT.items() for v in vs if (x := vote(reads[slot][i][str(v)], q["options"], judge.names)) >= 0)
                g = q["options"].index(q["intermediate"])
                m += c[g] > max((m2 for o, m2 in c.items() if o != g), default=0)
            ok[k][n] = (m, len(ids))
    tag = {"e96s_e93tr": "E93", "e96s_e93sel": "E93 sel", "e98": "E98"}[s]
    if s == "e96s_e93tr":
        emit(f"| **E93, all 14 kinds, restart lines ({len(qs)})** | " + " | ".join(f"**{sum(ok[k][n][0] for k in kinds)}**" for n in NAMES) + " |")
    for k in kinds: emit(f"| {tag} {k} ({ok[k][NAMES[0]][1]}) | " + " | ".join(f"{ok[k][n][0] / ok[k][n][1]:.2f}" for n in NAMES) + " |")
emit()

def table(c: dict, path: str, title: str):
    have = [n for n in ["v11m-ndif", *NAMES] if all(n in v for v in c.values())]
    emit(f"### {title}\n\n`{path}`\n")
    emit("| | " + " | ".join(have) + " |"); emit("|---" * (len(have) + 1) + "|")
    for label, keep in (("all questions", lambda f: True), ("outside g-poem, hard g-poem, poem", lambda f: f not in RHYME)):
        fs = [f for f in c if keep(f)]
        emit(f"| {label} ({sum(c[f]['n'] for f in fs)}) | " + " | ".join(str(sum(c[f][n] for f in fs)) for n in have) + " |")
    for f, v in c.items():
        if max(abs(v[n] - v[have[0]]) for n in have) >= 3 or f in GUARDS: emit(f"| {f} ({v['n']}) | " + " | ".join(str(v[n]) for n in have) + " |")
    emit()
table(C, full[-1], "Full suite, luna table (questions passed)")
for f in sorted(glob.glob("runs/e96/lineup_gpt-6-luna_*.json")):
    c = json.load(open(f))
    if any(n in v for v in c.values() for n in NAMES): table(c, f, "gpt-6-luna")
os.makedirs("runs/e102", exist_ok=True)
open("runs/e102/decision.md", "w").write("\n".join(out) + "\n")
