#%% E106: what a changed line adds to the entry's own lines. Over the three runs started together (same questions): the questions on which a line votes for the gold and none of the
# entry's lines read in these runs does (rsp 26, 29, rsw 37, 38, rsn 39), and paired gained / lost against the line's own reader at strength 1.
import sys
from mechtools import *
from utils import TableJudge
from e102_lineups import vote
judge = TableJudge()
qs = {q["id"]: q for q in map(json.loads, open("runs/e106_strength/rows.jsonl"))}
G = {i: q["options"].index(q["intermediate"]) for i, q in qs.items()}
V = {}  # (run, line) -> {id: vote}
for run in sys.argv[1:]:
    lines = json.load(open(f"runs/e106_{run}/entry/lines.json"))
    for r in map(json.loads, open(f"runs/e106_{run}/out/readouts.jsonl")):
        for x in r["readouts"]: V.setdefault((run, tuple(lines[x["layer"]])), {})[r["id"]] = vote(x["tokens"], qs[r["id"]]["options"], judge.names)
REF = [("pass2", ("rsp", 26, 26, 1.0)), ("strength", ("rsp", 29, 29, 1.0)), ("pass2", ("rsw", 37, 37, 1.0)), ("strength", ("rsw", 38, 38, 1.0)), ("pass2", ("rsn", 39, 39, 1.0))]
gold = lambda k: {i for i, v in V[k].items() if v == G[i]}
wrong = lambda k: {i for i, v in V[k].items() if v not in (-1, G[i])}
ref_gold, ref_wrong = set().union(*map(gold, REF)), set().union(*map(wrong, REF))
print(f"{len(qs)} questions; some reference line votes gold on {len(ref_gold)}, none on {len(qs) - len(ref_gold)}")
print(f"{'run':9s} {'line':28s} {'gold':>5s} {'wrong':>6s} {'gold where no ref line has it':>30s} {'wrong where no ref line is wrong':>32s}   vs own reader at strength 1 in the same run: gained / lost")
for (run, line), v in V.items():
    own = (run, (line[0], line[1], line[1], 1.0))
    pair = f"+{len(gold((run, line)) - gold(own))} / -{len(gold(own) - gold((run, line)))}" if own in V and own != (run, line) else ""
    print(f"{run:9s} {str(line):28s} {len(gold((run, line))):5d} {len(wrong((run, line))):6d} {len(gold((run, line)) - ref_gold):30d} {len(wrong((run, line)) - ref_wrong):32d}   {pair}")
