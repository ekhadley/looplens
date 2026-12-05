#%% E106 with gpt-6-luna's votes (harness.py judge e106_<run>): per line, the gold-vote and wrong-vote rate by group, questions gained and lost against the line's own reader at
# strength 1 in the same run, and the questions it reads that none of the entry's own lines in these runs reads.
#   python e106_luna.py strength pass2 pass1 strength2 -> runs/e106/luna.json
import sys

from mechtools import *

from e106_entry import FAMILIES

GROUP = {f: g for g, fams in FAMILIES.items() for f in fams}
qs = {q["id"]: q for q in map(json.loads, open("runs/e106_strength/rows.jsonl"))}
V = {}  # (run, line) -> {id: 1 gold, -1 wrong, 0 no vote}
for run in sys.argv[1:]:
    lines = [tuple(x) for x in json.load(open(f"runs/e106_{run}/entry/lines.json"))]
    for r in map(json.loads, open(f"runs/e106_{run}/results.jsonl")):
        assert r["status"] == "judged", r
        for j, line in enumerate(lines):
            v = r["layer_votes"].get(str(j))
            V.setdefault((run, line), {})[r["id"]] = 0 if v is None else 1 if v == r["correct_option"] else -1
gold = lambda k: {i for i, v in V[k].items() if v == 1}
wrong = lambda k: {i for i, v in V[k].items() if v == -1}
REF = [("pass2", ("rsp", 26, 26, 1.0)), ("strength", ("rsp", 29, 29, 1.0)), ("pass2", ("rsw", 37, 37, 1.0)), ("strength", ("rsw", 38, 38, 1.0)), ("pass2", ("rsn", 39, 39, 1.0))]
ref_gold, ref_wrong = set().union(*map(gold, REF)), set().union(*map(wrong, REF))
cols = list(FAMILIES) + ["all"]
print(f"{len(qs)} questions, gpt-6-luna; one of the entry's five lines read here votes gold on {len(ref_gold)}")
print(f"{bold}{'run':9s} {'line':30s} " + " ".join(f"{c[:12]:>12s}" for c in cols) + f" {'wrong':>6s} {'vs x1: +/-':>11s} {'new gold':>9s} {'new wrong':>10s}{endc}")
out = {}
for (run, line), v in V.items():
    rate = {c: float(np.mean([v[i] == 1 for i, q in qs.items() if c == "all" or GROUP[q["family"]] == c])) for c in cols}
    own = (run, (line[0], line[1], line[1], 1.0))
    pair = (len(gold((run, line)) - gold(own)), len(gold(own) - gold((run, line)))) if own in V and own != (run, line) else None
    name = f"{line[0]} {line[1]}" + (f" at {line[2]}" if line[2] != line[1] else "") + (f" x{line[3]}" if line[3] != 1 else "")
    out[f"{run}: {name}"] = {"rate": rate, "wrong": len(wrong((run, line))), "pair": pair, "new_gold": len(gold((run, line)) - ref_gold), "new_wrong": len(wrong((run, line)) - ref_wrong)}
    print(f"{run:9s} {name:30s} " + " ".join(f"{rate[c]:12.2f}" for c in cols) + f" {len(wrong((run, line))) / len(qs):6.2f} {'+%d / -%d' % pair if pair else '':>11s} {len(gold((run, line)) - ref_gold):9d} {len(wrong((run, line)) - ref_wrong):10d}")
json.dump(out, open("runs/e106/luna.json", "w"), indent=1)
