#%% E106: per line of a diagnostic run, the share of questions on which it votes for the gold and for a wrong option (luna table), by group of families.
#   python e106_score.py <run> [<run> ...]     e.g. strength pass2 pass1 -> runs/e106/<run>.json; reads runs/e106_<run>/ (harness.py make and run)
import sys

from mechtools import *

from utils import TableJudge
from e102_lineups import vote
from e106_entry import FAMILIES

judge = TableJudge()
GROUP = {f: g for g, fams in FAMILIES.items() for f in fams}
os.makedirs("runs/e106", exist_ok=True)
for run in sys.argv[1:]:
    d = f"runs/e106_{run}"
    lines = json.load(open(f"{d}/entry/lines.json"))
    qs = {q["id"]: q for q in map(json.loads, open(f"{d}/rows.jsonl"))}
    reads = {r["id"]: r["readouts"] for r in map(json.loads, open(f"{d}/out/readouts.jsonl"))}
    assert set(reads) == set(qs)
    V = {i: [vote(x["tokens"], q["options"], judge.names) for x in reads[i]] for i, q in qs.items()}  # per question, each line's vote
    unknown = judge.unknown(qs, [{"id": i, "readouts": r} for i, r in reads.items()])
    print(f"\n{bold}{run}: {len(qs)} questions; luna has never judged {unknown:.1%} of these tokens against their options. Per line: gold-vote rate / wrong-vote rate{endc}")
    cols = list(FAMILIES) + ["e98:pattern", "all"]
    print(f"{'line (reader, trained at, edited, strength)':44s} " + " ".join(f"{c[:14]:>14s}" for c in cols))
    out = {}
    for j, line in enumerate(lines):
        cells = {}
        for c in cols:
            ids = [i for i, q in qs.items() if c == "all" or GROUP[q["family"]] == c or q["family"] == c]
            g = [qs[i]["options"].index(qs[i]["intermediate"]) for i in ids]
            cells[c] = (float(np.mean([V[i][j] == k for i, k in zip(ids, g)])), float(np.mean([V[i][j] not in (-1, k) for i, k in zip(ids, g)])), len(ids))
        out[str(line)] = cells
        name = f"{line[0]} {line[1]}" + (f" at {line[2]}" if line[2] != line[1] else "") + (f" x{line[3]}" if line[3] != 1 else "")
        print(f"{name:44s} " + " ".join(f"{cells[c][0]:7.2f} /{cells[c][1]:5.2f}" for c in cols))
    print(f"{gray}{'n':44s} " + " ".join(f"{out[str(lines[0])][c][2]:14d}" for c in cols) + endc)
    json.dump({"lines": lines, "unknown": unknown, "cells": out}, open(f"runs/e106/{run}.json", "w"), indent=1)
