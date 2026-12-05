#%% E79: does cleaning v10's readouts (dropping repeats of a token in another casing or spacing, control tokens, and tokens with no letter, digit or symbol) surface the gold?
# runs/e79_top40 is v10 with 40 tokens per line (scratch/e79_v10_top40, run with harness.py) on v10's 222 local failures and the 290 A, B, C stand-in questions.
#   python e79_clean.py     judges three arms with gpt-6-luna (runs/e79_<arm>/) and prints the paired table
import json
import sys
import unicodedata
from collections import Counter, defaultdict

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval import data
from lens_eval.run import evaluate

def junk(t: str) -> bool:
    return all(unicodedata.category(c)[0] in "PZC" for c in t)  # empty, or only punctuation, spaces and control characters; emoji and other symbols stay

def clean(tokens: list[str], drop_junk: bool) -> list[str]:
    out, seen = [], set()
    for t in tokens:
        key = t.strip().casefold()
        if t.startswith("<|") or key in seen or (drop_junk and junk(t)): continue
        seen.add(key); out.append(t)
    return out[:10]

ARMS = {"raw": lambda ts: ts[:10], "rep": lambda ts: clean(ts, False), "junk": lambda ts: clean(ts, True)}

if __name__ == "__main__":
    qs = data.read_questions("runs/e79_top40/rows.jsonl")
    got = {r["id"]: r["readouts"] for r in map(json.loads, open("runs/e79_top40/out/readouts.jsonl"))}
    res = {}
    for arm, f in ARMS.items():
        subs = [{"id": i, "readouts": [{"layer": r["layer"], "tokens": f(r["tokens"])} for r in got[i]]} for i in qs]
        evaluate(subs, name=f"e79_{arm}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e79_{arm}")
        res[arm] = {r["id"]: r for r in map(json.loads, open(f"runs/e79_{arm}/results.jsonl"))}
    fam = {i: r["family"] for i, r in res["raw"].items()}
    group = lambda i: "stand-in" if fam[i] in ("arith2-eq", "abc:readout", "multihop") else "v10 failure"
    for arm in ("rep", "junk"):
        print(f"{cyan}{arm} against raw (gpt-6-luna, one draw each){endc}")
        by = defaultdict(Counter)
        for i in qs:
            a, b = res["raw"][i]["pass"], res[arm][i]["pass"]
            for k in (group(i), "  " + fam[i]): by[k].update(n=1, raw=a, arm=b, gained=b and not a, lost=a and not b)
        for k, c in sorted(by.items(), key=lambda x: (x[0].startswith("  "), x[0])):
            print(f"{k:22} n {c['n']:4}  raw {c['raw']:4}  {arm} {c['arm']:4}  +{c['gained']}/-{c['lost']}")
