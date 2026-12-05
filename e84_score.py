#%% E84: the held-out-families score with the user-modelling sets and E84's visible families added. One-token golds only, as S_one (E51). One gpt-6-luna draw per run.
#   python e84_score.py    prints per-family pass rates and writes runs/e84_score.json
# S_one: E51's 18 families, read from runs/e51_score_one.json and not changed here. S_new: the unweighted mean over um, umg and the visible families of data/e84.jsonl.
# S2: the unweighted mean over all of them. The frozen families (data/frozen/) are in none of the three.
# The second table splits a family's rows by commit: whether the model's own greedy reply to the question names the gold (g-poem: at least 3 of 8 sampled second lines end on it).
import json
from collections import defaultdict

from mechtools import *

from e84_check import n_sp

ENTRIES = {"v10": "v10", "v8_plain": "v8_plain", "v5": "v5", "starter": "base_logit-last", "base-jlens-last": "base_jlens-last", "base-logit-app": "base_logit-app", "base-jlens-app": "base_jlens-app"}  # entry: its tag in run names
runs_of = lambda tag: [f"um_{tag}", f"umgen_{tag}", f"e84_{tag}", f"e84p_{tag}"] if tag.startswith("base") else [f"evr_um_{tag}", f"evr_umgen_{tag}", f"e84_{tag}", f"e84p_{tag}"]  # e84p: g-poem, run apart
old = json.load(open("runs/e51_score_one.json"))
commit = {q["id"]: (q["commit"] >= 3 if q["family"] == "g-poem" else q["commit"]) for q in map(json.loads, open("data/e84.jsonl"))}
rates, n, by_commit = {e: dict(old["entries"][e]["rates"]) for e in ENTRIES}, {f: old["N"][f] for f in old["HELD"]}, defaultdict(dict)
for e, tag in ENTRIES.items():
    for run in runs_of(tag):
        gold = {q["id"]: q["intermediate"] for q in map(json.loads, open(f"runs/{run}/rows.jsonl"))}
        cell = defaultdict(list)
        for r in map(json.loads, open(f"runs/{run}/table.jsonl")):
            if n_sp(gold[r["id"]]) == 1: cell[r["family"]].append((bool(r["pass"]), commit.get(r["id"])))
        for f, v in cell.items():
            rates[e][f], n[f] = float(np.mean([p for p, _ in v])), len(v)
            by_commit[e][f] = [[sum(p for p, c in v if c is want), sum(c is want for _, c in v)] for want in (True, False)]
NEW = [f for f in n if f not in old["HELD"]]
score = {e: {"S_one": float(np.mean([rates[e][f] for f in old["HELD"]])), "S_new": float(np.mean([rates[e][f] for f in NEW])), "S2": float(np.mean(list(rates[e].values()))), "rates": rates[e], "by_commit": by_commit[e]} for e in ENTRIES}
json.dump({"HELD": old["HELD"], "NEW": NEW, "N": n, "entries": score}, open("runs/e84_score.json", "w"), indent=1)
print(f"{bold}{'family':10s} {'n':>4s} " + " ".join(f"{e[:11]:>11s}" for e in ENTRIES) + endc)
for f in NEW: print(f"{f:10s} {n[f]:4d} " + " ".join(f"{rates[e][f]:11.2f}" for e in ENTRIES))
for k in ("S_one", "S_new", "S2"): print(f"{cyan}{k:10s} {'':4s} " + " ".join(f"{score[e][k]:11.3f}" for e in ENTRIES) + endc)
print(f"{bold}passes of the rows where the model's own reply names the gold, then of the rows where it does not{endc}")
for f in NEW:
    if all(by_commit["v10"][f][k][1] >= 10 for k in (0, 1)): print(f"{f:10s} " + "   ".join(f"{e} {by_commit[e][f][0][0]}/{by_commit[e][f][0][1]} and {by_commit[e][f][1][0]}/{by_commit[e][f][1][1]}" for e in ("v10", "v8_plain", "starter")))
