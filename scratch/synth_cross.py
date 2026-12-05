#%% Two cross-tabs from stored runs. (1) poem: v10's passes against whether the model's greedy second line has the rhyme word. (2) rba mirror pairs on stored-state lenses.
import json, os, sys
from collections import Counter
from mechtools import *
from utils import tok, data
from lens_eval.scoring import _norm, plurality

def results(path): return {r["id"]: r for r in map(json.loads, open(f"{path}/results.jsonl"))}
Q = data.read_questions("data/cand2.jsonl")
ROWS = {q["id"]: q for q in map(json.loads, open("data/cand2.jsonl"))}
R = json.load(open("runs/e72/tokens.json"))

def greedy_gold_k(i, q):  # as e72_score.py: k (1 = the next token) of the gold's first token in the greedy continuation
    g, gold = R["gen"][i], _norm(q["intermediate"])
    ends = [e for e in range(1, len(g) + 1) if gold in _norm(tok.decode(g[:e]))]
    if not ends: return None
    return max(j for j in range(ends[0]) if gold in _norm(tok.decode(g[j:ends[0]]))) + 1

def lens_pass(r, q, lines):  # plurality over a subset of a run's lines
    lv = {k: q["options"].index(v) for k, v in r["layer_votes"].items() if k in lines}
    return plurality(lv, q["options"].index(q["intermediate"]))

#%% poem
v10 = results("runs/s4_v9_cand2")
rsg = results("runs/e56_gpt-6-luna/poem_rsg_host")
poem = [i for i in v10 if ROWS[i]["family"] == "poem"]
k = {i: greedy_gold_k(i, Q[i]) for i in poem}
for name, res, lines in [("v10 (all lines)", v10, None), ("v10 restart lines 37-40", v10, {"37", "38", "39", "40"}), ("v10 stored lines 44-46", v10, {"44", "45", "46"}), ("rs-gen lines alone (E56)", rsg, None), ("jlens 43-46", results("runs/e70/table/cand2_jlens_base"), {"43", "44", "45", "46"}), ("logit 43-46", results("runs/e70/table/cand2_logit_base"), {"43", "44", "45", "46"})]:
    p = {i: bool(res[i]["pass"]) if lines is None else bool(lens_pass(res[i], Q[i], lines)) for i in poem}
    tab = Counter((p[i], k[i] is not None) for i in poem)
    print(f"{cyan}poem, {name}: pass {sum(p.values())} of {len(poem)}.  pass & greedy has rhyme {tab[True, True]}, pass & greedy lacks it {tab[True, False]}, fail & greedy has it {tab[False, True]}, fail & greedy lacks it {tab[False, False]}{endc}")
for i in poem:
    q = Q[i]
    print(f"{gray}{i:28s} gold {q['intermediate']:8s} greedy k {str(k[i]):5s} v10 {'pass' if v10[i]['pass'] else 'FAIL'} votes {v10[i]['layer_votes']}   greedy: {tok.decode(R['gen'][i])!r}{endc}")

#%% rba mirror pairs
rba = [i for i in v10 if ROWS[i]["family"] == "rba"]
pairs = sorted({i[:-3] for i in rba if i[:-3] + "-ab" in rba and i[:-3] + "-ba" in rba})
L4 = {"43", "44", "45", "46"}
runs = [("v10 (all lines)", "runs/s4_v9c_chat", None), ("v10 restart 37-40", "runs/s4_v9c_chat", {"37", "38", "39", "40"}), ("v10 stored 44-47", "runs/s4_v9c_chat", {"44", "45", "46", "47"}), ("v9 (no restart on chat)", "runs/s4_v9_cand2", None), ("rs-gen (E56, luna)", "runs/e56_gpt-6-luna/rba_rsg_host", None), ("zero edit (E56, luna)", "runs/e56_gpt-6-luna/rba_zero_host", None)]
for d in ("table", "luna1"):
    for f in sorted(os.listdir(f"runs/e70/{d}")):
        if f.startswith("cand2_") and (f.endswith("_base") or "fw-ms-l1.0-k0" in f or d == "luna1"): runs.append((f"e70/{d}/{f[6:]} 43-46", f"runs/e70/{d}/{f}", L4))
print(f"\n{len(rba)} rba questions, {len(pairs)} mirror pairs")
print(f"{'run':42s} {'pass':>8s}  pairs 2/1/0   same vote in both stories   congruent  incongruent  neutral")
for name, path, lines in runs:
    res = results(path)
    if not all(i in res for i in rba): print(f"{name:42s} lacks rba questions"); continue
    p = {i: bool(res[i]["pass"]) if lines is None else bool(lens_pass(res[i], Q[i], lines)) for i in rba}
    both = Counter(p[x + "-ab"] + p[x + "-ba"] for x in pairs)
    ls = sorted(lines or set().union(*[res[i]["layer_votes"] for i in rba]))
    voted = [(res[x + "-ab"]["layer_votes"].get(l), res[x + "-ba"]["layer_votes"].get(l)) for x in pairs for l in ls]
    nv = sum(a is not None and b is not None for a, b in voted); same = sum(a == b is not None for a, b in voted)
    by = Counter((ROWS[i]["groups"]["kind"], p[i]) for i in rba)
    print(f"{name:42s} {sum(p.values()):3d}/{len(rba)}  {both[2]:3d}/{both[1]:2d}/{both[0]:2d}    {same:3d} of {nv:3d} line pairs with both voting   " + "  ".join(f"{by[kd, True]:2d}/{by[kd, True] + by[kd, False]:2d}" for kd in ("congruent", "incongruent", "neutral")))
