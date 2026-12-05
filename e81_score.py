#%% E81 step 2: S_one and S (E51's held-out-families scores, rules copied from e51_score.py) of v8_plain and v10 with and without the subtraction, paired per question, and the stand-ins.
#   python e81_score.py   -> runs/e81/scores.json, tables on stdout
# Verdicts (gpt-6-luna). Unchanged U: the mean of the harness run's verdict and e81_judge's r0 draw (sum-route questions: the harness verdict alone, their lines do not change).
# Variant: the mean of its two draws on the questions it changes, U elsewhere. drop45 (v10 only): the plain route's pass recomputed from each draw's per-line votes with line 45 left out
# (no new judge call: the judge saw line 45, so this is an approximation).
import sys
import zlib
from collections import Counter, defaultdict

from transformers import AutoTokenizer

from mechtools import *

import e50_dkit as K

SETS = ("cand", "cand2", "broad", "shift")
Q = {s: K.data.read_questions(K.SETS[s]) for s in SETS}
TOK = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
def n_sp(g):  # e51_score.py's (from e53_count.py)
    ids = TOK(" " + g, add_special_tokens=False)["input_ids"]
    return len(ids) - (TOK.decode(ids[:1]) == " ")
FAM_ALL = {(s, i): K.fam_of(s, q) for s in SETS for i, q in Q[s].items()}
def held(fam, least):
    n = Counter(f for f in fam.values() if f)
    return [f for f in dict.fromkeys(fam.values()) if f and n[f] >= least and f != "broad-arith"]
HELD_ALL = held(FAM_ALL, 10)
FAM_ONE = {k: (f if n_sp(Q[k[0]][k[1]]["intermediate"]) == 1 else None) for k, f in FAM_ALL.items()}
HELD_ONE = [f for f in held(FAM_ONE, 15) if f in HELD_ALL]
assert len(HELD_ALL) == 24 and len(HELD_ONE) == 18, (HELD_ALL, HELD_ONE)
ORIG = {"v8p": {s: [f"e60_v8p_{s}"] for s in SETS + ("abc",)}, "v10": {s: [f"s4_v9_{s}", "s4_v9c_chat"] for s in SETS + ("abc",)}}

def results(run):
    return {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}

def passed(votes, gold, drop=()):
    c = Counter(o for v, o in votes.items() if v not in drop)
    return c[gold] > max([n for o, n in c.items() if o != gold], default=0)

def verdicts(e):
    """{(set, id): {"route", "gold", variant: [draws of pass]}}."""
    read = json.load(open(f"runs/e81/read_{e}.json"))
    out = {}
    for s in SETS + ("abc",):
        orig = {}
        for run in ORIG[e][s]: orig |= {i: r for i, r in results(run).items() if i in read[s]}
        j = {g: results(f"e81/j/{e}_{s}_{g}") for g in ("r0_d1", "chat_d1", "chat_d2", "plain_d1", "plain_d2") if os.path.exists(f"runs/e81/j/{e}_{s}_{g}")}
        for i, r in read[s].items():
            assert orig[i]["status"] == "judged" and all(x[i]["status"] == "judged" for x in j.values() if i in x), (e, s, i)
            route, gold = r["route"], orig[i]["correct_option"]
            U = [orig[i]] + ([j["r0_d1"][i]] if route != "sum" else [])
            v = {"route": route, "gold": gold, "base": [x["pass"] for x in U], "drop45": [passed(x["layer_votes"], gold, ("45",) if route == "plain" else ()) for x in U]}
            ch = [j[f"chat_d{d}"][i] for d in (1, 2)] if route.startswith("chat") else None
            pl = [j[f"plain_d{d}"][i] for d in (1, 2)] if route == "plain" else None
            v["chat"] = [x["pass"] for x in ch] if ch else v["base"]
            v["plain"] = [x["pass"] for x in pl] if pl else v["base"]
            v["chatplain"] = v["chat"] if ch else v["plain"]
            v["chatplain_drop45"] = v["chat"] if ch else [passed(x["layer_votes"], gold, ("45",)) for x in pl] if pl else v["base"]
            v["chat_drop45"] = v["chat"] if ch else v["drop45"]
            out[s, i] = v
    return out

def score(V, var, fam, fams, ids=None):
    r = [np.mean([np.mean(V[k][var]) for k in V if fam.get(k) == f and (ids is None or k[1] in ids)]) for f in fams]
    return float(np.mean(r))

def boot(V, a, b, fam, fams, B=2000):
    rng = np.random.default_rng(0)
    d = {f: np.array([np.mean(V[k][a]) - np.mean(V[k][b]) for k in V if fam.get(k) == f]) for f in fams}
    draws = [np.mean([rng.choice(x, len(x)).mean() for x in d.values()]) for _ in range(B)]
    return np.percentile(draws, [2.5, 97.5])

if __name__ == "__main__":
    VARS = {"v8p": ["chat", "plain", "chatplain"], "v10": ["chat", "plain", "chatplain", "drop45", "chat_drop45", "chatplain_drop45"]}
    out = {}
    half = lambda i: zlib.crc32(i.encode()) % 2
    for e in VARS:
        V = verdicts(e)
        out[e] = {"S_one": {}, "S": {}, "families": {}, "standins": {}}
        print(f"\n## {e}\nS_one base {score(V, 'base', FAM_ONE, HELD_ONE):.4f}, S base {score(V, 'base', FAM_ALL, HELD_ALL):.4f}")
        print("| variant | S_one | S_one - base (95%) | S | S - base (95%) | S_one half 0 / half 1 (differences) | A (100) | B (90) | B athletes | C (100) |\n|---|---|---|---|---|---|---|---|---|---|")
        abc = {k: v for k, v in V.items() if k[0] == "abc"}
        fam_abc = {k: ("athlete" if k[1].startswith("athlete-") else "") for k in abc}
        rows = json.load(open(f"runs/e81/read_{e}.json"))["abc"]
        kind = {("abc", i): {"arith2-eq": "A", "readout": "B", "multihop": "C"}[K.data.read_questions(f"runs/{ORIG[e]['abc'][0]}/rows.jsonl")[i]["family"]] for i in rows}
        for var in ["base"] + VARS[e]:
            s1, s = score(V, var, FAM_ONE, HELD_ONE), score(V, var, FAM_ALL, HELD_ALL)
            lo1, hi1 = boot(V, var, "base", FAM_ONE, HELD_ONE)
            lo, hi = boot(V, var, "base", FAM_ALL, HELD_ALL)
            halves = [score(V, var, FAM_ONE, HELD_ONE, {k[1] for k in V if half(k[1]) == h}) - score(V, "base", FAM_ONE, HELD_ONE, {k[1] for k in V if half(k[1]) == h}) for h in (0, 1)]
            sa = {x: sum(np.mean(abc[k][var]) for k in abc if kind[k] == x) for x in "ABC"}
            ath = sum(np.mean(abc[k][var]) for k in abc if fam_abc[k] == "athlete"), sum(fam_abc[k] == "athlete" for k in abc)
            out[e]["S_one"][var], out[e]["S"][var] = [s1, lo1, hi1, *halves], [s, lo, hi]
            out[e]["standins"][var] = sa | {"athlete": ath[0]}
            print(f"| {var} | {s1:.4f} | {s1 - out[e]['S_one']['base'][0]:+.4f} ({lo1:+.4f} to {hi1:+.4f}) | {s:.4f} | {s - out[e]['S']['base'][0]:+.4f} ({lo:+.4f} to {hi:+.4f}) | {halves[0]:+.4f} / {halves[1]:+.4f} | {sa['A']:.1f} | {sa['B']:.1f} | {ath[0]:.1f} of {ath[1]} | {sa['C']:.1f} |")
        print("\nper family: net change in questions (draw-averaged), and questions gained / lost where both draws of each side agree (variant passes twice, base twice failed, and the reverse)")
        fams = HELD_ALL + ["A", "B", "C"]
        famof = lambda k: kind[k] if k[0] == "abc" else FAM_ALL.get(k)
        print("| family | n | one-token n | " + " | ".join(VARS[e]) + " |\n|---|---|---|" + "---|" * len(VARS[e]))
        for f in fams:
            ks = [k for k in V if famof(k) == f]
            cells = []
            for var in VARS[e]:
                net = sum(np.mean(V[k][var]) - np.mean(V[k]["base"]) for k in ks)
                g = sum(all(V[k][var]) and not any(V[k]["base"]) for k in ks)
                l = sum(all(V[k]["base"]) and not any(V[k][var]) for k in ks)
                cells.append(f"{net:+.1f} (+{g}/-{l})")
                out[e]["families"].setdefault(f, {})[var] = [net, g, l]
            print(f"| {f} | {len(ks)} | {sum(FAM_ONE.get(k) == f for k in ks)} | " + " | ".join(cells) + " |")
    json.dump(out, open("runs/e81/scores.json", "w"), indent=1)
