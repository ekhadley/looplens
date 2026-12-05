#%% E88: v10 with some of its lines left out, from the stored per-line votes of its harness runs (gpt-6-luna, no new model run).
#   python e88_lineups.py    -> runs/e88/lineups.json, a table per condition, and the best subsets of each route's lines
# The judge names options line by line in one call that shows every line, so a vote recomputed on a subset of the lines is an approximation of judging that subset alone.
# Two conditions: "orig" (each set's own options) and "ans" (the final answer among the options: E61's swapped rows and E62's same-type chains).
import itertools
import json
from collections import Counter, defaultdict

from mechtools import *

from e84_check import n_sp

R = (37, 38, 39, 40)  # the restart lines
V10 = {"chat": R + (44, 45, 46, 47), "plain": (12, 24, 36) + R + (44, 45, 46), "sum": R + (44,)}
ROUTE = {frozenset(v): k for k, v in V10.items()}
LINEUPS = {  # name -> the visits kept per route; a route left out keeps v10's lines
    "v10": {},
    "plain without 45": {"plain": (12, 24, 36) + R + (44, 46)},
    "both without 45": {"chat": R + (44, 46, 47), "plain": (12, 24, 36) + R + (44, 46)},
    "restart + 44, 45": {"chat": R + (44, 45), "plain": R + (44, 45)},
    "restart + 44": {"chat": R + (44,), "plain": R + (44,)},
    "restart + 12, 24, 36 + 44 (plain), restart + 44 (chat)": {"chat": R + (44,), "plain": (12, 24, 36) + R + (44,)},
    "restart + 12, 24, 36 (plain), restart (chat)": {"chat": R, "plain": (12, 24, 36) + R},
    "restart only": {"chat": R, "plain": R},
    "restart only, sum too": {"chat": R, "plain": R, "sum": R},
    "38, 39, 40 only": {"chat": (38, 39, 40), "plain": (38, 39, 40), "sum": (38, 39, 40)},
    "stored only": {"chat": (44, 45, 46, 47), "plain": (12, 24, 36, 44, 45, 46), "sum": (44,)},
}
GUARD = {"arith2-eq": "A stand-in", "readout": "B stand-in", "multihop": "C stand-in"}

def passed(votes: dict, gold: str, keep) -> bool:
    c = Counter(o for v, o in votes.items() if int(v) in keep)
    return c[gold] > max([n for o, n in c.items() if o != gold], default=0)

def load(run: str, skip=()) -> list:
    """One dict per judged question of a harness run: family, route, gold, votes {visit: option}, whether the gold is one token."""
    d = f"runs/{run}"
    gold = {q["id"]: q["intermediate"] for q in map(json.loads, open(f"{d}/rows.jsonl"))}
    rd = f"{d}/out/readouts.jsonl" if os.path.exists(f"{d}/out") else f"{d}/readouts.jsonl"
    route = {r["id"]: ROUTE.get(frozenset(x["layer"] for x in r["readouts"])) for r in map(json.loads, open(rd))}
    out = []
    for r in map(json.loads, open(f"{d}/results.jsonl")):
        assert r["status"] == "judged", r
        if r["id"] in skip or route[r["id"]] is None: continue  # None: v9's chat lines (1 cand chain question that runs/s4_v9c_chat lacks)
        out.append({"id": r["id"], "run": run, "family": r["family"].split(":")[-1], "route": route[r["id"]], "gold": r["correct_option"], "votes": r["layer_votes"], "pass": r["pass"], "one": n_sp(gold[r["id"]]) == 1})
    return out

#%% the questions. v10 is v9 with restart lines on the chat route, so its plain and sum questions are v9's runs and its chat questions runs/s4_v9c_chat (as e51_score.py composes it).
chat = load("s4_v9c_chat")
ids = {q["id"] for q in chat}
orig = chat + [q for s in ("abc", "shift", "cand", "cand2", "broad") for q in load(f"s4_v9_{s}", skip=ids)]
orig += [q for run in ("e84_v10", "e84p_v10", "evr_um_v10", "evr_umgen_v10") for q in load(run) if q["one"]]  # one-token golds, as E86 counts these
ans = load("e61_v10_swap") + load("e62_v10")
for q in orig + ans: assert passed(q["votes"], q["gold"], V10[q["route"]]) == q["pass"], q  # the recomputed vote with every line is the judged verdict
POOL = {"orig": orig, "ans": ans}
print(f"{gray}orig {len(orig)} questions ({dict(Counter(q['route'] for q in orig))}), ans {len(ans)} ({dict(Counter(q['route'] for q in ans))}){endc}")

def score(qs: list, lineup: dict) -> np.ndarray:
    return np.array([passed(q["votes"], q["gold"], lineup.get(q["route"], V10[q["route"]])) for q in qs])

#%% named lineups, per family
out = {}
for cond, qs in POOL.items():
    fams = list(dict.fromkeys(q["family"] for q in qs))
    fam, one = np.array([q["family"] for q in qs]), np.array([q["one"] for q in qs])
    P = {name: score(qs, lu) for name, lu in LINEUPS.items()}
    out[cond] = {"n": {f: int((fam == f).sum()) for f in fams}, "route": {f: Counter(q["route"] for q in qs if q["family"] == f).most_common(1)[0][0] for f in fams},
                 "pass": {name: {f: int(p[fam == f].sum()) for f in fams} for name, p in P.items()},
                 "total": {name: int(p.sum()) for name, p in P.items()}, "total_one": {name: int(p[one].sum()) for name, p in P.items()}, "n_one": int(one.sum()),
                 "gained": {name: int((p & ~P["v10"]).sum()) for name, p in P.items()}, "lost": {name: int((~p & P["v10"]).sum()) for name, p in P.items()},
                 "family_mean": {name: float(np.mean([p[fam == f].mean() for f in fams if (fam == f).sum() >= 10])) for name, p in P.items()}}
    o = out[cond]
    print(f"\n{bold}{cond}: {len(qs)} questions ({o['n_one']} with a one-token gold){endc}")
    print(f"{bold}{'lineup':56s} {'total':>6s} {'one-tok':>8s} {'fam mean':>9s} {'+':>4s} {'-':>4s}  " + " ".join(f"{GUARD.get(f, f)[:9]:>9s}" for f in fams) + endc)
    print(f"{gray}{'n':56s} {len(qs):6d} {o['n_one']:8d} {'':9s} {'':4s} {'':4s}  " + " ".join(f"{o['n'][f]:9d}" for f in fams) + endc)
    for name in LINEUPS:
        print(f"{name:56s} {o['total'][name]:6d} {o['total_one'][name]:8d} {o['family_mean'][name]:9.3f} {o['gained'][name]:4d} {o['lost'][name]:4d}  " + " ".join(f"{o['pass'][name][f]:9d}" for f in fams))

#%% judge noise: the same recount on a second gpt-6-luna draw of the same readouts (runs/e52_draw2_*; the s4 runs have one, the e84 runs and the ans condition do not)
S4 = ["s4_v9c_chat"] + [f"s4_v9_{s}" for s in ("abc", "shift", "cand", "cand2", "broad")]
two = [q for q in orig if q["run"] in S4]
votes2 = {run: {r["id"]: r["layer_votes"] for r in map(json.loads, open(f"runs/e52_draw2_{run}/results.jsonl"))} for run in S4}
draw2 = [q | {"votes": votes2[q["run"]][q["id"]]} for q in two]
out["draws"] = {"n": len(two), "pass": {name: [int(score(two, lu).sum()), int(score(draw2, lu).sum())] for name, lu in LINEUPS.items()}}
print(f"\n{bold}orig, the {len(two)} questions with two judge draws: passed on draw 1, draw 2 (difference from v10){endc}")
for name, (a, b) in out["draws"]["pass"].items(): print(f"{name:56s} {a:5d} ({a - out['draws']['pass']['v10'][0]:+4d})   {b:5d} ({b - out['draws']['pass']['v10'][1]:+4d})")

#%% every subset of a route's lines: questions passed in each condition, and the best subset chosen on one half of the questions and scored on the other
rng = np.random.default_rng(0)
out["subsets"] = {}
for route, lines in V10.items():
    qs = {c: [q for q in POOL[c] if q["route"] == route] for c in POOL}
    subs = [s for k in range(1, len(lines) + 1) for s in itertools.combinations(lines, k)]
    P = {c: np.array([[passed(q["votes"], q["gold"], s) for q in qs[c]] for s in subs]) for c in POOL}  # [subset, question]
    rate = {c: P[c].mean(1) if len(qs[c]) else np.zeros(len(subs)) for c in POOL}
    both = (rate["orig"] + rate["ans"]) / 2 if len(qs["ans"]) else rate["orig"]
    v10 = subs.index(lines)
    print(f"\n{bold}{route}: {len(subs)} subsets of {lines}; orig {len(qs['orig'])} questions, ans {len(qs['ans'])}{endc}")
    rows = []
    for key, name in ((rate["orig"], "best on orig"), (rate["ans"], "best on ans"), (both, "best on the mean of the two")):
        for i in np.argsort(-key)[:4]:
            rows.append({"by": name, "lines": subs[i], "orig": int(P["orig"][i].sum()), "ans": int(P["ans"][i].sum())})
            print(f"  {name:28s} {str(subs[i]):44s} orig {P['orig'][i].sum():5d} ({rate['orig'][i]:.3f})   ans {P['ans'][i].sum():5d} ({rate['ans'][i]:.3f})")
    print(f"  {'v10':28s} {str(lines):44s} orig {P['orig'][v10].sum():5d} ({rate['orig'][v10]:.3f})   ans {P['ans'][v10].sum():5d} ({rate['ans'][v10]:.3f})")
    cf = {c: [] for c in POOL}  # cross-fit: the subset with the best mean rate on a random half, scored on the other half, 200 splits
    for _ in range(200):
        half = {c: rng.random(len(qs[c])) < 0.5 for c in POOL}
        fit = sum(P[c][:, half[c]].mean(1) for c in POOL if len(qs[c]))
        i = int(np.argmax(fit))
        for c in POOL:
            if len(qs[c]): cf[c].append(P[c][i][~half[c]].mean() - P[c][v10][~half[c]].mean())
    cfm = {c: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for c, v in cf.items() if v}
    print(f"  {gray}cross-fit gain of the chosen subset over v10 on the held-out half (mean, 2.5%, 97.5% over 200 splits): " + ", ".join(f"{c} {m:+.3f} ({a:+.3f} to {b:+.3f})" for c, (m, a, b) in cfm.items()) + endc)
    out["subsets"][route] = {"rows": rows, "v10": {"orig": int(P["orig"][v10].sum()), "ans": int(P["ans"][v10].sum())}, "n": {c: len(qs[c]) for c in POOL}, "crossfit": cfm}
os.makedirs("runs/e88", exist_ok=True)
json.dump(out, open("runs/e88/lineups.json", "w"), indent=1)
