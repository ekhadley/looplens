#%% E99: what v11m would score per family with some of its lines removed, from its NDIF runs judged with gpt-6-luna (runs/*_v11m/results.jsonl holds each line's vote).
#   python e99_cuts.py
# A question's route is known from the visits it reports: chat 26, 29, 37-40, 44; plain 12, 24, 26, 29, 36, 37-40, 44; sum 37-40, 44. A cut keeps some of a route's lines; a question passes when
# the gold has strictly more of the kept lines' votes than any other option (the leaderboard's rule). Prints, per family and route: n, v11m, each line's rate of voting for the gold, each cut.
# -> runs/e99_cuts.json
import glob
from collections import Counter

from mechtools import *

ROUTES = {"chat": [26, 29, 37, 38, 39, 40, 44], "plain": [12, 24, 26, 29, 36, 37, 38, 39, 40, 44], "sum": [37, 38, 39, 40, 44]}
CUTS = {  # per route, {cut name: the lines kept}
    "plain": {"stored": [12, 24, 36, 44], "restart": [26, 29, 37, 38, 39, 40], "mid": [12, 24, 36], "g44": [44], "rsg": [37, 38], "rsn": [39, 40], "rsp": [26, 29], "no44": [12, 24, 26, 29, 36, 37, 38, 39, 40]},
    "sum": {"stored": [44], "restart": [37, 38, 39, 40]},
    "chat": {"stored": [44], "restart": [26, 29, 37, 38, 39, 40], "rsg": [37, 38], "rsn": [39, 40], "rsp": [26, 29]},
}
RUNS = sorted(os.path.basename(d) for d in glob.glob("runs/*_v11m") if "smoke" not in d and "time" not in d)

def passes(votes: dict, gold: str, keep: list) -> bool:
    c = Counter(v for l, v in votes.items() if int(l) in keep)
    return c[gold] > 0 and all(c[gold] > n for o, n in c.items() if o != gold)

cells = {}
for run in RUNS:
    fam = {q["id"]: q["family"] for q in map(json.loads, open(f"runs/{run}/rows.jsonl"))}
    route = {s["id"]: next(r for r, ls in ROUTES.items() if ls == [x["layer"] for x in s["readouts"]]) for s in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))}
    for r in map(json.loads, open(f"runs/{run}/results.jsonl")):
        assert r["status"] == "judged", r
        c = cells.setdefault((fam[r["id"]], route[r["id"]]), Counter())
        v, g = r.get("layer_votes") or {}, r["correct_option"]
        c["n"] += 1; c["v11m"] += bool(r["pass"])
        for l in ROUTES[route[r["id"]]]: c[f"L{l}"] += v.get(str(l)) == g; c[f"W{l}"] += str(l) in v and v[str(l)] != g
        for name, keep in CUTS[route[r["id"]]].items(): c[name] += passes(v, g, keep)
json.dump({f"{f}|{r}": dict(c) for (f, r), c in cells.items()}, open("runs/e99_cuts.json", "w"), indent=1)
for route in ("plain", "sum", "chat"):
    print(f"\n{bold}{route} route{endc}   per line: share of questions where the line votes for the gold (and, after the slash, for a wrong option)")
    print(f"{'family':13s} {'n':>4s} {'v11m':>5s} | " + " ".join(f"{l:>9d}" for l in ROUTES[route]) + " | " + " ".join(f"{k:>7s}" for k in CUTS[route]))
    for (f, r), c in sorted(cells.items(), key=lambda x: x[1]["v11m"] / x[1]["n"]):
        if r != route or c["n"] < 15: continue
        print(f"{f:13s} {c['n']:4d} {c['v11m'] / c['n']:5.2f} | " + " ".join(f"{c[f'L{l}'] / c['n']:4.2f}/{c[f'W{l}'] / c['n']:4.2f}" for l in ROUTES[route]) + " | " + " ".join(f"{c[k] / c['n']:7.2f}" for k in CUTS[route]))
