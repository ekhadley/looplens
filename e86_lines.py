#%% E86: which of v10's lines win E84's families, from the stored per-line votes of its harness runs (gpt-6-luna, one draw; no new run).
#   python e86_lines.py    -> runs/e86/lines.json and a table per family
# A line is a restart line (rsg, visits 37 to 40: the state is edited there and the model's later layers run) or a stored-state line (gen: a trained lens on the state entering the visit).
# "restart alone" and "stored alone" recompute the vote with the other kind of line left out. The judge saw every line, so these are approximations.
import json
from collections import Counter, defaultdict

from mechtools import *

from e84_check import n_sp

RUNS = ["evr_um_v10", "evr_umgen_v10", "e84_v10", "e84p_v10"]
RESTART = {"37", "38", "39", "40"}

def passed(votes: dict, gold: str, keep) -> bool:
    c = Counter(o for v, o in votes.items() if keep(v))
    return c[gold] > max([n for o, n in c.items() if o != gold], default=0)

cell = defaultdict(lambda: defaultdict(list))
for run in RUNS:
    gold = {q["id"]: q["intermediate"] for q in map(json.loads, open(f"runs/{run}/rows.jsonl"))}
    route = {r["id"]: r["route"] for r in map(json.loads, open(f"runs/{run}/table.jsonl"))}
    lines = {r["id"]: [str(x["layer"]) for x in r["readouts"]] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))} if os.path.exists(f"runs/{run}/out/readouts.jsonl") else None
    for r in map(json.loads, open(f"runs/{run}/results.jsonl")):
        if n_sp(gold[r["id"]]) != 1: continue
        assert r["status"] == "judged", r
        v, g, c = r["layer_votes"], r["correct_option"], cell[r["family"]]
        c["route"].append(route[r["id"]])
        c["pass"].append(r["pass"])
        c["restart alone"].append(passed(v, g, lambda x: x in RESTART))
        c["stored alone"].append(passed(v, g, lambda x: x not in RESTART))
        c["restart gold"].append(sum(v.get(x) == g for x in RESTART))
        c["stored gold"].append(sum(o == g for x, o in v.items() if x not in RESTART))
        c["restart wrong"].append(sum(x in v and v[x] != g for x in RESTART))
        c["stored wrong"].append(sum(o != g for x, o in v.items() if x not in RESTART))
        for x, o in v.items(): c[f"line {x}"].append(o == g)
out = {}
print(f"{bold}{'family':8s} {'n':>4s} {'route':>10s} {'pass':>5s} {'restart alone':>14s} {'stored alone':>13s} {'pass, no stored line names gold':>32s} {'fail, no line names gold':>25s} {'gold lines of 4 restart':>24s} {'gold stored lines':>18s} {'wrong restart':>14s} {'wrong stored':>13s}{endc}")
for f, c in cell.items():
    n, p = len(c["pass"]), np.array(c["pass"])
    rg, sg = np.array(c["restart gold"]), np.array(c["stored gold"])
    out[f] = {"n": n, "routes": dict(Counter(c["route"])), "pass": int(p.sum()), "restart_alone": int(sum(c["restart alone"])), "stored_alone": int(sum(c["stored alone"])), "pass_no_stored_gold": int((p & (sg == 0)).sum()), "pass_no_restart_gold": int((p & (rg == 0)).sum()),
              "fail_no_gold_line": int((~p & (rg + sg == 0)).sum()), "fail_outvoted": int((~p & (rg + sg > 0)).sum()), "restart_gold_lines": float(rg.mean()), "stored_gold_lines": float(sg.mean()), "restart_wrong_lines": float(np.mean(c["restart wrong"])), "stored_wrong_lines": float(np.mean(c["stored wrong"])),
              "line_gold": {k[5:]: int(sum(v)) for k, v in sorted(c.items()) if k.startswith("line ")}}
    o = out[f]
    print(f"{f:8s} {n:4d} {','.join(o['routes']):>10s} {o['pass']:5d} {o['restart_alone']:14d} {o['stored_alone']:13d} {o['pass_no_stored_gold']:32d} {o['fail_no_gold_line']:25d} {o['restart_gold_lines']:24.2f} {o['stored_gold_lines']:18.2f} {o['restart_wrong_lines']:14.2f} {o['stored_wrong_lines']:13.2f}   gold votes by line {o['line_gold']}")
json.dump(out, open("runs/e86/lines.json", "w"), indent=1)
