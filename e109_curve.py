#%% E109: the kinds curve's table, from the box's training logs (runs/e109_dl/e109/box/e109-<run>-r16.json, downloaded from eekay/looplens-acts e109/box) and runs/e109/plan.json (e109_plan.py).
#   python e109_curve.py    -> runs/e109/curve.json and printed tables; runs whose log is not there yet are left out
# A log holds, per epoch (0 is no edit), each kind's held-out gold-vote rate at visits 26 and 38. Per visit the epoch is the one the trainer kept (the best mean over the run's trained
# kinds); a unit's rate is the mean over its kinds and the two visits.
from mechtools import *

D = "runs/e109_dl/e109/box"
PLAN = json.load(open("runs/e109/plan.json"))
UNITS, RUNS = PLAN["units"], PLAN["runs"]
X = {"x: E92's 7 test kinds": [f"x-{k}" for k in ("emoji", "taller", "convert", "rhyme", "speaker", "food", "weather")], "x: rhymes": ["x-g-poem", "x-poem"], "x: pattern": ["x-pattern"], "x: transl, scene": ["x-transl", "x-scene"]}
HARD = ["sums", "plans", "poem", "hop"]
R = {}  # run -> {"rate": {kind: rate at the kept epochs}, "none": {kind: rate with no edit}, "epochs": [per epoch, {kind: rate}], "kept": [epoch per visit]}
for name, r in RUNS.items():
    f = f"{D}/{name}-r16.json"
    if not os.path.exists(f): continue
    log = json.load(open(f))["log"]
    trained = [k for u in r["units"] for k in UNITS[u]]
    ep = [int(np.argmax([np.mean([e["plain"][k][j] for k in trained]) for e in log])) for j in range(2)]
    R[name] = {"rate": {k: float(np.mean([log[ep[j]]["plain"][k][j] for j in range(2)])) for k in log[0]["plain"]}, "none": {k: float(np.mean(log[0]["plain"][k])) for k in log[0]["plain"]},
               "epochs": [{k: float(np.mean(v)) for k, v in e["plain"].items()} for e in log], "kept": ep}
print(f"{len(R)} of {len(RUNS)} runs: {list(R)}")
m = lambda d, kinds: float(np.mean([d[k] for k in kinds]))
unit = lambda d, units: float(np.mean([m(d, UNITS[u]) for u in units]))

out = {"orderings": {}, "x": {}, "epochs": {}}
for o in range(4):
    names = [n for n in R if RUNS[n]["ordering"] == o]
    if not names: continue
    test, order = RUNS[names[0]]["test"], RUNS[names[0]]["order"]
    rows = {u: {n[-2:]: unit(R[n]["rate"], [u]) for n in names} | {"no edit": unit(R[names[0]]["none"], [u])} for u in test}
    rows["held-out hard units"] = {n[-2:]: unit(R[n]["rate"], [u for u in test if u in HARD]) for n in names} | {"no edit": unit(R[names[0]]["none"], [u for u in test if u in HARD])}
    rows["held-out E92 kinds"] = {n[-2:]: unit(R[n]["rate"], [u for u in test if u not in HARD]) for n in names} | {"no edit": unit(R[names[0]]["none"], [u for u in test if u not in HARD])}
    rows |= {g: {n[-2:]: m(R[n]["rate"], ks) for n in names} | {"no edit": m(R[names[0]]["none"], ks)} for g, ks in X.items()}
    rows["trained units"] = {n[-2:]: unit(R[n]["rate"], RUNS[n]["units"]) for n in names}
    out["orderings"][o] = rows
    print(f"\n{bold}Ordering {o}: units trained, in order: {order}{endc}\n{'':24s}" + "".join(f"{c:>9s}" for c in ["no edit"] + [n[-2:] for n in names]))
    for g, row in rows.items(): print(f"{g:24s}" + "".join(f"{row[c]:9.2f}" if c in row else f"{'':9s}" for c in ["no edit"] + [n[-2:] for n in names]))
    out["epochs"][o] = {n[-2:]: [unit(e, test) for e in R[n]["epochs"]] for n in names}
    print(f"{gray}held-out units by epoch (0 to 4): " + "; ".join(f"{k}: " + " ".join(f"{v:.2f}" for v in vs) for k, vs in out["epochs"][o].items()) + f"; kept {[R[n]['kept'] for n in names]}{endc}")

print(f"\n{bold}Mean over the orderings that have the run{endc}\n{'':24s}" + "".join(f"{c:>9s}" for c in ["no edit", "01", "02", "04", "08", "15", "all 21"]))
for g in ["held-out hard units", "held-out E92 kinds"] + list(X):
    row = {c: float(np.mean([t[g][c] for t in out["orderings"].values() if c in t[g]])) for c in ["no edit", "01", "02", "04", "08", "15"] if any(c in t[g] for t in out["orderings"].values())}
    if "e109-all" in R and g in X: row["all 21"] = m(R["e109-all"]["rate"], X[g])
    out["x"][g] = row
    print(f"{g:24s}" + "".join(f"{row[c]:9.2f}" if c in row else f"{'':9s}" for c in ["no edit", "01", "02", "04", "08", "15", "all 21"]))
json.dump(out | {"runs": R}, open("runs/e109/curve.json", "w"), indent=1)
