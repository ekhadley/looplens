#%% E89: which local families have dataset D's profile over the entries with a D row on the board.
#   python e89_dfit.py
# D rows: the starter 0.25, v5 0.46, v10 0.67, v11cut 0.67, v11m 0.68. A family's rates for the same entries come from runs/e50/fingerprint.json (starter, v5; all golds, luna),
# runs/e84_score.json (starter, v5 on E84's families; one-token golds), v10's and v11m's NDIF runs (all golds, luna) and runs/e87/score_gpt-6-luna_cut_rsg-r16_all.json (v11cut; one-token golds).
# Prints each family's rates, its mean absolute error against D's rows, and the error of its differences (v10 - v5, v11m - v10, v11cut - v10), which do not depend on a family's level.
import glob

from mechtools import *

D = {"starter": 0.25, "v5": 0.46, "v10": 0.67, "v11cut": 0.67, "v11m": 0.68}
V10 = ["s4_v9_abc", "s4_v9_broad", "s4_v9_shift", "s4_v9_cand", "s4_v9_cand2", "s4_v9c_chat", "e84_v10", "e84p_v10", "evr_um_v10", "evr_umgen_v10", "e62_v10"]
V11M = [os.path.basename(d) for d in glob.glob("runs/*_v11m") if "smoke" not in d and "time" not in d]
RENAME = {"readout": "clean-Bmix", "multihop": "clean-hop"}

def ndif(runs: list) -> dict:
    """{family: [passes, n]} over harness runs, each question once."""
    out, seen = {}, set()
    for run in runs:
        fam = {json.loads(l)["id"]: json.loads(l)["family"] for l in open(f"runs/{run}/rows.jsonl")}
        for r in map(json.loads, open(f"runs/{run}/results.jsonl")):
            if r["id"] in seen: continue
            seen.add(r["id"])
            c = out.setdefault(RENAME.get(fam[r["id"]], fam[r["id"]]), [0, 0])
            c[0] += bool(r["pass"]); c[1] += 1
    return out

fp, e84, cut = json.load(open("runs/e50/fingerprint.json"))["cell"], json.load(open("runs/e84_score.json"))["entries"], json.load(open("runs/e87/score_gpt-6-luna_cut_rsg-r16_all.json"))
v10, v11m = ndif(V10), ndif(V11M)
rates = {}
for f in sorted(set(fp) | set(v10)):
    r = {}
    for e in ("starter", "v5"):
        if e in fp.get(f, {}): r[e] = fp[f][e][0] / fp[f][e][1]
        elif f in e84[e]["rates"]: r[e] = e84[e]["rates"][f]
    if f in v10: r["v10"] = v10[f][0] / v10[f][1]
    if f in v11m: r["v11m"] = v11m[f][0] / v11m[f][1]
    g = {"clean-Bmix": "readout", "clean-hop": "multihop"}.get(f, f)
    if g in cut and "v10" in r: r["v11cut"] = r["v10"] + (cut[g]["rsg-r16"] - cut[g]["v10"]) / cut[g]["n"]  # the cut's change on one-token golds, added to v10's rate
    rates[f] = r | {"n": (v10.get(f) or [0, fp.get(f, {}).get("v5", [0, 0])[1]])[1]}
DIFFS = [("v10", "v5"), ("v11m", "v10"), ("v11cut", "v10")]
rows = []
for f, r in rates.items():
    have = [e for e in D if e in r]
    if len(have) < 3: continue
    mae = float(np.mean([abs(r[e] - D[e]) for e in have]))
    dd = [abs((r[a] - r[b]) - (D[a] - D[b])) for a, b in DIFFS if a in r and b in r]
    rows.append((mae, f, r, float(np.mean(dd)) if dd else float("nan")))
print(f"{bold}{'family':12s} {'n':>4s} " + " ".join(f"{e:>7s}" for e in D) + f" {'MAE':>6s} {'diffs':>6s}{endc}")
print(f"{cyan}{'D':12s} {100:4d} " + " ".join(f"{D[e]:7.2f}" for e in D) + endc)
for mae, f, r, dd in sorted(rows):
    print(f"{f:12s} {r['n']:4d} " + " ".join(f"{r[e]:7.2f}" if e in r else f"{'':7s}" for e in D) + f" {mae:6.3f} {dd:6.3f}")
json.dump({"D": D, "rates": rates}, open("runs/e89_dfit.json", "w"), indent=1)
