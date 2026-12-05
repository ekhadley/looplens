#%% E78 test 2: the NDIF two-pass lines (runs/<run>/out/readouts.jsonl, labels 29 and 1029 from the TEST_ALL_LINES entry) against the box's: E66's 2-pass output at every
# position (runs/e66/passes_<set>.json) and E75's read-position-only patch (runs/e75/patch_<set>.json). Top-1 agreement and mean top-10 overlap.
#   python e78_check.py <run>
import sys

from mechtools import *

jl = lambda path: [json.loads(l) for l in open(path)]
run = sys.argv[1]
got = {x["id"]: {str(r["layer"]): r["tokens"] for r in x["readouts"]} for x in jl(f"runs/{run}/out/readouts.jsonl")}
src = {q["id"]: ("e62_chain" if q["family"].startswith("sc-") else "broad" if q["family"] == "broad" else "arith2" if q["family"].startswith("arith2") else "clean") for q in jl(f"runs/{run}/rows.jsonl")}
box = {}
for f in set(src.values()):
    E, P = json.load(open(f"runs/e66/passes_{f}.json")), json.load(open(f"runs/e75/patch_{f}.json"))
    box |= {i: ([x for x, _ in E[i]["2"]["out"]], [x for x, _ in P[i]["rp2"]]) for i in src if src[i] == f}
out = {}
for name, label, k in [("every position (29) vs E66 2-pass", "29", 0), ("read position (1029) vs E75 rp2", "1029", 1)]:
    for group, ids in [("all", list(got)), ("e62", [i for i in got if src[i] == "e62_chain"]), ("other", [i for i in got if src[i] != "e62_chain"])]:
        top1 = np.mean([got[i][label][0] == box[i][k][0] for i in ids])
        ov = np.mean([len(set(got[i][label]) & set(box[i][k])) for i in ids])
        out[f"{name} | {group}"] = {"n": len(ids), "top1": round(float(top1), 3), "top10_overlap": round(float(ov), 2)}
        print(f"{name:36s} {group:6s} n={len(ids):3d} top-1 {top1:.2f}, top-10 overlap {ov:.2f}")
json.dump(out, open(f"runs/e78/check_{run}.json", "w"), indent=1)
