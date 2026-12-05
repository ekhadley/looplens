#%% E54: the new entry against v5, paired per family (gpt-6-luna verdicts from harness.py judge), with route changes and how often the readouts are identical.
#   python e54_compare.py   -> runs/e54/compare.json
from mechtools import *

PAIRS = [("shift", "shift_v5", "e54_shift_g2"), ("shift (g3o)", "shift_v5", "e54_shift_g3o"), ("A", "e48_v5A", "e54_A_g2"), ("B", "e48_v5B", "e54_B_g2"), ("C", "e48_v5C", "e54_C_g2")]
table = lambda n: {r["id"]: r for r in map(json.loads, open(f"runs/{n}/table.jsonl"))}
reads = lambda n: {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{n}/out/readouts.jsonl"))}
out = {}
for label, a, b in PAIRS:
    if not os.path.exists(f"runs/{b}/table.jsonl"): print(f"{yellow}{b}: not judged yet{endc}"); continue
    ta, tb, ra, rb = table(a), table(b), reads(a), reads(b)
    assert set(ta) == set(tb), (a, b)
    print(f"{purple}{label}: {a} against {b}{endc}")
    for fam in sorted({r["family"] for r in ta.values()}):
        ids = [i for i in ta if ta[i]["family"] == fam]
        same_route = [i for i in ids if ta[i]["route"] == tb[i]["route"]]
        moved = Counter((ta[i]["route"], tb[i]["route"]) for i in ids if ta[i]["route"] != tb[i]["route"])
        top_same = np.mean([x["tokens"][0] == y["tokens"][0] for i in same_route for x, y in zip(ra[i], rb[i])]) if same_route else float("nan")
        d = dict(n=len(ids), v5=sum(ta[i]["pass"] for i in ids), new=sum(tb[i]["pass"] for i in ids), v5_only=sum(ta[i]["pass"] and not tb[i]["pass"] for i in ids), new_only=sum(tb[i]["pass"] and not ta[i]["pass"] for i in ids),
                 moved={f"{x}->{y}": n for (x, y), n in moved.items()}, moved_pass_v5=sum(ta[i]["pass"] for i in ids if ta[i]["route"] != tb[i]["route"]), moved_pass_new=sum(tb[i]["pass"] for i in ids if ta[i]["route"] != tb[i]["route"]), top1_same_on_same_route=top_same)
        out[f"{label}:{fam}"] = d
        print(f"  {fam:10} n {d['n']:3}  v5 {d['v5']:3}  new {d['new']:3}  v5-only {d['v5_only']:2}  new-only {d['new_only']:2}  moved {d['moved']} (pass v5 {d['moved_pass_v5']}, new {d['moved_pass_new']})  same-route top-1 equal {top_same:.3f}")
json.dump(out, open("runs/e54/compare.json", "w"), indent=1)
