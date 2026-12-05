#%% E48: v6 (submission_v6_plain, no restart lines) against v5 (submission_v5_rsa2) per family, paired on question ids, from the harness's table.jsonl files.
#   python e48_compare.py      prints the table and writes runs/e48_compare.json
import json
import re

from mechtools import *

PAIRS = {  # set: (v6 run, v5 run)
    "A": ("e48_A", "e48_v5A"), "B": ("e48_B", "e48_v5B"), "C": ("e48_C", "e48_v5C"),
    "broad": ("e48_broad", "broad_v5-rsa2_ndif"), "cand": ("e48_cand", "cand_v5-rsa2_ndif"), "cand2": ("e48_cand2", "cand2_v5"), "shift": ("e48_shift", "shift_v5"),
}
table = lambda name: {r["id"]: r for r in map(json.loads, open(f"runs/{name}/table.jsonl"))}

out = []
for s, (a, b) in PAIRS.items():
    if not os.path.exists(f"runs/{a}/table.jsonl"):
        print(f"{red}{s}: {a} not judged{endc}")
        continue
    t6, t5 = table(a), table(b)
    assert set(t6) <= set(t5), f"{s}: {len(set(t6) - set(t5))} v6 questions not in {b}"
    for fam in dict.fromkeys(r["family"] for r in t6.values()):
        ids = [i for i, r in t6.items() if r["family"] == fam]
        p6, p5 = sum(t6[i]["pass"] for i in ids), sum(t5[i]["pass"] for i in ids)
        only5, only6 = sum(t5[i]["pass"] and not t6[i]["pass"] for i in ids), sum(t6[i]["pass"] and not t5[i]["pass"] for i in ids)
        routes = dict(Counter(t6[i]["route"] for i in ids))
        out.append({"set": s, "family": fam, "n": len(ids), "v6": p6, "v5": p5, "v5_only": only5, "v6_only": only6, "v6_routes": routes, "v5_routes": dict(Counter(t5[i]["route"] for i in ids))})
        print(f"{s:6s} {fam:10s} n {len(ids):4d}  v6 {p6:4d}  v5 {p5:4d}  v5-only {only5:3d}  v6-only {only6:3d}  v6 routes {routes}")
json.dump(out, open("runs/e48_compare.json", "w"), indent=1)

#%% NDIF time per request of v6, from the harness logs: the last time shown in each QUEUED and RUNNING state (nnsight restarts its clock at each state)
secs = lambda s: sum(float(x[:-1]) * {"m": 60, "s": 1}[x[-1]] for x in s.split())
for s, (a, _) in PAIRS.items():
    if not os.path.exists(f"logs/h_{a}.log"):
        continue
    lines = [re.sub(r"\x1b\[K", "", l) for l in open(f"logs/h_{a}.log").read().replace("\r", "\n").split("\n")]
    last = {}
    for l in lines:
        m = re.search(r"\[(\w+)\] (QUEUED|RUNNING) +\(([\dms. ]+)\)", l)
        if m: last[m[1], m[2]] = secs(m[3])
    jobs = list(dict.fromkeys(j for j, _ in last))
    print(f"{s:6s} " + "  ".join(f"queue {last.get((j, 'QUEUED'), 0):.0f} s, run {last.get((j, 'RUNNING'), 0):.0f} s" for j in jobs) + f"  failed attempts {sum('REQUEST FAILED' in l for l in lines)}")
