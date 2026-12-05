#%% E107: the edit-visit and rank sweep's table, from the box's training logs (runs/e107_dl/e107/box/e107-<split>-<run>-r<rank>.json, downloaded from eekay/looplens-acts e107/box).
#   python e107_table.py    -> runs/e107/table.json and a printed table per question
# A log holds, per epoch (0 is no edit), each kind's held-out gold-vote rate per visit ("plain"), and on swapped batches the share of readouts that hold a gold token of the donor
# and of the host. Per visit the epoch is the one the trainer kept: the best mean over the kinds that run trained on.
# Split A leaves out the later-word and context kinds, split B the hidden-step kinds, so a kind left out of one split has a reader trained on it in the other, at the same visit and rank.
from mechtools import *

D = "runs/e107_dl/e107/box"
RUNS = {"v1": ([6, 11], [16]), "v2": ([14, 17, 18], [16]), "v3": ([20, 23, 26, 29], [16]), "v4": ([32, 35, 38, 41, 42, 44], [16]), "r1": ([29, 38], [0, 1, 4]), "r2": ([17], [0, 1, 4])}
E92A, E92B = ["alphafirst", "color", "heavier", "opposite", "place", "riddle", "seqnum", "unscramble"], ["animal", "count", "numfact", "pass", "pronoun", "row", "sport"]
GROUPS = {  # name -> (kinds, the split that leaves them out, or None for kinds that no run trains on)
    "planned words (plan, dplan, poem)": (["plan", "dplan", "poem"], "A"), "context latents (ctx)": (["ctx"], "A"), "E92 kinds, half a": (E92A, "A"),
    "sums (a2, a2c, wp, chain)": (["a2", "a2c", "wp", "chain"], "B"), "two-hop (hop)": (["hop"], "B"), "E92 kinds, half b": (E92B, "B"),
    "one-step (one, typo, multi)": (["one", "typo", "multi"], "both trained"),
    "x: E92's 7 test kinds": ([f"x-{k}" for k in ("emoji", "taller", "convert", "rhyme", "speaker", "food", "weather")], None), "x: pattern": (["x-pattern"], None),
    "x: rhymes (g-poem, poem)": (["x-g-poem", "x-poem"], None), "x: transl, scene": (["x-transl", "x-scene"], None),
}
R = {}  # (split, visit, rank) -> {"rate": {kind: rate at the kept epoch}, "none": {kind: rate with no edit}, "donor", "host": {kind: swap rates at the kept epoch}, "epoch", "trained": [kinds]}
for run, (visits, ranks) in RUNS.items():
    for split in "AB":
        for rank in ranks:
            f = f"{D}/e107-{split}-{run}-r{rank}.json"
            if not os.path.exists(f):
                print(f"{yellow}missing {f}{endc}")
                continue
            d = json.load(open(f))
            kinds = list(d["log"][0]["plain"])
            trained = [k for k in kinds if k not in d["cfg"]["drop"].split(",") and not k.startswith("x-")]
            for j, v in enumerate(visits):
                macro = [np.mean([e["plain"][k][j] for k in trained]) for e in d["log"]]
                ep = int(np.argmax(macro))
                e = d["log"][ep]
                R[split, v, rank] = {"rate": {k: e["plain"][k][j] for k in kinds}, "none": {k: d["log"][0]["plain"][k][j] for k in kinds}, "donor": {k: e["donor"][k][j] for k in kinds},
                                     "host": {k: e["host"][k][j] for k in kinds}, "epoch": ep, "trained": trained}
m = lambda r, key, kinds: float(np.mean([r[key][k] for k in kinds]))
other = {"A": "B", "B": "A"}

def rows(cells: list) -> dict:
    """Per group and (visit, rank) cell: the rate where the group is left out, where it is trained (the other split's reader), with no edit, and the share of the trained gain kept."""
    out = {}
    for g, (kinds, left) in GROUPS.items():
        out[g] = {}
        for v, rank in cells:
            if left in ("A", "B"):
                if (left, v, rank) not in R or (other[left], v, rank) not in R: continue
                lo, tr, no = m(R[left, v, rank], "rate", kinds), m(R[other[left], v, rank], "rate", kinds), m(R[left, v, rank], "none", kinds)
                out[g][f"{v}/r{rank}"] = {"left out": lo, "trained": tr, "no edit": no, "kept": (lo - no) / (tr - no) if tr - no > 0.05 else None}
            else:
                have = [s for s in "AB" if (s, v, rank) in R]
                if have: out[g][f"{v}/r{rank}"] = {f"split {s}": m(R[s, v, rank], "rate", kinds) for s in have} | {"no edit": m(R[have[0], v, rank], "none", kinds)}
    return out

def show(title: str, cells: list):
    T = rows(cells)
    names = [f"{v}/r{rank}" for v, rank in cells]
    print(f"\n{bold}{title}{endc}\n{'':36s} {'':10s}" + " ".join(f"{n.split('/')[0] if len({r for _, r in cells}) == 1 else n:>6s}" for n in names))
    for g, cols in T.items():
        for key in dict.fromkeys(k for c in cols.values() for k in c):
            if key == "no edit": continue
            vals = [cols.get(n, {}).get(key) for n in names]
            print(f"{g if key in ('left out', 'split A') or (key == 'split B' and 'split A' not in next(iter(cols.values()))) else '':36s} {key:10s}" + " ".join(f"{'':>6s}" if x is None else f"{x:6.2f}" for x in vals)
                  + (f"   {gray}no edit {np.mean([c['no edit'] for c in cols.values()]):.2f}{endc}" if key in ("left out", "split A") else ""))
    return T

V16 = sorted(v for (s, v, r) in R if r == 16 and s == "A")
out = {"by visit, rank 16": show("Rank 16 by edit visit: held-out gold-vote rate. 'left out': the reader never trained on the group; 'trained': the other split's reader, which did; 'kept': the share of the trained gain over no edit that the left-out reader keeps", [(v, 16) for v in V16])}
for v in (17, 29, 38):
    cells = [(v, r) for r in (0, 1, 4, 16) if ("A", v, r) in R or ("B", v, r) in R]
    out[f"by rank, visit {v}"] = show(f"Edit visit {v} by rank (0 is a trained vector alone)", cells)

print(f"\n{bold}Swap test at the kept epoch, rank 16: share of readouts that hold a gold token of the donor state's prompt / of the host prompt, mean over the kinds each split trained on{endc}")
out["swap"] = {}
for v in V16:
    cell = {s: (m(R[s, v, 16], "donor", R[s, v, 16]["trained"]), m(R[s, v, 16], "host", R[s, v, 16]["trained"])) for s in "AB" if (s, v, 16) in R}
    out["swap"][v] = cell
    print(f"visit {v:2d}  " + "   ".join(f"split {s}: donor {d:.2f} host {h:.2f}" for s, (d, h) in cell.items()) + f"   {gray}epochs kept {[R[s, v, 16]['epoch'] for s in cell]}{endc}")
os.makedirs("runs/e107", exist_ok=True)
json.dump({"table": out, "cells": {f"{s}/{v}/r{r}": c for (s, v, r), c in R.items()}}, open("runs/e107/table.json", "w"), indent=1)
