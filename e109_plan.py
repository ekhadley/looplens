#%% E109: the kinds curve's runs. A unit is a kind of training row, or a group of near-duplicate kinds (the four sum kinds, the two plan kinds, the three one-step kinds): 21 units.
#   python e109_plan.py    -> runs/e109/plan.json and scratch/e109_steps/<box>.txt
# Four orderings. Each holds 6 units out of every one of its runs (2 of sums, plans, poem and two-hop, each held out by two orderings, and 4 random E92 kinds) and puts the other 15 in a
# random order; its runs train on the first 1, 2, 4, 8 and 15 of them. One more run trains on all 21. Every run sees the same number of rows (bal=1 rows=5000, 4 epochs), spread evenly over
# its kinds, at edit visits 26 and 38, so the number of kinds is the only thing that differs along an ordering.
import random

from mechtools import *

E92 = ["alphafirst", "color", "heavier", "opposite", "place", "riddle", "seqnum", "unscramble", "animal", "count", "numfact", "pass", "pronoun", "row", "sport"]
UNITS = {"sums": ["a2", "a2c", "wp", "chain"], "plans": ["plan", "dplan"], "poem": ["poem"], "ctx": ["ctx"], "hop": ["hop"], "one-step": ["one", "typo", "multi"]} | {k: [k] for k in E92}
HARD = [("sums", "plans"), ("poem", "hop"), ("sums", "poem"), ("plans", "hop")]  # the hard units each ordering holds out
SIZES = [1, 2, 4, 8, 15]
ARGS = "lr=1e-3 tokens=240 nsel=120 bal=1 rows=5000 epochs=4"
kinds = lambda units: [k for u in units for k in UNITS[u]]
runs = {}
for o, hard in enumerate(HARD):
    rng = random.Random(o)
    test = list(hard) + rng.sample(E92, 4)
    order = [u for u in UNITS if u not in test]
    rng.shuffle(order)
    for n in SIZES: runs[f"e109-o{o}-k{n:02d}"] = {"ordering": o, "units": order[:n], "test": test, "order": order}
runs["e109-all"] = {"ordering": None, "units": list(UNITS), "test": [], "order": list(UNITS)}
for name, r in runs.items(): r["cmd"] = f"TRAIN=e107 VISITS=26,38 .venv/bin/python e101_box_restart.py train {name} {ARGS}" + (f" drop={','.join(k for k in kinds(UNITS) if k not in kinds(r['units']))}" if len(r["units"]) < len(UNITS) else "")
json.dump({"units": UNITS, "runs": runs}, open("runs/e109/plan.json", "w"), indent=1)
names = list(runs)
for b in range(7):  # 7 boxes, 3 runs each, the sizes of an ordering spread over boxes
    open(f"scratch/e109_steps/b{b}.txt", "w").write("".join(runs[n]["cmd"] + "\n" for n in names[b::7]))
for o in range(4): print(f"ordering {o}: held out {runs[f'e109-o{o}-k01']['test']}; trained in this order {runs[f'e109-o{o}-k01']['order']}")
