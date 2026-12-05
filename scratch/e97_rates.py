# E97: per-family line pass rates (the line votes gold, luna table) from runs/e97/votes.npz, for chosen lenses and visits. python scratch/e97_rates.py <position 0|1> <visits> <lens> ...
import json, sys
import numpy as np
EV = [json.loads(l) for l in open("data/e97_eval.jsonl")]
QS = {}
for run in dict.fromkeys(q["run"] for q in EV): QS |= {q["id"]: q for q in map(json.loads, open(f"runs/{run}/rows.jsonl"))}
GOLD = np.array([QS[q["id"]]["options"].index(QS[q["id"]]["intermediate"]) for q in EV])
FAM = np.array([q["family"] for q in EV])
z = np.load("runs/e97/votes.npz"); V, lenses = z["V"], list(z["lenses"])
p, visits, names = int(sys.argv[1]), [int(x) for x in sys.argv[2].split(",")], sys.argv[3:]
WEAK = ["g-poem", "poem", "rba", "assoc", "g-emo", "g-lang", "g-user", "um", "kc", "mlh", "typoh", "mlt", "sc-chat"]
GUARD = ["readout", "multihop", "arith2-eq", "broad", "g-held"]
E92 = ["e92-emoji", "e92-taller", "e92-convert", "e92-speaker", "e92-rhyme", "e92-food", "e92-weather"]
cols = [(n, v) for v in visits for n in names]
print(f"{'family':12s} {'n':>4s} " + " ".join(f"{n[:9]}@{v}".rjust(13) for n, v in cols))
for f in WEAK + ["(weak mean)"] + GUARD + E92 + ["(e92 mean)"]:
    if f.startswith("("):
        fs = WEAK if "weak" in f else E92
        print(f"{f:12s} {'':>4s} " + " ".join(f"{np.mean([(V[FAM == g, lenses.index(n), v, p] == GOLD[FAM == g]).mean() for g in fs]):13.3f}" for n, v in cols)); continue
    m = FAM == f
    print(f"{f:12s} {m.sum():4d} " + " ".join(f"{(V[m, lenses.index(n), v, p] == GOLD[m]).mean():13.3f}" for n, v in cols))
