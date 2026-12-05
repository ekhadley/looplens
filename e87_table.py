#%% E87: one table from e87_score.py's files (runs/e87/score_<judge>[_<lineup>]_rsg-r16-<reader>_<sets>.json): a reader against v10's reader, under the full and the cut lineup.
#   python e87_table.py <judge> <reader>
# Columns: v10 on NDIF, v10's reader put back (full lineup), then v10's reader with the cut lineup, the reader with the full lineup and the reader with the cut lineup. One-token golds.
import glob
import sys

from mechtools import *

JUDGE, R = sys.argv[1], sys.argv[2]
HELD = json.load(open("runs/e51_score_one.json"))["HELD"]
NEW = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-art", "g-mlt", "g-held", "g-poem"]
GUARD = ["arith2-eq", "readout", "multihop", "broad"]
cells = {L: {} for L in ("full", "cut")}
for L in cells:
    for f in glob.glob(f"runs/e87/score_{JUDGE}{'' if L == 'full' else '_cut'}_rsg-r16-{R}_*.json"): cells[L] |= json.load(open(f))
fams = [f for f in cells["full"] if f in cells["cut"]]
cols = [("v10 ndif", "full", "v10"), ("v10 sim", "full", "rsg-r16"), ("v10 cut", "cut", "rsg-r16"), (R[-9:], "full", R), (R[-9:] + " cut", "cut", R)]
print(f"{bold}{'family':13s} {'n':>4s} " + " ".join(f"{c[0]:>13s}" for c in cols) + endc)
for f in fams: print(f"{f:13s} {cells['full'][f]['n']:4d} " + " ".join(f"{cells[L][f][k]:13d}" for _, L, k in cols))
rate = lambda L, k, fs: float(np.mean([cells[L][f][k] / cells[L][f]["n"] for f in fs]))
groups = [("S_one", [f for f in HELD if f in fams]), ("S_new", [f for f in NEW if f in fams]), ("ans", [f for f in fams if f.startswith("ans:")] + [f for f in fams if f.startswith("sc-")])]
for name, fs in groups:
    print(f"{cyan}{name:13s} {len(fs):4d} " + " ".join(f"{rate(L, k, fs):13.3f}" for _, L, k in cols) + endc)
print(f"{cyan}{'mean S':13s} {'':4s} " + " ".join(f"{(rate(L, k, groups[0][1]) + rate(L, k, groups[1][1])) / 2:13.3f}" for _, L, k in cols) + endc)
print(f"{'guards':13s} {sum(cells['full'][f]['n'] for f in GUARD):4d} " + " ".join(f"{sum(cells[L][f][k] for f in GUARD):13d}" for _, L, k in cols))
worst = lambda L: min(((cells[L][f][R] - cells[L][f]["rsg-r16"]) / cells[L][f]["n"], f) for f in fams if cells[L][f]["n"] >= 15)
print(f"largest family loss against v10's reader in the same lineup: full {worst('full')[1]} {worst('full')[0]:+.2f}, cut {worst('cut')[1]} {worst('cut')[0]:+.2f}")
