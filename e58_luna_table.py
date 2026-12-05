#%% E58: gpt-6-luna results of e58_test.py luna, per family, with paired bootstrap intervals against logit 43-46. python e58_luna_table.py <draw> <target|nexttok>
import sys
from glob import glob

from mechtools import *

from e58_test import QS, family

draw, which = sys.argv[1], sys.argv[2]
fam = {i: family(s, q) for s, qs in QS.items() for i, q in qs.items()}
R = defaultdict(dict)  # lineup slug -> {id: pass}
for d in glob(f"runs/e58_luna{draw}_*_{which}_*"):
    slug = d.split(f"_{which}_", 1)[1]
    R[slug] |= {r["id"]: r["pass"] for r in map(json.loads, open(f"{d}/results.jsonl"))}
fams = list(dict.fromkeys(f for i, f in fam.items() if i in R["logit_43-46"]))
rng = np.random.default_rng(0)
print(f"{'lineup':28s} " + " ".join(f"{f:>16s}" for f in fams))
out = {}
for slug, res in R.items():
    cells = []
    for f in fams:
        ids = [i for i in res if fam[i] == f]
        a, b = np.array([R["logit_43-46"][i] for i in ids], float), np.array([res[i] for i in ids], float)
        boot = [(b[k] - a[k]).mean() for k in rng.integers(0, len(ids), (4000, len(ids)))]
        lo, hi = np.percentile(boot, [2.5, 97.5])
        out.setdefault(slug, {})[f] = {"pass": int(b.sum()), "n": len(ids), "diff": float(b.mean() - a.mean()), "ci95": [float(lo), float(hi)]}
        cells.append(f"{int(b.sum()):>3d}/{len(ids):<3d}{b.mean() - a.mean():+.2f}" + (f"[{lo:+.2f},{hi:+.2f}]" if slug != "logit_43-46" else ""))
    print(f"{slug:28s} " + " | ".join(cells))
json.dump(out, open(f"runs/e58_test/luna{draw}_{which}.json", "w"), indent=1)
