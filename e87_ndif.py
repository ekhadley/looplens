#%% E87: a harness run of an entry on NDIF (runs/<name>, made and run with harness.py) judged with gpt-6-luna and compared per family with v10's NDIF runs of the same questions.
#   python e87_ndif.py <harness run name>
# harness.py judge names a question's route by the visits of its readout, which fails for an entry whose chat and sum routes read the same visits (the cut lineup); this does not name routes.
import sys
from collections import Counter

from mechtools import *

from utils import data
from lens_eval.run import evaluate

D = f"runs/{sys.argv[1]}"
qs = data.read_questions(f"{D}/rows.jsonl")
subs = [json.loads(l) for l in open(f"{D}/out/readouts.jsonl")]
print("visits per readout:", dict(Counter(",".join(str(x["layer"]) for x in s["readouts"]) for s in subs)))
evaluate(subs, name=sys.argv[1], model="gpt-6-luna", questions=qs, out_dir=D)
res = {r["id"]: r for r in map(json.loads, open(f"{D}/results.jsonl"))}
V10 = ["s4_v9_abc", "s4_v9_broad", "s4_v9_shift", "s4_v9_cand", "s4_v9_cand2", "s4_v9c_chat", "e84_v10", "e84p_v10", "evr_um_v10", "evr_umgen_v10", "e62_v10"]
old = {r["id"]: r["pass"] for run in V10 for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
for f in dict.fromkeys(q["family"] for q in qs.values()):
    ids = [i for i, q in qs.items() if q["family"] == f]
    print(f"{f:11s} n {len(ids):4d}  this entry {sum(bool(res[i]['pass']) for i in ids):4d}  v10 {sum(bool(old[i]) for i in ids):4d}  gained {sum(bool(res[i]['pass']) and not old[i] for i in ids)}  lost {sum(bool(old[i]) and not res[i]['pass'] for i in ids)}  judge failed {sum(res[i].get('status') == 'judge_failed' for i in ids)}")
