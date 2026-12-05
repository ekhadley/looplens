#%% E89: what looped-lens-challenge/submission_d1_chatgen (v11m with chat prompts read by gen 44 alone) scores on the local sets, from v11m's own NDIF readouts.
#   python e89_diag.py [judge] [run ...]      judge: luna-table (default) or gpt-6-luna; runs: harness runs of v11m (default: every runs/*_v11m), the table goes to runs/e89_diag_<judge>[_<runs>].json
# A chat-route question of v11m has the lines 26, 29, 37, 38, 39, 40, 44; the diagnostic keeps its line 44. Plain and sum questions are unchanged.
# Both entries are judged here with the same judge -> runs/e89_diag/<judge>/<run>_{v11m,d1}/ and a table by family: n, chat questions, v11m, the diagnostic.
import glob
import sys

from mechtools import *

from utils import TableJudge, data
from lens_eval.run import evaluate

JUDGE = sys.argv[1] if len(sys.argv) > 1 else "luna-table"
CHAT = [26, 29, 37, 38, 39, 40, 44]
RUNS = sys.argv[2:] or sorted(os.path.basename(d) for d in glob.glob("runs/*_v11m") if "smoke" not in d and "time" not in d)
cells = {}
for run in RUNS:
    qs = data.read_questions(f"runs/{run}/rows.jsonl")
    subs = [json.loads(l) for l in open(f"runs/{run}/out/readouts.jsonl")]
    chat = {s["id"] for s in subs if [x["layer"] for x in s["readouts"]] == CHAT}
    d1 = [s | {"readouts": [x for x in s["readouts"] if x["layer"] == 44]} if s["id"] in chat else s for s in subs]
    res = {}
    for tag, ss in (("v11m", subs), ("d1", d1)):
        out = f"runs/e89_diag/{JUDGE}/{run}_{tag}"
        os.makedirs(out, exist_ok=True)
        evaluate(ss, name=f"{run}_{tag}", model=JUDGE, judge=TableJudge() if JUDGE == "luna-table" else None, questions=qs, out_dir=out)
        res[tag] = {r["id"]: bool(r["pass"]) for r in map(json.loads, open(f"{out}/results.jsonl"))}
    for i, q in qs.items():
        c = cells.setdefault(q["family"], {"n": 0, "chat": 0, "v11m": 0, "d1": 0, "v11m_chat": 0, "d1_chat": 0})
        c["n"] += 1; c["chat"] += i in chat; c["v11m"] += res["v11m"][i]; c["d1"] += res["d1"][i]
        if i in chat: c["v11m_chat"] += res["v11m"][i]; c["d1_chat"] += res["d1"][i]
json.dump(cells, open(f"runs/e89_diag_{JUDGE}{'_' * bool(sys.argv[2:]) + '_'.join(sys.argv[2:])}.json", "w"), indent=1)
print(f"{bold}{'family':11s} {'n':>4s} {'chat':>4s} {'v11m':>6s} {'d1':>6s}   on its chat questions: v11m, d1{endc}")
for f, c in cells.items():
    print(f"{f:11s} {c['n']:4d} {c['chat']:4d} {c['v11m'] / c['n']:6.2f} {c['d1'] / c['n']:6.2f}   " + (f"{c['v11m_chat'] / c['chat']:.2f} {c['d1_chat'] / c['chat']:.2f}" if c["chat"] else ""))
