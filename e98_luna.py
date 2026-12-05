#%% E98: key lineups judged by gpt-6-luna on the held-out kinds (transl, pattern, scene) and the rhyme families (g-poem, poem as built). Paid.
#   python e98_luna.py <lineup> ...     lineup names: <reader> <first>-<last> (reader: a readout file stem of runs/e98/box or runs/e98/lines, e.g. "rsg-r16 37-41")
# Judged into runs/e98/luna/<lineup>/ (the leaderboard's evaluate; calls cached there). Prints passes per family and the count of judge_failed rows.
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import data
from lens_eval.run import evaluate

FAMS = ["e98-transl", "e98-pattern", "e98-scene", "g-poem", "poem"]
qs = {i: q for s in ("e98", "e98_rhyme") for i, q in data.read_questions(f"data/{s}.jsonl").items() if q["family"] in FAMS}
for name in sys.argv[1:]:
    reader, span = name.rsplit(" ", 1)
    a, b = map(int, span.split("-"))
    tokens = {}
    for s in ("e98", "e98_rhyme"):
        for d in ("box", "lines"):
            p = f"runs/e98/{d}/{s}_{reader}_tokens.json"
            if os.path.exists(p): tokens |= json.load(open(p))
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": tokens[i][str(v)]} for v in range(a, b + 1)]} for i in qs]
    out = f"runs/e98/luna/{name.replace(' ', '_')}"
    card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model="gpt-6-luna", judge=None, questions=qs, out_dir=out).result()
    res = [r for r in map(json.loads, open(f"{out}/results.jsonl"))]
    failed = sum(r.get("status") == "judge_failed" for r in res)
    by = defaultdict(list)
    for r in res: by[qs[r["id"]]["family"]].append(bool(r["pass"]))
    print(f"{cyan}{name}{endc}: " + ", ".join(f"{f} {sum(by[f])}/{len(by[f])} ({np.mean(by[f]):.2f})" for f in FAMS) + f"; {card['run']['judge_calls_made']} calls" + f"{red}, {failed} judge_failed{endc}" * bool(failed), flush=True)
