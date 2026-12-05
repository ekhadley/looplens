#%% E23 part 3: the starter and ink lines on arith2s and arith2t judged with gpt-6-luna, from the tokens e23_calib.py wrote. Small numbers come out as words too (" four"),
# which the luna table counts only when luna has judged the pair before, and these two lenses decide the fit at the renders without a trailing space.
#   python e23_calib_luna.py
import json

from mechtools import *

from utils import STARTER_VISITS, data
import lineups
from lineups import lines, score_lineup

ink_visits = [36, 43, 44, 45, 46]
for S in ["arith2s", "arith2t"]:
    QS = lineups.QS[S] = data.read_questions(f"data/{S}.jsonl")
    for src, visits in [("e23-starter", STARTER_VISITS), ("e23-ink", ink_visits)]:
        assert sorted(next(iter(lineups.readouts(src, S).values()))) == sorted(visits), src
        luna = score_lineup(lines(src, visits), S, f"e23_{S}_{src}_gpt-6-luna", judge_model="gpt-6-luna")
        table = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/e23_{S}_{src}_luna-table/results.jsonl"))}
        for r in dict.fromkeys(q["render"] for q in QS.values()):
            for g in (["1-9", "1-20"] if S == "arith2s" else ["bank"]):
                sel = [i for i, q in QS.items() if q["render"] == r and (g == "bank" or q["groups"]["kind"].endswith(g.split("-")[1]))]
                print(f"{S} {r:5s} {g:5s} {src:12s} luna {np.mean([luna[i] for i in sel]):.2f}  table {np.mean([table[i] for i in sel]):.2f}  (n {len(sel)})", flush=True)
