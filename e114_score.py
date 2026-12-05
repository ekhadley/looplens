#%% E114 on Tav: the arms of e114_box.py (runs/e114/box/<set>_<arm>_tokens.json), each line judged alone, then recounted into lineups.
#   python e114_score.py <judge> [sets] [arms]    judge: luna-table, string-match or gpt-6-luna; sets and arms comma-separated, default all
# Two option conditions per set: its own options ("orig"), and one distractor replaced by the model's final answer ("ans", e61_opts.with_answer; only the questions that have one).
# Per arm: the share of questions each line votes for the gold on, and the pass rate of the lineups 42-44 and 43-44 (the gold strictly ahead). -> runs/e114/score_<judge>.json
import sys
from concurrent.futures import ThreadPoolExecutor
from glob import glob

from mechtools import *

from utils import TableJudge, data  # puts lens_eval on the path
from lens_eval.run import evaluate
from e61_opts import with_answer

JUDGE = sys.argv[1]
BOX = "runs/e114/box"
SETS = sys.argv[2].split(",") if len(sys.argv) > 2 else ["broad", "e62_chain", "shift", "cand", "e92", "e84"]
ARMS = sys.argv[3].split(",") if len(sys.argv) > 3 else sorted(f[len(f"{BOX}/broad_"):-len("_tokens.json")] for f in glob(f"{BOX}/broad_*_tokens.json"))
LINEUPS = {"42-44": (42, 43, 44), "43-44": (43, 44)}
judge = TableJudge() if JUDGE == "luna-table" else None

def judged(name: str, tokens: dict, qs: dict) -> dict:
    """{id: {visit: option index}} with every line of an arm's readouts judged on its own (the leaderboard's evaluate; its layer_votes are per line)."""
    subs = [{"id": i, "readouts": [{"layer": int(v), "tokens": toks} for v, toks in tokens[i].items()]} for i in qs]
    if judge: print(f"{gray}{name}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens against their options{endc}")
    out = f"runs/e114/{JUDGE}/{name}"
    ThreadPoolExecutor().submit(evaluate, subs, name=name, model=JUDGE, judge=judge, questions=qs, out_dir=out).result()
    res = list(map(json.loads, open(f"{out}/results.jsonl")))
    failed = sum(r.get("status") == "judge_failed" for r in res)
    assert not failed, f"{name}: {failed} judge_failed rows"
    return {r["id"]: {int(v): qs[r["id"]]["options"].index(o) for v, o in r["layer_votes"].items()} for r in res}

def passed(votes: dict, gold: int, visits: tuple) -> bool:
    count = np.zeros(5, int)
    for v in visits:
        if votes.get(v, -1) >= 0: count[votes[v]] += 1
    g = count[gold]
    count[gold] = -1
    return bool(g > count.max())

path = f"runs/e114/score_{JUDGE}.json"
score = json.load(open(path)) if os.path.exists(path) else {}
for s in SETS:
    rows = {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if s != "e92" or q["split"] == "test"}
    with_ans = {i: r for i, q in rows.items() if (r := with_answer(q))}
    for cond, qs in [("orig", rows), ("ans", with_ans)]:
        if len(qs) < 50: continue
        gold = {i: q["options"].index(q["intermediate"]) for i, q in qs.items()}
        fams = sorted({q["family"] for q in qs.values()})
        for a in ARMS:
            votes = judged(f"{s}_{cond}_{a}", json.load(open(f"{BOX}/{s}_{a}_tokens.json")), qs)
            line = {u: float(np.mean([votes[i].get(u, -1) == gold[i] for i in qs])) for u in range(42, 47)}
            lineups = {n: float(np.mean([passed(votes[i], gold[i], vs) for i in qs])) for n, vs in LINEUPS.items()}
            by_family = {f: float(np.mean([passed(votes[i], gold[i], LINEUPS["42-44"]) for i in qs if qs[i]["family"] == f])) for f in fams}
            score.setdefault(f"{s}|{cond}", {})[a] = {"n": len(qs), "line": line, **lineups, "by_family": by_family}
            print(f"{s:10s} {cond:4s} {a:20s} n {len(qs):5d} | line " + " ".join(f"{line[u]:.3f}" for u in line) + f" | 42-44 {lineups['42-44']:.3f}  43-44 {lineups['43-44']:.3f}", flush=True)
        json.dump(score, open(path, "w"), indent=1)
