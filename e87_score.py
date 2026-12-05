#%% E87, Tav side: submission_v10 with another restart reader, scored without an NDIF run.
#   [LINEUP=cut] python e87_score.py <judge> <reader>[,<reader>...] [set ...]
# v10's stored NDIF readouts of a set, with its restart lines (visits 37-40) replaced by a reader's top 10 from a box (runs/e87/box/<set>_<reader>_tokens.json, written by
# e87_box_restart.py read), judged per question (judge: luna-table or gpt-6-luna) into runs/e87_sub/<judge>/<set>_<reader>/. The reader rsg-r16 is v10's own, so its row beside
# v10's real NDIF result is the error of the substitution (the box reads every prompt at its last token; v10 moves the read position on a few kinds of prompt). Prints, per family,
# passes on one-token golds for v10 on NDIF and for each reader, and each later reader's paired gains and losses against the first; writes runs/e87/score_<judge>.json.
# LINEUP=cut drops the stored-state lines at 45, 46 and 47 from the chat and plain routes (E88's lineup: restart lines, gen 44, and gen 12, 24, 36 on plain text).
# The set ans is E61's: questions of abc, shift, cand and cand2 with the final answer among the options (runs/e61_v10_swap, ids <set>|<id>); chain is data/e62_chain.jsonl.
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import TableJudge, data
from lens_eval.run import evaluate
from e84_check import n_sp

JUDGE, READERS = sys.argv[1], sys.argv[2].split(",")
BOX = "runs/e87/box"
RS = (37, 38, 39, 40)
LINEUP = os.environ.get("LINEUP", "full")
TAG = "" if LINEUP == "full" else f"_{LINEUP}"
# set: (v10's harness runs, the box's name for the set). v10 is v9 with restart lines on the chat route, so its runs on the older sets are v9's with the chat-route questions from s4_v9c_chat.
SETS = {"e84": (["e84_v10", "e84p_v10"], "e84"), "um": (["evr_um_v10"], "um"), "umgen": (["evr_umgen_v10"], "umgen"), "abc": (["s4_v9_abc", "s4_v9c_chat"], "e62_abc"), "broad": (["s4_v9_broad", "s4_v9c_chat"], "broad"),
        "shift": (["s4_v9_shift", "s4_v9c_chat"], "shift"), "cand": (["s4_v9_cand", "s4_v9c_chat"], "cand"), "cand2": (["s4_v9_cand2", "s4_v9c_chat"], "cand2"), "chain": (["e62_v10"], "e62_chain"), "ans": (["e61_v10_swap"], None)}
HELD = json.load(open("runs/e51_score_one.json"))["HELD"]  # S_one's families
NEW = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-art", "g-mlt", "g-held", "g-poem"]  # S_new's

def v10(s: str) -> tuple[dict, dict, dict]:
    """v10 on NDIF for a set: {id: question row}, {id: readouts}, {id: pass}."""
    rows, reads, passed = {}, {}, {}
    if s == "ans":
        D = "runs/e61_v10_swap"
        return data.read_questions(f"{D}/rows.jsonl"), {r["id"]: r["readouts"] for r in map(json.loads, open(f"{D}/readouts.jsonl"))}, {r["id"]: r["pass"] for r in map(json.loads, open(f"{D}/results.jsonl"))}
    for run in SETS[s][0]:
        over = run == "s4_v9c_chat"
        if not over: rows |= data.read_questions(f"runs/{run}/rows.jsonl")
        reads |= {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl")) if not over or r["id"] in rows}
        passed |= {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/{run}/results.jsonl")) if not over or r["id"] in rows}
    assert set(rows) == set(reads) == set(passed), s
    return rows, reads, passed

def judged(subs: list[dict], qs: dict, out: str) -> dict:
    """The leaderboard's evaluate on the submissions, kept in out. Returns {id: pass}."""
    judge = TableJudge() if JUDGE == "luna-table" else None
    if judge: print(f"{out}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens against their options")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model=JUDGE, judge=judge, questions=qs, out_dir=out).result()
    res = [r for r in map(json.loads, open(f"{out}/results.jsonl"))]
    failed = sum(r.get("status") == "judge_failed" for r in res)
    print(f"{out}: {card['overall']['passed']}/{card['overall']['n']}, {card['run']['judge_calls_made']} new judge calls" + f"{red}, {failed} judge_failed{endc}" * bool(failed))
    return {r["id"]: bool(r["pass"]) for r in res}

cells = defaultdict(dict)  # family -> {"n", "v10", reader: passes, reader+"+": gains on the first reader, reader+"-": losses}
for s in sys.argv[3:] or list(SETS):
    rows, reads, real = v10(s)
    got = {}
    for rd in READERS:
        box = {k: json.load(open(f"{BOX}/{SETS[k][1]}_{rd}_tokens.json")) for k in (["abc", "shift", "cand", "cand2"] if s == "ans" else [s])}
        top = lambda i, v: box[i.split("|")[0]][i.split("|")[1]][str(v)] if s == "ans" else box[s][i][str(v)]
        keep = lambda xs: [x for x in xs if LINEUP == "full" or len(xs) <= 5 or x["layer"] not in (45, 46, 47)]  # a readout of 5 lines is the sum route's
        subs = [{"id": i, "readouts": [x | {"tokens": top(i, x["layer"])} if x["layer"] in RS else x for x in keep(reads[i])]} for i in rows]
        got[rd] = judged(subs, rows, f"runs/e87_sub/{JUDGE}/{s}_{rd}{TAG}")
    fam = lambda q: "broad" if s == "broad" else "ans:" + q["family"] if s == "ans" else q["family"]
    for f in dict.fromkeys(fam(q) for q in rows.values()):
        ids = [i for i, q in rows.items() if fam(q) == f and n_sp(q["intermediate"]) == 1]
        if not ids: continue
        c = cells[f]
        c["n"], c["v10"] = len(ids), sum(bool(real[i]) for i in ids)
        for rd in READERS:
            c[rd], c[rd + "+"], c[rd + "-"] = sum(got[rd][i] for i in ids), sum(got[rd][i] and not got[READERS[0]][i] for i in ids), sum(got[READERS[0]][i] and not got[rd][i] for i in ids)
json.dump(cells, open(f"runs/e87/score_{JUDGE}{TAG}_{'-'.join(READERS)}_{'_'.join(sys.argv[3:]) or 'all'}.json", "w"), indent=1)
print(f"{bold}{'family':11s} {'n':>4s} {'v10 ndif':>8s} " + " ".join(f"{rd[-14:]:>14s}" for rd in READERS) + f"   gains/losses against {READERS[0]}{endc}")
for f, c in cells.items():
    print(f"{f:11s} {c['n']:4d} {c['v10']:8d} " + " ".join(f"{c[rd]:14d}" for rd in READERS) + "   " + "  ".join(f"+{c[rd + '+']}/-{c[rd + '-']}" for rd in READERS[1:]))
for name, fams in [("S_one", HELD), ("S_new", NEW), ("ans", [f for f in cells if f.startswith("ans:")]), ("all", list(cells))]:
    have = [f for f in fams if f in cells]
    if have: print(f"{cyan}{name} over {len(have)} of {len(fams)} families: v10 ndif {np.mean([cells[f]['v10'] / cells[f]['n'] for f in have]):.3f} " + " ".join(f"{rd} {np.mean([cells[f][rd] / cells[f]['n'] for f in have]):.3f}" for rd in READERS) + endc)
