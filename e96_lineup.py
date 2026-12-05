#%% E96 follow-up, Tav side: submission_v11m with some of its restart readers replaced by couplet-trained ones, scored without an NDIF run (e87_score.py's method).
#   python e96_lineup.py <judge> <lineup>[,<lineup> ...] [set ...]    judge: luna-table or gpt-6-luna; sets: those of e96_sets.RUNS and hardpoem (E95's hard g-poem, always string match; default all)
#   python e96_lineup.py lines <set> <reader> ...                     each line of the readers alone (luna table), gold-vote rate per family, for sets with no v11m run (e96s_e93sel, e98)
# v11m's stored NDIF readouts of a set (runs/<run>/out/readouts.jsonl) with the lines of the chat route (7 lines) and the plain route (10 lines) at the replaced visits swapped for a box reader's
# top 10 (runs/e96/box/*/e96s_<set>_<reader>_c0_tokens.json, written by e96_box_restart.py read); the sum route (5 lines) is left as it is. "v11m" is the stored readouts judged by the same
# judge, so its difference to a lineup is the lineup's alone. Lineup v11m-box puts v11m's own three readers in from the box, which measures the substitution error.
# FAMS (env, comma-separated) keeps only those families. Lineup v11m-ndif is v11m's own NDIF run with its gpt-6-luna verdicts. Judged per question into runs/e96_sub/<judge>/<set>_<lineup>/; one-token golds only, per family; writes runs/e96/lineup_<judge>.json.
import glob
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from collections import Counter
import re

from mechtools import *

from utils import TableJudge, data
from lens_eval.run import evaluate
from e84_check import n_sp, has_word
from e96_sets import RUNS

from e102_lineups import V11M, SLOT, LINEUPS, vote

def box(s: str, reader: str) -> dict:
    f = glob.glob(f"runs/e96/box/*/e96s_{s}_{reader}_c0_tokens.json")
    assert len(f) == 1, (s, reader, f)
    return json.load(open(f[0]))

if sys.argv[1] == "lines":
    s, judge = sys.argv[2], TableJudge()
    qs = {q["id"]: q for q in map(json.loads, open(f"data/{s}.jsonl"))}
    fam = lambda q: q["groups"]["kind"] if q["family"] == "e93tr" else q["family"]
    for rd in sys.argv[3:]:
        f = glob.glob(f"runs/e96/box/*/{s}_{rd}_c0_tokens.json")
        assert len(f) == 1, (s, rd, f)
        reads = json.load(open(f[0]))
        for k in sorted({fam(q) for q in qs.values()}):
            ids = [i for i, q in qs.items() if fam(q) == k]
            print(f"{rd:16s} {k:12s} n {len(ids):4d}  " + "  ".join(f"{v}: {np.mean([vote(reads[i][str(v)], qs[i]['options'], judge.names) == qs[i]['options'].index(qs[i]['intermediate']) for i in ids]):.2f}" for v in sorted({int(v) for r in reads.values() for v in r})))
    sys.exit()

def hard_rows(rows: dict) -> dict:
    """E95's hard version of g-poem (e95_tav.py): the gold against the 4 endings other than it that the model's 64 samples end on most often (one-token words of 2 letters or more,
    not in line one), where there are 4; family g-poem-hard."""
    S = json.load(open("runs/e95/samples64.json"))
    out = {}
    for i, q in rows.items():
        if q["family"] != "g-poem": continue
        line = q["prompt"].rstrip("\n").split("\n")[-1]
        alts = [w for w, _ in Counter(x for x in S[i]["sampled"] if x).most_common() if w != q["intermediate"] and w.isalpha() and len(w) >= 2 and n_sp(w) == 1 and not has_word(line, w)][:4]
        if len(alts) == 4: out[i] = q | {"family": "g-poem-hard", "options": [q["intermediate"], *alts]}
    return out

SETS = sys.argv[3:] or list(RUNS) + ["hardpoem"]
NAMES = sys.argv[2].split(",")
cells = defaultdict(dict)
for s in SETS:
    JUDGE = "string-match" if s == "hardpoem" else sys.argv[1]  # the luna table has not seen the hard version's pairs
    rows, reads = {}, {}
    for r in RUNS["e84" if s == "hardpoem" else s]:
        rows |= data.read_questions(f"runs/{r}/rows.jsonl")
        reads |= {x["id"]: x["readouts"] for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl"))}
    if s == "hardpoem": rows = hard_rows(rows)
    if os.environ.get("FAMS"): rows = {i: q for i, q in rows.items() if q["family"] in os.environ["FAMS"].split(",")}
    if not rows: continue
    got = {}
    for name in NAMES:
        if name == "v11m-ndif":  # v11m's own NDIF run, judged by gpt-6-luna then
            got[name] = {r["id"]: bool(r["pass"]) for run in RUNS[s] for r in map(json.loads, open(f"runs/{run}/results.jsonl")) if r["id"] in rows}
            continue
        L = LINEUPS[name]
        tok = {slot: box("e84" if s == "hardpoem" else s, rd) for slot, rd in L.items()}
        swap = lambda i, x: x | {"tokens": tok[SLOT[x["layer"]]][i][str(x["layer"])]} if len(reads[i]) in (7, 10) and SLOT.get(x["layer"]) in tok else x
        subs = [{"id": i, "readouts": [swap(i, x) for x in reads[i]]} for i in rows]
        out = f"runs/e96_sub/{JUDGE}/{s}_{name}"
        judge = TableJudge() if JUDGE == "luna-table" else None
        card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model=JUDGE, judge=judge, questions=rows, out_dir=out).result()
        res = [json.loads(l) for l in open(f"{out}/results.jsonl")]
        failed = sum(r.get("status") == "judge_failed" for r in res)
        print(f"{out}: {card['overall']['passed']}/{card['overall']['n']}, {card['run']['judge_calls_made']} new judge calls" + f"{red}, {failed} judge_failed{endc}" * bool(failed), flush=True)
        got[name] = {r["id"]: bool(r["pass"]) for r in res}
    fam = lambda q: "broad" if s == "broad" else q["family"]
    for f in dict.fromkeys(fam(q) for q in rows.values()):
        ids = [i for i, q in rows.items() if fam(q) == f and n_sp(q["intermediate"]) == 1]
        if ids: cells[f] |= {"n": len(ids), **{name: sum(got[name][i] for i in ids) for name in NAMES}}
json.dump(cells, open(f"runs/e96/lineup_{sys.argv[1]}{'_' + os.environ['FAMS'].replace(',', '-') if os.environ.get('FAMS') else ''}_{'-'.join(NAMES)}_{'_'.join(sys.argv[3:]) or 'all'}.json", "w"), indent=1)
print(f"{bold}{'family':11s} {'n':>4s} " + " ".join(f"{n:>9s}" for n in NAMES) + "   difference to the first, as a share" + endc)
for f, c in cells.items():
    print(f"{f:11s} {c['n']:4d} " + " ".join(f"{c[n]:9d}" for n in NAMES) + "   " + " ".join(f"{(c[n] - c[NAMES[0]]) / c['n']:+.3f}" for n in NAMES[1:]))
print(f"{cyan}mean over {len(cells)} families: " + " ".join(f"{n} {np.mean([c[n] / c['n'] for c in cells.values()]):.3f}" for n in NAMES) + f"; all questions: " + " ".join(f"{n} {sum(c[n] for c in cells.values())}/{sum(c['n'] for c in cells.values())}" for n in NAMES) + endc)
