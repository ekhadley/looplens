#%% E56: judge e56_ndif.py's readouts, arm by arm, against the host's question and against the donor's (same readout, the donor's options and gold), and report.
#   python e56_score.py judge <family> <judge>    judge: luna-table or gpt-6-luna; runs/e56_<judge>/<family>_<arm>_<host|donor>/
#   python e56_score.py report [judge]             per family and arm: questions passed, and per visit the share of lines voting the host's gold / the donor's gold; runs/e56/report_<judge>.json
#   python e56_score.py tokens <family> [judge]     on lines voting the host's gold under rsg: the voting token, whether it is the gold word itself, and whether it is a word of the prompt
import sys
import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from transformers import AutoTokenizer

from mechtools import *

sys.path.append("looped-lens-challenge/final-evals")
from lens_eval.run import evaluate
from lens_eval import scoring
from lens_eval.prompts import LINE_LABELS
from utils import TableJudge

FILES = {"assoc": "data/cand.jsonl", "mmh": "data/cand.jsonl", "rba": "data/cand2.jsonl", "poem": "data/cand2.jsonl"}
ARMS = ["zero", "rsg", "swap", "swap_rsg", "ddelta", "zonly"]
VISITS = [37, 38, 39, 40]
STAGE = sys.argv[1]
LETTERS = "ABCDE"

def load(fam):
    rows = {q["id"]: q for q in map(json.loads, open(FILES[fam])) if q["family"] == fam}
    tops = json.load(open(f"runs/e56/{fam}_tops.json"))
    return rows, tops

def judged(fam, arm, side, jm):
    return {r["id"]: r for r in map(json.loads, open(f"runs/e56_{jm}/{fam}_{arm}_{side}/results.jsonl"))}

if STAGE == "judge":
    fam, jm = sys.argv[2], sys.argv[3]
    tok = AutoTokenizer.from_pretrained("thinkingmachines/Inkling-2-Mini")
    rows, tops = load(fam)
    strs = lambda ids: [tok.decode([i]) or tok.convert_ids_to_tokens(i) for i in ids]
    for arm in ARMS:
        subs = [{"id": i, "readouts": [{"layer": 47, "tokens": strs(t["zero/None"])}] if arm == "zero" else [{"layer": v, "tokens": strs(t[f"{arm}/{v}"])} for v in VISITS]} for i, t in tops.items()]
        for side in ("host", "donor"):
            qs = {i: rows[i] if side == "host" else rows[t["donor"]] | {"id": i} for i, t in tops.items()}
            judge = TableJudge() if jm == "luna-table" else None
            if judge and arm == "rsg":
                print(f"{gray}{fam} {arm} {side}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens{endc}")
            ThreadPoolExecutor().submit(evaluate, subs, name=f"e56_{fam}_{arm}_{side}", model=jm, judge=judge, questions=qs, out_dir=f"runs/e56_{jm}/{fam}_{arm}_{side}").result()

if STAGE == "report":
    jm = sys.argv[2] if len(sys.argv) > 2 else "gpt-6-luna"
    rep = {}
    for fam in FILES:
        rows, tops = load(fam)
        n = len(tops)
        print(f"{purple}{fam} ({n} questions; judge {jm}){endc}  arm: passed host / donor;  per visit 37-40, share of lines voting host gold / donor gold")
        for arm in ARMS:
            h, d = judged(fam, arm, "host", jm), judged(fam, arm, "donor", jm)
            vs = [47] if arm == "zero" else VISITS
            per = {v: (sum(h[i]["layer_votes"].get(str(v)) == rows[i]["intermediate"] for i in tops) / n, sum(d[i]["layer_votes"].get(str(v)) == rows[tops[i]["donor"]]["intermediate"] for i in tops) / n) for v in vs}
            ph, pd = sum(bool(h[i]["pass"]) for i in tops), sum(bool(d[i]["pass"]) for i in tops)
            rep[f"{fam}/{arm}"] = {"n": n, "pass_host": ph, "pass_donor": pd, "lines": per}
            print(f"    {arm:9s} {ph:3d} / {pd:3d}   " + "  ".join(f"{a:.2f}/{b:.2f}" for a, b in per.values()))
    json.dump(rep, open(f"runs/e56/report_{jm}.json", "w"), indent=1)

if STAGE == "tokens":
    fam, jm = sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "gpt-6-luna"
    arm = sys.argv[4] if len(sys.argv) > 4 else "rsg"
    rows, tops = load(fam)
    subs = {s["id"]: s for s in map(json.loads, open(f"runs/e56_{jm}/{fam}_{arm}_host/submissions.jsonl"))}
    calls = {c["id"]: c for c in map(json.loads, open(f"runs/e56_{jm}/{fam}_{arm}_host/judge_calls.jsonl")) if c["parsed"]}
    res = judged(fam, arm, "host", jm)
    kinds, voting = Counter(), Counter()
    for i in tops:
        q = rows[i]
        gold, words = scoring._norm(q["intermediate"]), set(re.findall(r"\w+", q["prompt"].lower()))
        letter = LETTERS[q["options"].index(q["intermediate"])]
        named = {l["line"]: {scoring._norm(x["token"]) for x in l["named"] if x["option"] == letter} for l in calls[i]["parsed"]["lines"]}
        for k, r in enumerate(subs[i]["readouts"]):
            if res[i]["layer_votes"].get(str(r["layer"])) != q["intermediate"]:
                continue
            t = next(x for x in r["tokens"] if scoring._norm(x) in named[LINE_LABELS[k]])
            tn = scoring._norm(t)
            kind = "gold word" if tn == gold or (len(tn) >= 3 and (gold.startswith(tn) or tn.rstrip("s") == gold)) or gold in tn.split() else "prompt word" if tn in words else "related word"
            kinds[kind] += 1
            voting[(t.strip(), q["intermediate"], kind)] += 1
    print(f"{cyan}{fam} {arm}: lines voting the host's gold, by the token that names it: {dict(kinds)}{endc}")
    print(f"{gray}commonest non-gold voting tokens: {[(a, b, c) for (a, b, k), c in voting.most_common() if k != 'gold word'][:25]}{endc}")

if STAGE == "pairs":  # rba's mirror pairs (-ab and -ba swap who acts): per pair, how many of its two questions pass, and the role that each line votes for
    jm, arm = sys.argv[2] if len(sys.argv) > 2 else "gpt-6-luna", sys.argv[3] if len(sys.argv) > 3 else "rsg"
    rows, tops = load("rba")
    res = judged("rba", arm, "host", jm)
    pairs = sorted({i[:-3] for i in tops if i[:-3] + "-ab" in tops and i[:-3] + "-ba" in tops})
    both = Counter(sum(bool(res[p + s]["pass"]) for s in ("-ab", "-ba")) for p in pairs)
    same = sum(res[p + "-ab"]["layer_votes"].get(str(v)) == res[p + "-ba"]["layer_votes"].get(str(v)) is not None for p in pairs for v in VISITS)
    print(f"{cyan}rba {arm} ({jm}): {len(pairs)} mirror pairs; pairs with 2 / 1 / 0 questions passed: {both[2]} / {both[1]} / {both[0]}; lines voting the same role in both stories of a pair: {same} of {4 * len(pairs)}{endc}")
    by = Counter((rows[i]["groups"]["kind"], bool(res[i]["pass"])) for i in tops)
    print(f"{gray}by kind (passed / n): " + ", ".join(f"{k} {by[k, True]}/{by[k, True] + by[k, False]}" for k in ("congruent", "incongruent", "neutral")) + endc)
