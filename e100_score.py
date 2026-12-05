#%% E100, Tav side: the future-word restart readers line by line on kinds they never trained on, with text-only controls; and v11m's lineup with lines swapped (e96_lineup.py's method).
#   python e100_score.py lines      every line of every reader read on a box, per family, by the luna table (string match on hard g-poem) -> runs/e100/lines.json, runs/e100/lines.txt
#   python e100_score.py lineup <judge> <lineup>[,<lineup> ...] [set ...]   v11m's stored NDIF readouts with some restart lines swapped for box lines (LINEUPS), judged per question
#                                                                           -> runs/e100_sub/<judge>/<set>_<lineup>/, runs/e100/lineup_<judge>_<lineups>.json
# A line votes for the option named by its best-ranked token that names any option, if it names exactly one (the leaderboard's vote of one line); its rate is the share of questions where
# it votes for the gold. Token files: runs/e100/box/<set>_<reader>_c0_tokens.json (this box), runs/e98/box/e98_<reader>_tokens.json, runs/e96/box/*/e96_eval_<reader>_c0_tokens.json and
# runs/e96/box/box_d/e96s_<set>_<reader>_c0_tokens.json (the baseline readers read earlier on the same prompts at the last token).
# Text-only controls, none of which uses model state: "kind prior", the option most often the gold among the other questions of the same family (leave one out); "word freq", the option
# whose word is most frequent in the text of the E97 and E100 continuations and prompts; "token id", the option whose word-initial token has the lowest id (BPE merge order, a frequency proxy).
import glob
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import TableJudge, data, tok
from lens_eval.run import evaluate
from e84_check import n_sp, has_word
from e96_sets import RUNS

STAGE = sys.argv[1]
STRONG = ["saying", "qa", "group", "sequence", "contrast", "riddle"]
ENDX = ["endcolor", "endanimal", "endfood", "endplace", "endnumber", "endtime", "endjob"]
GUARD = ["multihop", "sh-3hop", "sc-fact", "e92-emoji", "e92-taller", "e92-convert", "e92-rhyme", "e92-speaker", "e92-food", "e92-weather", "g-held", "g-user"]

def vote(tokens: list, options: list, names) -> int:
    for x in tokens:
        hit = [k for k, o in enumerate(options) if names(x, o)]
        if hit: return hit[0] if len(hit) == 1 else -1
    return -1

def hard_rows(rows: dict) -> dict:
    """E95's hard version of g-poem, as e96_lineup.hard_rows builds it."""
    S = json.load(open("runs/e95/samples64.json"))
    out = {}
    for i, q in rows.items():
        if q["family"] != "g-poem": continue
        line = q["prompt"].rstrip("\n").split("\n")[-1]
        alts = [w for w, _ in Counter(x for x in S[i]["sampled"] if x).most_common() if w != q["intermediate"] and w.isalpha() and len(w) >= 2 and n_sp(w) == 1 and not has_word(line, w)][:4]
        if len(alts) == 4: out[i] = q | {"family": "g-poem-hard", "options": [q["intermediate"], *alts]}
    return out

if STAGE == "lines":
    judge = TableJudge()
    exact = lambda x, o: x.strip().lower() == o.lower()
    # questions per set; e96s sets only on v11m's plain route (10 lines)
    Q = {"e93tr": {q["id"]: q | {"family": q["groups"]["kind"]} for q in map(json.loads, open("data/e93tr.jsonl"))},
         "e98": {q["id"]: q for q in map(json.loads, open("data/e98.jsonl"))},
         "e96_eval": {q["id"]: q for q in map(json.loads, open("data/e96_eval.jsonl"))}}
    for s, runs in RUNS.items():
        if s not in ("e84", "abc", "chain", "shift", "e92", "cand2"): continue
        n = {x["id"]: len(x["readouts"]) for r in runs for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl"))}
        Q[f"e96s_{s}"] = {q["id"]: q for q in map(json.loads, open(f"data/e96s_{s}.jsonl")) if n[q["id"]] == 10 and q["family"] in GUARD + ["poem", "g-poem"]}
    # delay of the gold for E93's rows: tokens from the read position to the gold's first token in the model's second line (1 = the next token)
    for q in Q["e93tr"].values():
        ids = tok(q["reply"], add_special_tokens=False)["input_ids"]
        pos = [k for k in range(len(ids)) if tok.decode(ids[k:k + 1]).strip().lower() == q["intermediate"].lower()]
        q["delay"] = pos[-1] + 1 if pos else None
    # token files: {(set, reader): {id: {visit: top 10}}}
    T = {}
    for f in glob.glob("runs/e100/box/*_c0_tokens.json"):
        m = re.match(r"(e93tr|e98|e96_eval|e96s_\w+?)_(.+)_c0_tokens\.json", os.path.basename(f))
        T[m.group(1), m.group(2)] = json.load(open(f))
    for f in glob.glob("runs/e98/box/e98_*_tokens.json"):
        m = re.match(r"e98_(rsg-r16|rsg-e87v-r16|rsg-e87p2-r16|model)_tokens\.json", os.path.basename(f))
        if m and ("e98", m.group(1)) not in T: T["e98", m.group(1)] = json.load(open(f))
    for f in glob.glob("runs/e96/box/*/e96_eval_*_c0_tokens.json"):
        m = re.match(r"e96_eval_(.+)_c0_tokens\.json", os.path.basename(f))
        if ("e96_eval", m.group(1)) not in T: T["e96_eval", m.group(1)] = json.load(open(f))
    for f in glob.glob("runs/e96/box/box_d/e96s_*_c0_tokens.json"):
        m = re.match(r"(e96s_[a-z0-9]+)_(.+)_c0_tokens\.json", os.path.basename(f))
        if m.group(1) in Q and (m.group(1), m.group(2)) not in T: T[m.group(1), m.group(2)] = json.load(open(f))
    print(f"{len(T)} token files: {sorted(T)}")
    Q["hard"] = hard_rows(Q["e96_eval"])
    for r in [r for (s, r) in T if s == "e96_eval"]: T["hard", r] = T["e96_eval", r]
    # text-only controls
    words = Counter()
    for f in ["runs/e97/conts.json"] + glob.glob("runs/e100/box/e100_conts_*.json"):
        for c in json.load(open(f)).values():
            for x in (c.values() if isinstance(c, dict) else [c]): words.update(w.lower() for w in re.findall(r"[A-Za-z]+", tok.decode(x)))
    for q in map(json.loads, open("data/e100_gen.jsonl")): words.update(w.lower() for w in re.findall(r"[A-Za-z]+", tok.decode(q["ids"])))
    tid = lambda o: tok(" " + o, add_special_tokens=False)["input_ids"][0]
    def controls(qs: dict) -> dict:
        gold = defaultdict(Counter)
        for q in qs.values(): gold[q["family"]][q["intermediate"].lower()] += 1
        out = {}
        for i, q in qs.items():
            g, o = q["intermediate"].lower(), [x.lower() for x in q["options"]]
            prior = [gold[q["family"]][x] - (x == g) for x in o]
            out[i] = {"kind prior": o[int(np.argmax(prior))] == g and prior.count(max(prior)) == 1, "word freq": max(o, key=lambda x: words[x]) == g, "token id": min(o, key=tid) == g}
        return out
    res = {}  # family -> {"n", line or control: rate, "delay": {bucket: {line: rate}}}
    bucket = lambda d: None if d is None else "3-5" if d <= 5 else "6-10" if d <= 10 else "11+"
    for s, qs in Q.items():
        C = controls(qs)
        fams = sorted({q["family"] for q in qs.values()})
        for f in fams:
            ids = [i for i, q in qs.items() if q["family"] == f]
            key = f if s != "e96s_e84" or f not in res else f + "@e96s"
            if s.startswith("e96s") and f in ("g-held", "g-user", "g-poem"): key = f + "-plain"
            if s == "e96s_cand2": key = "poem-plain"
            c = res.setdefault(key, {"n": len(ids), "set": s, "delay_n": {}})
            for k in ("kind prior", "word freq", "token id"): c[k] = np.mean([C[i][k] for i in ids])
            for (s2, rd), toks in T.items():
                if s2 != s: continue
                vis = sorted({v for i in ids if i in toks for v in toks[i]}, key=int)
                if not all(i in toks for i in ids): continue
                for v in vis:
                    hit = {i: vote(toks[i][v], qs[i]["options"], exact if s == "hard" else judge.names) == qs[i]["options"].index(qs[i]["intermediate"]) for i in ids}
                    c[f"{rd}@{v}"] = np.mean(list(hit.values()))
                    for b in ("3-5", "6-10", "11+"):
                        bi = [i for i in ids if bucket(qs[i].get("delay")) == b]
                        if bi: c.setdefault("delay", {}).setdefault(b, {})[f"{rd}@{v}"] = np.mean([hit[i] for i in bi]); c["delay_n"][b] = len(bi)
            for b in ("3-5", "6-10", "11+"):
                bi = [i for i in ids if bucket(qs[i].get("delay")) == b]
                for k in ("kind prior", "word freq", "token id"):
                    if bi: c.setdefault("delay", {}).setdefault(b, {})[k] = np.mean([C[i][k] for i in bi])
    json.dump(res, open("runs/e100/lines.json", "w"), indent=1)
    print(f"{green}runs/e100/lines.json: {len(res)} families{endc}")

if STAGE == "lineup":
    SLOT = {26: "rsp", 29: "rsp", 37: "rsg", 38: "rsg", 39: "rsn", 40: "rsn"}
    LINEUPS = {"v11m": {}, "v11m-box": {"rsp": "rsg-e87p2-r16", "rsg": "rsg-r16", "rsn": "rsg-e87v-r16"},
               "FW-rsg": {"rsg": "fw-r16"}, "FW-rsg+FE-rsn": {"rsg": "fw-r16", "rsn": "f-end-r16"}, "FW-rsg+FN-rsn": {"rsg": "fw-r16", "rsn": "f-next-r16"},
               "FW-rsg+FE-rsp": {"rsg": "fw-r16", "rsp": "f-end-r16"}, "FW-rsg+FN-rsp": {"rsg": "fw-r16", "rsp": "f-next-r16"},
               "FE-rsn": {"rsn": "f-end-r16"}, "FN-rsn": {"rsn": "f-next-r16"},
               "FWp-rsp": {"rsp": "fwp-r16"}, "FW-rsg+FWp-rsp": {"rsg": "fw-r16", "rsp": "fwp-r16"}, "FE-rsp": {"rsp": "f-end-r16"}}
    def box(s: str, reader: str) -> dict:
        f = glob.glob(f"runs/e100/box/e96s_{s}_{reader}_c0_tokens.json") or glob.glob(f"runs/e96/box/box_d/e96s_{s}_{reader}_c0_tokens.json")
        assert len(f) == 1, (s, reader, f)
        return json.load(open(f[0]))
    JUDGE0, NAMES = sys.argv[2], sys.argv[3].split(",")
    SETS = sys.argv[4:] or ["e84", "abc", "chain", "shift", "e92", "cand2", "hardpoem"]
    cells = defaultdict(dict)
    for s in SETS:
        JUDGE = "string-match" if s == "hardpoem" else JUDGE0
        rows, reads = {}, {}
        for r in RUNS["e84" if s == "hardpoem" else s]:
            rows |= data.read_questions(f"runs/{r}/rows.jsonl")
            reads |= {x["id"]: x["readouts"] for x in map(json.loads, open(f"runs/{r}/out/readouts.jsonl"))}
        if s == "hardpoem": rows = hard_rows(rows)
        rows = {i: q for i, q in rows.items() if len(reads[i]) == 10}  # the plain route
        got = {}
        for name in NAMES:
            L = LINEUPS[name]
            toks = {slot: box("e84" if s == "hardpoem" else s, rd) for slot, rd in L.items()}
            swap = lambda i, x: x | {"tokens": toks[SLOT[x["layer"]]][i][str(x["layer"])]} if SLOT.get(x["layer"]) in toks else x
            subs = [{"id": i, "readouts": [swap(i, x) for x in reads[i]]} for i in rows]
            out = f"runs/e100_sub/{JUDGE}/{s}_{name}"
            judge = TableJudge() if JUDGE == "luna-table" else None
            card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model=JUDGE, judge=judge, questions=rows, out_dir=out).result()
            res = [json.loads(l) for l in open(f"{out}/results.jsonl")]
            failed = sum(r.get("status") == "judge_failed" for r in res)
            print(f"{out}: {card['overall']['passed']}/{card['overall']['n']}, {card['run']['judge_calls_made']} new judge calls" + f"{red}, {failed} judge_failed{endc}" * bool(failed), flush=True)
            got[name] = {r["id"]: bool(r["pass"]) for r in res}
        for f in dict.fromkeys(q["family"] for q in rows.values()):
            ids = [i for i, q in rows.items() if q["family"] == f and n_sp(q["intermediate"]) == 1]
            if ids: cells[f] |= {"n": len(ids), **{name: sum(got[name][i] for i in ids) for name in NAMES}}
    json.dump(cells, open(f"runs/e100/lineup_{JUDGE0}_{'-'.join(NAMES)}_{'_'.join(sys.argv[4:]) or 'all'}.json", "w"), indent=1)
    print(f"{bold}{'family':12s} {'n':>4s} " + " ".join(f"{n:>14s}" for n in NAMES) + "   difference to the first" + endc)
    for f, c in cells.items():
        print(f"{f:12s} {c['n']:4d} " + " ".join(f"{c[n]:14d}" for n in NAMES) + "   " + " ".join(f"{c[n] - c[NAMES[0]]:+d}" for n in NAMES[1:]))
    print(f"{cyan}all plain-route questions: " + " ".join(f"{n} {sum(c[n] for c in cells.values())}/{sum(c['n'] for c in cells.values())}" for n in NAMES) + endc)

if STAGE == "report":
    # per family: n, the best text-only control, then per reader its lines (gold-vote rate); readers in READ order, each at the visits it was read at
    res = json.load(open("runs/e100/lines.json"))
    READ = ["model", "rsg-r16", "rsg-e87v-r16", "rsg-e87p2-r16", "e96-c0m2-r16", "e96-w-r16", "f-end-r16", "f-next-r16", "fw-r16", "fwp-r16"]
    SHOW = {"model": [37], "rsg-r16": [37, 38, 39, 40], "rsg-e87v-r16": [39, 40], "rsg-e87p2-r16": [26, 29], "e96-c0m2-r16": [26, 29, 37, 38, 39, 40], "e96-w-r16": [37, 38, 39, 40],
            "f-end-r16": [26, 29, 37, 38, 39, 40], "f-next-r16": [26, 29, 37, 38, 39, 40], "fw-r16": [37, 38, 39, 40], "fwp-r16": [26, 27, 28, 29]}
    ORDER = STRONG + ["parallel"] + ENDX + ["e98-seq", "e98-idiom", "e98-pattern", "e98-leadin", "e98-defn", "e98-calc", "e98-transl", "e98-scene", "g-poem", "g-poem-hard", "poem", "g-held", "g-user",
             "multihop", "sh-3hop", "sc-fact"] + [f for f in GUARD if f.startswith("e92")] + ["g-poem-plain", "poem-plain", "g-held-plain", "g-user-plain"]
    def row(f, c, n):
        ctl = max(("kind prior", "word freq", "token id"), key=lambda k: c[k])
        out = f"{f:13s} {n:4d}  ctl {c[ctl]:.2f} ({ctl[:4]}) |"
        for rd in READ:
            vs = [f"{c[f'{rd}@{v}']:.2f}" for v in SHOW[rd] if f"{rd}@{v}" in c]
            if vs: out += f" {rd.replace('-r16', '')} " + "/".join(vs) + " |"
        return out
    print(f"{bold}per line: share of questions where the line votes for the gold (luna table; string match on g-poem-hard); visits in the order of SHOW{endc}")
    print("  " + "; ".join(f"{rd.replace('-r16', '')}: {SHOW[rd]}" for rd in READ))
    for f in ORDER:
        if f in res: print(row(f, res[f], res[f]["n"]))
    print(f"\n{bold}by delay of the gold (tokens after the read position){endc}")
    for f in ORDER:
        if f in res and "delay" in res[f]:
            for b, c in res[f]["delay"].items(): print(row(f"{f} {b}", c, res[f]["delay_n"][b]))

#%% luna <set> <reader> <families>: all lines of one reader on those families judged by gpt-6-luna in one call per question (each line's vote is in layer_votes) -> runs/e100/luna/<set>_<reader>/
# then "lunarep": per line, the share of questions where luna's vote of that line is the gold, for every luna run here.
if STAGE == "luna":
    s, rd, fams = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
    path = "data/e96_eval.jsonl" if s == "e96_eval" else f"data/{s}.jsonl"
    qs = {q["id"]: q for q in map(json.loads, open(path)) if (q["groups"]["kind"] if s == "e93tr" else q["family"]) in fams}
    reads = json.load(open(glob.glob(f"runs/e100/box/{s}_{rd}_c0_tokens.json")[0] if glob.glob(f"runs/e100/box/{s}_{rd}_c0_tokens.json") else glob.glob(f"runs/e96/box/*/{s}_{rd}_c0_tokens.json")[0]))
    subs = [{"id": i, "readouts": [{"layer": int(v), "tokens": x} for v, x in reads[i].items()]} for i in qs]
    out = f"runs/e100/luna/{s}_{rd}_" + "_".join(fams)
    card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model="gpt-6-luna", questions=qs, out_dir=out).result()
    res = [json.loads(l) for l in open(f"{out}/results.jsonl")]
    print(f"{green}{out}: {len(res)} rows, judge_failed {sum(r['status'] == 'judge_failed' for r in res)}{endc}")

if STAGE == "lunarep":
    for d in sorted(glob.glob("runs/e100/luna/*/")):
        s = os.path.basename(d.rstrip("/")).split("_")[0]
        qs = {q["id"]: q for q in map(json.loads, open("data/e96_eval.jsonl" if s == "e96" else f"data/{s}.jsonl"))}
        res = [json.loads(l) for l in open(f"{d}/results.jsonl")]
        failed = sum(r["status"] == "judge_failed" for r in res)
        fam = lambda i: qs[i]["groups"]["kind"] if s == "e93tr" else qs[i]["family"]
        for f in sorted({fam(r["id"]) for r in res}):
            rs = [r for r in res if fam(r["id"]) == f and r["status"] == "judged"]
            vis = sorted({v for r in rs for v in (r.get("layer_votes") or {})}, key=int)
            print(f"{os.path.basename(d.rstrip('/'))[:40]:40s} {f:10s} n {len(rs):3d} failed {failed}  " + " ".join(f"{v}: {np.mean([(r.get('layer_votes') or {}).get(v) == r['correct_option'] for r in rs]):.2f}" for v in vis))
