#%% E55, Tav side: the box's restart readouts (e55_box_restart.py read, swap) judged per family, split by one-token and multi-token golds (E53's n_any rule).
#   python e55_score.py fetch <host> ...          copy runs/restart/*_tokens.json, *_swap.json and the training logs from the boxes into runs/e55_box/
#   python e55_score.py table [judge] [sets]      each reader's lines 37-40 as a lineup, judged per question (luna-table by default, or gpt-6-luna); runs/e55_tab/<judge>/<set>_<reader>/,
#                                                 pass counts per group into runs/e55_tab/<judge>.json
#   python e55_score.py report [judge]            print that table again
#   python e55_score.py swap                      swap tests: share of hosts whose swapped readout names the donor's intermediate / the host's (luna table), per visit and group
#   python e55_score.py onestep                   what each reader's top token is on prompts with no hidden intermediate (held-out plain one-step rows) and on two-hop: the answer, other
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, TableJudge, stratum, data
from lens_eval.run import evaluate

STAGE = sys.argv[1] if __name__ == "__main__" else None  # e55_fig.py imports the helpers
BOX = "runs/e55_box"
READERS = ["rs-plain", "rs-a2", "rsg-r16", "rsg-r64"]
SETS = ["e55sel", "e22_hop", "e22_hops", "clean", "arith2", "arith2b", "arith2t", "arith2s", "arith2r", "e55_ood", "cand", "cand2", "shift", "broad"]
LINES = [37, 38, 39, 40]  # the restart lines v5 reads

def n_any(g):
    return min(len(tok(v, add_special_tokens=False)["input_ids"]) for s in {g, g.lower(), g.title()} for v in (s, " " + s))

def questions(s):
    return data.read_questions(f"data/{s}.jsonl")

def group(s, q):
    if s == "e55sel": return f"{q['e55kind']}-{'chat' if q['e55chat'] else 'plain'}"
    if s == "clean": return {"readout-entity": "entity", "readout-processing": "processing", "multihop": "two-hop (headline)"}.get(stratum(q)) or ("two-hop (new)" if q["family"] == "multihop" else q["family"])
    if s in ("e22_hop", "e22_hops"): return "headline" if q["source"] != "new" else "new"
    if s == "e55_ood": return q["family"]
    if s == "broad": return "broad arith" if q["groups"]["kind"].startswith("arith") else "broad unseen"
    return q["family"]

if STAGE == "fetch":
    os.makedirs(BOX, exist_ok=True)
    for h in sys.argv[2:]:
        subprocess.run(f"scp -q -o LogLevel=ERROR '{h}:looplens/runs/restart/*.json' '{h}:looplens/runs/restart/*.log' {BOX}/", shell=True)
    print(sorted(os.listdir(BOX)))

if STAGE == "table":
    judge_model = sys.argv[2] if len(sys.argv) > 2 else "luna-table"
    sets = sys.argv[3].split(",") if len(sys.argv) > 3 else SETS
    readers = sys.argv[4].split(",") if len(sys.argv) > 4 else READERS
    path = f"runs/e55_tab/{judge_model}.json"
    res = json.load(open(path)) if os.path.exists(path) else {}
    for s in sets:
        qs = questions(s)
        for r in readers:
            f = f"{BOX}/{s}_{r}_tokens.json"
            if not os.path.exists(f): continue
            T = json.load(open(f))
            assert set(T) == set(qs), (s, r, len(T), len(qs))
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": T[i][str(v)]} for v in LINES]} for i in qs]
            judge = TableJudge() if judge_model == "luna-table" else None
            if judge: print(f"{s} {r}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens")
            out = f"runs/e55_tab/{judge_model}/{s}_{r}"
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e55_{s}_{r}", model=judge_model, judge=judge, questions=qs, out_dir=out).result()
            res.setdefault(s, {})[r] = {x["id"]: x["pass"] for x in map(json.loads, open(f"{out}/results.jsonl"))}
            print(f"{s} {r}: {sum(res[s][r].values())}/{len(qs)}; judge cost ${card['run']['judge_cost_usd']}", flush=True)
        json.dump(res, open(path, "w"))

if STAGE == "report":  # python e55_score.py report [judge]: the table of a judged run
    res = json.load(open(f"runs/e55_tab/{sys.argv[2] if len(sys.argv) > 2 else 'luna-table'}.json"))
if STAGE in ("table", "report"):
    # the table: per set and group, passes of each reader, one-token golds / multi-token golds
    for s in res:
        qs = questions(s)
        groups = defaultdict(list)
        for i, q in qs.items(): groups[group(s, q)].append(i)
        print(f"\n{purple}{s}{endc}  (one-token / multi-token gold)  " + "  ".join(f"{r:>16s}" for r in READERS))
        for gname, ids in groups.items():
            one = [i for i in ids if n_any(qs[i]["intermediate"]) == 1]
            multi = [i for i in ids if n_any(qs[i]["intermediate"]) > 1]
            cells = [f"{sum(res[s][r][i] for i in one):>4d}/{len(one):<4d}{sum(res[s][r][i] for i in multi):>4d}/{len(multi):<4d}" if r in res[s] else " " * 18 for r in READERS]
            print(f"  {gname:24s} " + "  ".join(cells))

if STAGE == "swap":
    judge = TableJudge()
    out = {}
    for s in SETS:
        for r in READERS + ["model"]:
            f = f"{BOX}/{s}_{r}_swap.json"
            if not os.path.exists(f): continue
            qs, S = questions(s), json.load(open(f))
            donor, T = S["donor"], S["tokens"]
            names_any = lambda toks, x: any(judge.names(w, x) for w in toks)
            groups = defaultdict(list)
            for i, q in qs.items(): groups[group(s, q)].append(i)
            for gname, ids in groups.items():
                row = {v: (float(np.mean([names_any(T[i][str(v)], qs[donor[i]]["intermediate"]) for i in ids])), float(np.mean([names_any(T[i][str(v)], qs[i]["intermediate"]) for i in ids]))) for v in [37, 38, 39, 40, 41]}
                out[f"{s}|{gname}|{r}"] = row | {"n": len(ids)}
                print(f"{s:9s} {gname:20s} {r:9s} n {len(ids):4d}  donor/host " + "  ".join(f"{v}: {d:.2f}/{h:.2f}" for v, (d, h) in row.items()))
    json.dump(out, open("runs/e55_tab/swap.json", "w"))

if STAGE == "onestep":  # top token of each line: names the gold (for one-step rows, the answer), the final answer (two-hop, sums), or something else
    judge = TableJudge()
    out = {}
    for s, keep in [("e55sel", lambda q: q["e55kind"] in ("one", "typo", "multi") and not q["e55chat"]), ("e55sel", lambda q: q["e55kind"] in ("hop", "a2", "wp") and not q["e55chat"]), ("e22_hop", lambda q: True), ("cand", lambda q: not q["model_input"].endswith("<|message_model|>")), ("shift", lambda q: not q["model_input"].endswith("<|message_model|>"))]:
        qs = {i: q for i, q in questions(s).items() if keep(q)}
        for r in READERS + ["model"]:
            f = f"{BOX}/{s}_{r}_tokens.json"
            if not os.path.exists(f): continue
            T = json.load(open(f))
            c = Counter()
            for i, q in qs.items():
                for v in LINES:
                    w = T[i][str(v)][0]
                    c["gold" if judge.names(w, q["intermediate"]) else "answer" if q["answer"] and judge.names(w, q["answer"]) else "option" if any(judge.names(w, o) for o in q["options"]) else "other"] += 1
            n = sum(c.values())
            out[f"{s}|{len(qs)}|{r}"] = {k: v / n for k, v in c.items()}
            print(f"{s:7s} n {len(qs):4d} {r:9s} top token: " + "  ".join(f"{k} {c[k] / n:.2f}" for k in ["gold", "answer", "option", "other"]))
    json.dump(out, open("runs/e55_tab/onestep.json", "w"))
