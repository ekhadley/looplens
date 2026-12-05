#%% E62, Tav side: scores of the same-type chains (claudelog/experiments/E62_same_type_chains.md).
#   python e62_score.py noans <run> ...       a harness run's readouts (runs/<run>, on data/e62_chain.jsonl) judged again with the luna table against the options without
#                                             the final answer (data/e62_chain_noans.jsonl) -> runs/e62_tab/<run>_noans/
#   python e62_score.py stage1 <run> ...      per run: pass rates by kind and render with and without the final answer among the options, and what each line votes for
#                                             (the first step, the final answer, the gold's neighbour, another option, nothing), restart lines apart -> runs/e62/stage1.json
#   python e62_score.py fetch                 the box's token files -> runs/e62_box/
#   python e62_score.py lineups <judge> <sets> [lineups]   stage 2: lineups built from the box's token files (LINEUPS), judged per question -> runs/e62_tab/<judge>/<set>_<lineup>/
#   python e62_score.py table <lineup>=<judge> ...   per lineup: pass counts by kind and render with the final answer among the options (that judge) and without (luna table) -> runs/e62/table.json
#   python e62_score.py votes <judge> <lineups>   what each line of a lineup votes for on the chains (first step, final answer, neighbour, other, nothing), by kind of line
#   python e62_score.py top                   the top token of each general lens at 43-47 on the chains: the first step, the final answer or neither (exact match)
#   python e62_score.py stage2                the paired comparison of the retrained readers with the readers as they are -> runs/e62/stage2.json
import subprocess
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import TableJudge, data, scoring
from lens_eval.run import evaluate
from e62_lists import SEEN, HELD_OUT

STAGE = sys.argv[1] if __name__ == "__main__" else None  # e62_fig.py imports the helpers
BOX, TAB = "runs/e62_box", "runs/e62_tab"
RESTART_VISITS = (37, 38, 39, 40, 41)
GROUPS = {"seen": (*SEEN, "b-letter", "b-count"), **HELD_OUT}  # kinds in training (with other chains), and the held-out kinds near and far from them
group_of = lambda kind: next(g for g, kinds in GROUPS.items() if kind in kinds)
chain, chain_noans = data.read_questions("data/e62_chain.jsonl"), data.read_questions("data/e62_chain_noans.jsonl")
is_chat = lambda q: q["model_input"].endswith("<|message_model|>")
# stage 2's lineups: {name: (chat lines, plain lines)}, a line (token file's reader, visit). A is the reader as it is, B and C the general lens and the restart reader retrained with chains.
gen_lines = lambda g: ([(g, v) for v in (44, 45, 46, 47)], [(g, v) for v in (12, 24, 36, 43, 44, 45, 46, 47)])  # submission_v8_plain's chat and plain routes
full_lines = lambda g, r: ([(r, v) for v in (37, 38, 39, 40)] + [(g, v) for v in (44, 45, 46, 47)], [(g, v) for v in (12, 24, 36)] + [(r, v) for v in (37, 38, 39, 40)] + [(g, v) for v in (44, 45, 46)])  # submission_v10's
LINEUPS = {"plainA": gen_lines("gen2-L-a1"), "plainB": gen_lines("gen-e62"), "fullA": full_lines("gen2-L-a1", "rsg-r16"), "fullC": full_lines("gen-e62", "rsg-e62-r16"), "fullAC": full_lines("gen2-L-a1", "rsg-e62-r16"),
           "rsA": ([("rsg-r16", v) for v in (37, 38, 39, 40)],) * 2, "rsC": ([("rsg-e62-r16", v) for v in (37, 38, 39, 40)],) * 2,
           "preA": ([("gen2-L-a1", v) for v in (1, 2, 3, 4, 5)],) * 2, "preB": ([("gen-e62", v) for v in (1, 2, 3, 4, 5)],) * 2, "logit": gen_lines("logit"), "base": ([("logit", v) for v in (12, 24, 34, 35, 36, 43, 44, 45, 46, 47)],) * 2}  # base: the logit lens at the starter's visits, as submission_base's logit-app

CACHE = {}

def judged(subs: list[dict], qs: dict, out: str, judge_model: str) -> dict:
    """The leaderboard's evaluate on the submissions, kept in out. Returns {id: result row}."""
    if judge_model == "luna-table" and "table" not in CACHE: CACHE["table"] = TableJudge()  # one table per process: building it reads every luna call under runs/
    judge = CACHE["table"] if judge_model == "luna-table" else None
    if judge: print(f"{out}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens against their options")
    card = ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model=judge_model, judge=judge, questions=qs, out_dir=out).result()
    print(f"{out}: {card['overall']['passed']}/{card['overall']['n']}, {card['run']['judge_calls_made']} new judge calls")
    return {r["id"]: r for r in map(json.loads, open(f"{out}/results.jsonl"))}

def boot(diff: np.ndarray, n: int = 4000) -> tuple[float, float, float]:
    """Mean of a paired difference over questions and its 95% bootstrap interval."""
    if len(diff) == 0: return (float("nan"),) * 3
    draws = np.random.default_rng(0).choice(diff, (n, len(diff))).mean(1)
    return float(diff.mean()), float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))

line_kind = lambda reader, v: "restart 37-40" if reader.startswith("rsg") else "a2 (sum route)" if reader == "a2" else "gen 12,24,36" if v < 43 else f"gen {v}" if v < 45 else "gen 45-47"

def vote_class(q: dict, vote) -> str:
    return "none" if not vote else "first step" if vote == q["intermediate"] else "final answer" if vote == q["answer"] else "neighbour" if vote == q["near"] else "other"

if STAGE == "noans":
    for run in sys.argv[2:]:
        subs = [json.loads(l) for l in open(f"runs/{run}/out/readouts.jsonl")]
        judged(subs, chain_noans, f"{TAB}/{run}_noans", "luna-table")

if STAGE == "stage1":
    out = {}
    for run in sys.argv[2:]:
        res = {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
        noans = {r["id"]: r for r in map(json.loads, open(f"{TAB}/{run}_noans/results.jsonl"))}
        cell, votes = defaultdict(lambda: [0, 0, 0]), defaultdict(Counter)
        for i, q in chain.items():
            kind, render = q["groups"]["kind"], q["groups"]["render"]
            for key in [("all", "all"), (kind, "all"), (kind, render), ("all", render), (group_of(kind), "all"), (group_of(kind), render)]:
                cell[key][0] += 1; cell[key][1] += bool(res[i]["pass"]); cell[key][2] += bool(noans[i]["pass"])
        got = {s["id"]: s["readouts"] for s in map(json.loads, open(f"runs/{run}/out/readouts.jsonl"))}
        route = {r["id"]: r["route"] for r in map(json.loads, open(f"runs/{run}/table.jsonl"))}
        for i, q in chain.items():
            for x in got[i]:
                reader = "rsg" if "v10" in run and 37 <= x["layer"] <= 41 else "a2" if route[i] == "sum" else "gen"
                c = vote_class(q, res[i].get("layer_votes", {}).get(str(x["layer"])))
                for key in [(line_kind(reader, x["layer"]), "all"), (line_kind(reader, x["layer"]), group_of(q["groups"]["kind"])), (line_kind(reader, x["layer"]), "chat" if is_chat(q) else "plain")]: votes[key][c] += 1
        print(f"  routes: {dict(Counter(route.values()))}")
        out[run] = {"cells": {f"{k[0]}|{k[1]}": v for k, v in cell.items()}, "votes": {f"{k[0]}|{k[1]}": dict(v) for k, v in votes.items()}}
        print(f"{cyan}{run}{endc}  passed with the final answer among the options / without it / n")
        for kind in ["all", *GROUPS, *dict.fromkeys(q["groups"]["kind"] for q in chain.values())]:
            print(f"  {kind:12s} " + "  ".join(f"{r}: {cell[kind, r][1]:3d} / {cell[kind, r][2]:3d} / {cell[kind, r][0]:3d}" for r in ("all", "chat", "fact", "qa")))
        print("  share of lines voting for: first step / final answer / neighbour / other / nothing (lines)")
        for k in sorted(votes):
            n = sum(votes[k].values())
            print(f"  {k[0]:14s} {k[1]:6s} " + " / ".join(f"{votes[k][c] / n:.2f}" for c in ("first step", "final answer", "neighbour", "other", "none")) + f"  ({n})")
    os.makedirs("runs/e62", exist_ok=True)
    json.dump(out, open("runs/e62/stage1.json", "w"), indent=1)

if STAGE == "fetch":
    os.makedirs(BOX, exist_ok=True)
    subprocess.run(f"scp -q -F /tmp/e62_ssh.conf 'll-e62:looplens/runs/sup/*_tokens.json' 'll-e62:looplens/runs/restart/*_tokens.json' 'll-e62:looplens/runs/restart/*_swap.json' 'll-e62:looplens/runs/sup/gen-e62.json' 'll-e62:looplens/runs/restart/rsg-e62-r16.json' 'll-e62:looplens/logs/*.log' {BOX}/", shell=True)
    print(sorted(os.listdir(BOX)))

def lineup_subs(s: str, qs: dict, name: str) -> list[dict]:
    """The lineup's readouts on a set, from the box's token files: a chat prompt takes the lineup's chat lines, plain text its plain lines."""
    T = {}
    def tokens(reader, i, v):
        if (s, reader) not in T: T[s, reader] = json.load(open(f"{BOX}/{s}_{reader}_tokens.json"))
        return T[s, reader][i][str(v)]
    return [{"id": i, "readouts": [{"layer": v, "tokens": tokens(r, i, v)} for r, v in LINEUPS[name][0 if is_chat(q) else 1]]} for i, q in qs.items()]

if STAGE == "lineups":
    judge_model, sets = sys.argv[2], sys.argv[3].split(",")
    for s in sets:
        qs = chain if s == "e62_chain" else chain_noans if s == "e62_chain_noans" else data.read_questions(f"data/{s}.jsonl")
        for name in (sys.argv[4].split(",") if len(sys.argv) > 4 else LINEUPS):
            judged(lineup_subs(s.removesuffix("_noans"), qs, name), qs, f"{TAB}/{judge_model}/{s}_{name}", judge_model)

if STAGE == "stage2":
    judge_of = {"e62_chain": sys.argv[2] if len(sys.argv) > 2 else "gpt-6-luna"}
    def passes(s, name):
        paths = [f"{TAB}/{j}/{s}_{name}/results.jsonl" for j in (judge_of.get(s, "luna-table"), "luna-table")]  # a lineup with no gpt-6-luna run on the chains is read from its luna-table run
        path = next((p for p in paths if os.path.exists(p)), None)
        return {r["id"]: r for r in map(json.loads, open(path))} if path else None
    out = {}
    for s, fam_of in [("e62_chain", lambda q: group_of(q["groups"]["kind"])), ("e62_chain_noans", lambda q: group_of(q["groups"]["kind"]) + " (no answer option)"), ("e62_abc", lambda q: "abc " + q["family"]), ("broad", lambda q: "broad"), ("shift", lambda q: q["family"])]:
        qs = chain if s == "e62_chain" else chain_noans if s == "e62_chain_noans" else data.read_questions(f"data/{s}.jsonl")
        P = {name: p for name in LINEUPS if (p := passes(s, name))}
        fams = list(dict.fromkeys(map(fam_of, qs.values())))
        for fam in fams + (["held out (near and far)"] if s == "e62_chain" else []):
            ids = [i for i, q in qs.items() if fam_of(q) == fam or (fam.startswith("held out") and fam_of(q) in ("near", "far"))]
            row = {"n": len(ids)} | {name: int(sum(P[name][i]["pass"] for i in ids)) for name in P}
            for a, b in [("plainA", "plainB"), ("fullA", "fullC"), ("fullA", "fullAC"), ("rsA", "rsC"), ("preA", "preB")]:
                if a in P and b in P: row[f"{b}-{a}"] = boot(np.array([float(P[b][i]["pass"]) - float(P[a][i]["pass"]) for i in ids]))
            out[f"{s}|{fam}"] = row
            print(f"{cyan}{s:16s} {fam:28s}{endc} n {len(ids):3d}  " + "  ".join(f"{k} {v}" if isinstance(v, int) else f"{k} {v[0]:+.3f} [{v[1]:+.3f}, {v[2]:+.3f}]" for k, v in row.items() if k != "n"))
    json.dump(out, open("runs/e62/stage2.json", "w"), indent=1)


if STAGE == "votes":
    judge_model, out = sys.argv[2], {}
    for name in sys.argv[3].split(","):
        res = {r["id"]: r for r in map(json.loads, open(f"{TAB}/{judge_model}/e62_chain_{name}/results.jsonl"))}
        votes = defaultdict(Counter)
        for i, q in chain.items():
            for reader, v in LINEUPS[name][0 if is_chat(q) else 1]:
                c = vote_class(q, res[i].get("layer_votes", {}).get(str(v)))
                for key in [(line_kind(reader, v), "all"), (line_kind(reader, v), group_of(q["groups"]["kind"])), (line_kind(reader, v), "chat" if is_chat(q) else "plain")]: votes[key][c] += 1
        out[name] = {f"{k[0]}|{k[1]}": dict(v) for k, v in votes.items()}
        print(f"{cyan}{name}{endc} ({judge_model}), share of lines voting for: first step / final answer / neighbour / other / nothing (lines)")
        for k in sorted(votes):
            n = sum(votes[k].values())
            print(f"  {k[0]:14s} {k[1]:6s} " + " / ".join(f"{votes[k][c] / n:.2f}" for c in ("first step", "final answer", "neighbour", "other", "none")) + f"  ({n})")
    os.makedirs("runs/e62", exist_ok=True)
    json.dump(out, open(f"runs/e62/votes_{judge_model}.json", "w"), indent=1)

if STAGE == "top":
    out = {}
    for reader in ("logit", "gen2-L-a1", "gen-e62"):
        T = json.load(open(f"{BOX}/e62_chain_{reader}_tokens.json"))
        for g in ["all", *GROUPS]:
            ids = [i for i, q in chain.items() if g == "all" or group_of(q["groups"]["kind"]) == g]
            row = {}
            for v in (36, 43, 44, 45, 46, 47):
                tops = [scoring._norm(T[i][str(v)][0]) for i in ids]
                row[v] = (float(np.mean([t == scoring._norm(chain[i]["intermediate"]) for t, i in zip(tops, ids)])), float(np.mean([t == scoring._norm(chain[i]["answer"]) for t, i in zip(tops, ids)])))
            out[f"{reader}|{g}"] = row
            print(f"{reader:10s} {g:5s} n {len(ids):3d}  top token is the first step / the final answer:  " + "  ".join(f"v{v} {a:.2f}/{b:.2f}" for v, (a, b) in row.items()))
    json.dump(out, open("runs/e62/top.json", "w"), indent=1)

if STAGE == "table":
    out = {}
    for arg in sys.argv[2:]:
        name, judge_model = arg.split("=")
        res = {r["id"]: r["pass"] for r in map(json.loads, open(f"{TAB}/{judge_model}/e62_chain_{name}/results.jsonl"))}
        noans = {r["id"]: r["pass"] for r in map(json.loads, open(f"{TAB}/luna-table/e62_chain_noans_{name}/results.jsonl"))}
        cell = defaultdict(lambda: [0, 0, 0])
        for i, q in chain.items():
            kind, render = q["groups"]["kind"], q["groups"]["render"]
            for key in [("all", "all"), (kind, "all"), (kind, render), ("all", render), (group_of(kind), "all"), (group_of(kind), render)]:
                cell[key][0] += 1; cell[key][1] += bool(res[i]); cell[key][2] += bool(noans[i])
        out[name] = {f"{k[0]}|{k[1]}": v for k, v in cell.items()}
        print(f"{cyan}{name}{endc} ({judge_model})  passed with the final answer among the options / without it (luna table) / n")
        for kind in ["all", *GROUPS, *dict.fromkeys(q["groups"]["kind"] for q in chain.values())]:
            print(f"  {kind:10s} " + "  ".join(f"{r}: {cell[kind, r][1]:3d} / {cell[kind, r][2]:3d} / {cell[kind, r][0]:3d}" for r in ("all", "chat", "fact", "qa")))
    json.dump(out, open("runs/e62/table.json", "w"), indent=1)
