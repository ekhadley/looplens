#%% E91 on E92's bank: the coda readers' lines and v11m's, on data/e92.jsonl, each line judged alone, then recounted into lineups.
#   python e91_e92.py <judge> <reader> ...    judge: luna-table or gpt-6-luna. Readers' top 10 from runs/e91/box/e92_<reader>_tokens.json (e91_box.py read); v11m's NDIF readouts of
#                                             the held-out kinds from runs/e92_v11m (mossy-weasel's harness run). Judged lines -> runs/e91/e92_<judge>/<reader>/; tables -> runs/e91/e92_<judge>.json
# Per line: the share of questions on which it votes for the gold, per kind. Per entry (plurality vote of the lines' votes, the gold strictly ahead), on the held-out kinds where v11m
# has readouts: v11m as it is; each reader's lines with v11m's stored-state lines (gen 44 on chat and sum, gen 12, 24, 36, 44 on plain; a stored line drops out where the reader has a
# line at its visit) and no restart lines; and v11m with a coda reader's 43, 45 and 46 added on the chat route. The route is read off v11m's readouts (5 lines: sum; a line at 12: plain).
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import TableJudge, data
from lens_eval.run import evaluate

JUDGE, READERS = sys.argv[1], sys.argv[2:]
OUT = f"runs/e91/e92_{JUDGE}"
rows = data.read_questions("data/e92.jsonl")
held = data.read_questions("runs/e92_v11m/rows.jsonl")
kind = {i: q["family"] for i, q in rows.items()}
v11m_reads = {r["id"]: r["readouts"] for r in map(json.loads, open("runs/e92_v11m/out/readouts.jsonl"))}
route = {i: "sum" if len(r) == 5 else "plain" if r[0]["layer"] == 12 else "chat" for i, r in v11m_reads.items()}

def judge_lines(name, subs, qs):
    """{id: {visit: option index or -1}} with every line of subs judged on its own (the leaderboard's evaluate; its layer_votes are per line)."""
    out = f"{OUT}/{name}"
    judge = TableJudge() if JUDGE == "luna-table" else None
    if judge: print(f"{name}: luna has never judged {judge.unknown(qs, subs):.1%} of these tokens against their options")
    ThreadPoolExecutor().submit(evaluate, subs, name=name, model=JUDGE, judge=judge, questions=qs, out_dir=out).result()
    res = list(map(json.loads, open(f"{out}/results.jsonl")))
    failed = sum(r.get("status") == "judge_failed" for r in res)
    assert not failed, f"{name}: {failed} judge_failed rows"
    return {r["id"]: {int(v): qs[r["id"]]["options"].index(o) for v, o in r["layer_votes"].items()} for r in res}

votes = {"v11m": judge_lines("v11m", [{"id": i, "readouts": r} for i, r in v11m_reads.items()], held)}
for rd in READERS:
    box = json.load(open(f"runs/e91/box/e92_{rd}_tokens.json"))
    qs = rows if JUDGE == "luna-table" else held  # with gpt-6-luna only the held-out kinds, which are all the entries are scored on
    votes[rd] = judge_lines(rd, [{"id": i, "readouts": [{"layer": int(v), "tokens": t} for v, t in box[i].items()]} for i in qs], qs)

gold = {i: q["options"].index(q["intermediate"]) for i, q in rows.items()}
kinds = sorted(set(kind.values()), key=lambda k: (k not in {held[i]["family"] for i in held}, k))
HELD_KINDS = sorted({held[i]["family"] for i in held})
out = {"lines": {}, "entries": {}}
print(f"{bold}per line, share of questions voting for the gold; held-out kinds first ({', '.join(HELD_KINDS)}){endc}")
print(f"{'line':22s} " + " ".join(f"{k[4:]:>9s}" for k in kinds))
for rd in READERS + ["v11m"]:
    ids = list(votes[rd])
    for v in sorted({v for i in ids for v in votes[rd][i]}):
        rate = {k: np.mean([votes[rd][i].get(v, -1) == gold[i] for i in ids if kind[i] == k]) if any(kind[i] == k for i in ids) else float("nan") for k in kinds}
        out["lines"][f"{rd}@{v}"] = rate
        print(f"{rd + '@' + str(v):22s} " + " ".join(f"{rate[k]:9.2f}" for k in kinds))

def passed(i, lines):
    """Whether the gold has strictly the most votes among lines [(reader, visit)] for question i."""
    c = np.zeros(5, int)
    for rd, v in lines:
        o = votes[rd].get(i, {}).get(v, -1)
        if o >= 0: c[o] += 1
    g = c[gold[i]]
    c[gold[i]] = -1
    return g > c.max()

def lines_of(i):
    return [("v11m", r["layer"]) for r in v11m_reads[i]]

STORED = {"chat": (44,), "plain": (12, 24, 36, 44), "sum": (44,)}
entries = {"v11m": lambda i: lines_of(i), "v11m stored lines only": lambda i: [("v11m", v) for v in STORED[route[i]]]}
for rd in READERS:
    box_visits = sorted({int(v) for v in json.load(open(f"runs/e91/box/e92_{rd}_tokens.json"))[next(iter(held))]})
    for tag, use in [("all", box_visits), ("fixed", [38, 39, 40] if box_visits[0] < 42 else [43, 45, 46])]:
        entries[f"{rd} {','.join(map(str, use))} + stored, no restart"] = lambda i, use=use, rd=rd: [(rd, v) for v in use] + [("v11m", v) for v in STORED[route[i]] if v not in use]
    if box_visits[0] >= 42:
        entries[f"v11m + {rd} 43,45,46 on chat"] = lambda i, rd=rd: lines_of(i) + [(rd, v) for v in (43, 45, 46)] * (route[i] == "chat")
print(f"{bold}entries on the {len(held)} held-out questions, per kind and the mean over kinds{endc}")
print(f"{'entry':52s} " + " ".join(f"{k[4:]:>8s}" for k in HELD_KINDS) + "     mean")
for name, f in entries.items():
    p = {i: passed(i, f(i)) for i in held}
    rate = {k: float(np.mean([p[i] for i in held if held[i]["family"] == k])) for k in HELD_KINDS}
    out["entries"][name] = rate | {"mean": float(np.mean(list(rate.values())))}
    print(f"{name:52s} " + " ".join(f"{rate[k]:8.2f}" for k in HELD_KINDS) + f"   {out['entries'][name]['mean']:.3f}")
json.dump(out, open(f"{OUT}.json", "w"), indent=1)
