#%% E87: lineups that mix restart readers by visit, scored from per-line votes with the luna table (which judges each line on its own, so a vote recount is exact for it).
#   python e87_mix.py lines <reader> [set ...]   every line of a reader (all its visits, from runs/e87/box/<set>_<reader>_tokens.json) judged alone -> runs/e87_sub/luna-table/<set>_<reader>_lines/
#                                                (LINES_JUDGE=gpt-6-luna judges with luna instead, into runs/e87_sub/gpt-6-luna/)
#   python e87_mix.py search                     every lineup of the form {restart visit: v10's reader, a new reader, or none} + any of the pass-2 lines 26-29 + the cut lineup's stored lines,
#                                                for the chat and plain routes (the sum route stays v10's), chosen on half of the questions and scored on the other half -> runs/e87/mix.json
#   python e87_mix.py show <spec>                one lineup's table by family, e.g. 37=rsg-r16,38=rsg-r16,39=rsg-e87w-r16,40=rsg-e87w-r16,26=rsg-e87p2-r16 (the same for chat and plain)
# The stored lines' votes (12, 24, 36, 44) come from e87_score.py's cut runs of v10's reader. One-token golds only.
import hashlib
import itertools
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import TableJudge, data
from lens_eval.run import evaluate
from e84_check import n_sp

STAGE = sys.argv[1]
BOX, TAB = "runs/e87/box", "runs/e87_sub/luna-table"
SETS = {"e84": (["e84_v10", "e84p_v10"], "e84"), "um": (["evr_um_v10"], "um"), "umgen": (["evr_umgen_v10"], "umgen"), "abc": (["s4_v9_abc", "s4_v9c_chat"], "e62_abc"), "broad": (["s4_v9_broad", "s4_v9c_chat"], "broad"),
        "shift": (["s4_v9_shift", "s4_v9c_chat"], "shift"), "cand": (["s4_v9_cand", "s4_v9c_chat"], "cand"), "cand2": (["s4_v9_cand2", "s4_v9c_chat"], "cand2"), "chain": (["e62_v10"], "e62_chain"), "ans": (["e61_v10_swap"], None)}
OLD, NEW, P2 = "rsg-r16", ["rsg-e87w-r16", "rsg-e87v-r16", "rsg-e87-r16"], "rsg-e87p2-r16"
PN, P3 = "rsg-e87pn-r16", "rsg-e87p3-r16"  # pass 2 without the new rows (26-29), and the first block of pass 3 (30, 32, 34, 35)
HELD = json.load(open("runs/e51_score_one.json"))["HELD"]
FAMS_NEW = ["um", "umg", "g-user", "g-topic", "g-emo", "g-lang", "g-art", "g-mlt", "g-held", "g-poem"]
GUARD = ["arith2-eq", "readout", "multihop", "broad"]

def v10(s: str) -> tuple[dict, dict]:
    """v10 on NDIF for a set: {id: question row}, {id: route} (sum: 5 lines; plain: a line at 12; else chat)."""
    if s == "ans":
        rows, reads = data.read_questions("runs/e61_v10_swap/rows.jsonl"), {r["id"]: r["readouts"] for r in map(json.loads, open("runs/e61_v10_swap/readouts.jsonl"))}
    else:
        rows, reads = {}, {}
        for run in SETS[s][0]:
            over = run == "s4_v9c_chat"
            if not over: rows |= data.read_questions(f"runs/{run}/rows.jsonl")
            reads |= {r["id"]: r["readouts"] for r in map(json.loads, open(f"runs/{run}/out/readouts.jsonl")) if not over or r["id"] in rows}
    route = {i: "sum" if len(reads[i]) == 5 else "plain" if reads[i][0]["layer"] == 12 else "chat" for i in rows}
    return rows, route

if STAGE == "lines":
    rd, model = sys.argv[2], os.environ.get("LINES_JUDGE", "luna-table")
    judge, TAB = (TableJudge(), TAB) if model == "luna-table" else (None, f"runs/e87_sub/{model}")
    for s in sys.argv[3:] or list(SETS):
        rows, _ = v10(s)
        box = {k: json.load(open(f"{BOX}/{SETS[k][1]}_{rd}_tokens.json")) for k in (["abc", "shift", "cand", "cand2"] if s == "ans" else [s])}
        top = lambda i: box[i.split("|")[0]][i.split("|")[1]] if s == "ans" else box[s][i]
        subs = [{"id": i, "readouts": [{"layer": int(v), "tokens": toks} for v, toks in top(i).items()]} for i in rows]
        out = f"{TAB}/{s}_{rd}_lines"
        ThreadPoolExecutor().submit(evaluate, subs, name=os.path.basename(out), model=model, judge=judge, questions=rows, out_dir=out).result()
        print(f"{green}{out}{endc}", flush=True)
    sys.exit()

#%% the votes: per question, each line's option (index into the question's options, -1 for no vote)
Q = []  # (set, id, family, route, gold index, {(reader or "stored", visit): option index})
for s in SETS:
    rows, route = v10(s)
    votes = defaultdict(dict)
    for rd in [OLD, *NEW, P2, PN, P3]:
        for r in map(json.loads, open(f"{TAB}/{s}_{rd}_lines/results.jsonl")):
            for v, o in r["layer_votes"].items(): votes[r["id"]][rd, int(v)] = rows[r["id"]]["options"].index(o)
    for r in map(json.loads, open(f"{TAB}/{s}_{OLD}_cut/results.jsonl")):
        for v, o in r["layer_votes"].items():
            if int(v) in (12, 24, 36, 44): votes[r["id"]]["stored", int(v)] = rows[r["id"]]["options"].index(o)
    for i, q in rows.items():
        if n_sp(q["intermediate"]) != 1: continue
        fam = "broad" if s == "broad" else "ans:" + q["family"] if s == "ans" else q["family"]
        Q.append((s, i, fam, route[i], q["options"].index(q["intermediate"]), votes[i]))
fams = list(dict.fromkeys(q[2] for q in Q))
F = np.array([fams.index(q[2]) for q in Q])
gold = np.array([q[4] for q in Q])
is_route = {r: np.array([q[3] == r for q in Q]) for r in ("chat", "plain", "sum")}
half = np.array([int(hashlib.md5(q[1].encode()).hexdigest(), 16) % 2 == 0 for q in Q])
LINES = [(rd, v) for rd in [OLD, *NEW] for v in (37, 38, 39, 40, 41)] + [(rd, v) for rd in (P2, PN) for v in (26, 27, 28, 29)] + [(P3, v) for v in (30, 32, 34, 35)] + [("stored", v) for v in (12, 24, 36, 44)]
V = np.array([[q[5].get(l, -1) for l in LINES] for q in Q])  # [questions, lines]
onehot = (V[:, :, None] == np.arange(5)).astype(np.int16)  # [questions, lines, 5 options]

def passed(lines: list) -> np.ndarray:
    """Per question, whether the gold has strictly more votes than any other option among these lines."""
    c = onehot[:, [LINES.index(l) for l in lines]].sum(1)
    g = c[np.arange(len(Q)), gold]
    c[np.arange(len(Q)), gold] = -1
    return g > c.max(1)

STORED = {"chat": [("stored", 44)], "plain": [("stored", v) for v in (12, 24, 36, 44)], "sum": [("stored", 44)]}
SUM = passed([(OLD, v) for v in (37, 38, 39, 40)] + STORED["sum"])  # the sum route stays as it is
base = {r: passed([(OLD, v) for v in (37, 38, 39, 40)] + STORED[r]) for r in ("chat", "plain")}

def whole(chat: np.ndarray, plain: np.ndarray) -> np.ndarray:
    return np.where(is_route["sum"], SUM, np.where(is_route["chat"], chat, plain))

def rates(p: np.ndarray, mask=None) -> dict:
    mask = np.ones(len(Q), bool) if mask is None else mask
    by = {f: p[mask & (F == k)].mean() for k, f in enumerate(fams) if (mask & (F == k)).sum() >= 5}
    groups = {"S_one": [f for f in HELD if f in by], "S_new": [f for f in FAMS_NEW if f in by], "ans": [f for f in by if f.startswith("ans:") or f.startswith("sc-")]}
    out = {k: float(np.mean([by[f] for f in fs])) for k, fs in groups.items()}
    return out | {"mean": float(np.mean(list(out.values()))), "guards": int(p[mask & np.isin(F, [fams.index(f) for f in GUARD])].sum())}

def table(p: np.ndarray, ref: np.ndarray):
    for k, f in enumerate(fams):
        m = F == k
        if p[m].sum() != ref[m].sum() or f in GUARD: print(f"{f:14s} n {m.sum():4d}  v10 cut {ref[m].sum():4d}  this {p[m].sum():4d}  +{(p & ~ref)[m].sum()}/-{(ref & ~p)[m].sum()}")
    print(f"{cyan}v10 cut {rates(ref)}\nthis    {rates(p)}{endc}")

def parse(spec: str) -> list:
    return [(rd, int(v)) for v, rd in (x.split("=") for x in spec.split(","))]

if STAGE == "show":
    lines = parse(sys.argv[2])
    table(whole(passed(lines + STORED["chat"]), passed(lines + STORED["plain"])), whole(base["chat"], base["plain"]))

if STAGE == "search":
    ref = whole(base["chat"], base["plain"])
    print(f"{bold}{len(Q)} one-token questions; v10 with the cut lineup: {rates(ref)}{endc}")
    best = {}
    for new in NEW:
        cands = []
        for pick in itertools.product([None, OLD, new], repeat=5):
            rs = [(rd, v) for rd, v in zip(pick, (37, 38, 39, 40, 41)) if rd]
            for k in range(5):
                for p2 in itertools.combinations((26, 27, 28, 29), k):
                    lines = rs + [(P2, v) for v in p2]
                    if not lines or len(lines) + 4 > 10: continue
                    p = whole(passed(lines + STORED["chat"]), passed(lines + STORED["plain"]))
                    a, b = rates(p, half), rates(p, ~half)
                    cands.append((lines, a, b, rates(p)))
        for name, fit, test in [("fit on half A, scored on half B", 1, 2), ("fit on half B, scored on half A", 2, 1)]:
            top = max(cands, key=lambda c: c[fit]["mean"])
            print(f"{cyan}{new}, {name}{endc}: {','.join(f'{v}={rd}' for rd, v in top[0])}\n   fit {top[fit]}\n   test {top[test]}\n   v10 cut on the test half {rates(ref, ~half if test == 2 else half)}")
        top = sorted(cands, key=lambda c: -c[3]["mean"])[:5]
        for lines, _, _, r in top: print(f"{gray}   all questions {r['mean']:.4f} S_one {r['S_one']:.3f} S_new {r['S_new']:.3f} ans {r['ans']:.3f} guards {r['guards']}: {','.join(f'{v}={rd}' for rd, v in lines)}{endc}")
        best[new] = [{"lines": [f"{v}={rd}" for rd, v in lines], **r} for lines, _, _, r in top]
    json.dump(best, open("runs/e87/mix.json", "w"), indent=1)

if STAGE == "votes":  # python e87_mix.py votes [family ...]: per family, the share of questions on which each line votes for the gold, and for another option
    want = sys.argv[2:] or fams
    for kind, hit in [("gold", V == gold[:, None]), ("another option", (V >= 0) & (V != gold[:, None]))]:
        print(f"{bold}share of questions on which the line votes for {kind}{endc}\n{'family':12s} {'n':>4s} " + " ".join(f"{(rd[4:9] if rd != 'stored' else 'gen')[:5]:>5s}" for rd, v in LINES) + f"\n{'':17s} " + " ".join(f"{v:5d}" for rd, v in LINES))
        for f in want:
            m = F == fams.index(f)
            print(f"{f:12s} {m.sum():4d} " + " ".join(f"{hit[m, j].mean():5.2f}" for j in range(len(LINES))))

if STAGE == "greedy":  # python e87_mix.py greedy [lines, default 6]: restart lines added one at a time (one reader per visit), each the one that most raises the mean on the fitting questions
    n, ref = int(sys.argv[2]) if len(sys.argv) > 2 else 6, whole(base["chat"], base["plain"])
    cands = [l for l in LINES if l[0] != "stored"]
    for name, fit, test in [("fit on half A", half, ~half), ("fit on half B", ~half, half), ("fit on all", np.ones(len(Q), bool), np.ones(len(Q), bool))]:
        lines = []
        for _ in range(n):
            score = lambda ls: rates(whole(passed(ls + STORED["chat"]), passed(ls + STORED["plain"])), fit)["mean"]
            lines.append(max((l for l in cands if l[1] not in {v for _, v in lines}), key=lambda l: score(lines + [l])))
            p = whole(passed(lines + STORED["chat"]), passed(lines + STORED["plain"]))
            print(f"{gray}{name}: +{lines[-1][1]}={lines[-1][0]}  fit {rates(p, fit)['mean']:.4f}  test {rates(p, test)['mean']:.4f}{endc}")
        r = rates(whole(passed(lines + STORED["chat"]), passed(lines + STORED["plain"])), test)
        print(f"{cyan}{name}: {','.join(f'{v}={rd}' for rd, v in sorted(lines, key=lambda l: l[1]))}\n   test {r}\n   v10 cut on the same questions {rates(ref, test)}{endc}")
