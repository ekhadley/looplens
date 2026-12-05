#%% E49: E45's two lineup changes to v5, tested away from the family each was found on, and a contrast line for same-type distractors.
#   python e49_lineups.py tab            every variant on every set, judged with the luna table: v5's own readout lines (NDIF for cand, cand2, broad; the box for clean)
#                                        with some lines swapped for lines from stored states (e49_tops.py, runs/e45/tops). Prints per group and the paired counts against v5.
#   python e49_lineups.py luna <arm>...  gpt-6-luna on the questions whose readout an arm changes, for the arm and for v5 again (a second luna draw of v5, the noise control).
#   python e49_lineups.py ws             change 2: lineups without restart lines at the last token and at the token where the last word starts, where that differs (table and luna).
# Variants are chosen on the selection sets (cand, clean dev) and scored on the test sets (clean holdout, cand2 without conj, broad).
import sys
from concurrent.futures import ThreadPoolExecutor

from mechtools import *

from utils import tok, TableJudge, data, stratum, evaluate
from lineups import VOCAB
from e49_tops import word_start, is_chat

V5RUN = {"clean": "runs/clean_sup-v5-rsa2", "cand": "runs/cand_v5-rsa2_ndif", "cand2": "runs/cand2_v5", "broad": "runs/broad_v5-rsa2_ndif"}
ROUTE = {(44, 45, 46, 47): "chat", (12, 24, 36, 37, 38, 39, 40, 44, 45, 46): "plain", (37, 38, 39, 40, 44): "sum"}
keep = lambda *vs: [("v5", v) for v in vs]
lens = lambda name, *vs: [(name, v) for v in vs]
RS, CHAT = keep(37, 38, 39, 40), keep(44, 45, 46, 47)
VARIANTS = {  # name -> {route: [(lens, visit)]}; "v5" keeps v5's line at that visit, a route not given stays as v5 has it
    "v5": {},
    "C+j43": {"chat": lens("jmean", 43) + CHAT},
    "C+j41-43": {"chat": lens("jmean", 41, 42, 43) + CHAT},
    "C+j38-43": {"chat": lens("jmean", 38, 39, 40, 41, 42, 43) + CHAT},
    "C+l41-43": {"chat": lens("logit", 41, 42, 43) + CHAT},
    "C+con40-43": {"chat": lens("con", 40, 41, 42, 43) + CHAT},
    "C con44-47": {"chat": lens("con", 44, 45, 46, 47)},
    "C g44,45+con46,47": {"chat": keep(44, 45) + lens("con", 46, 47)},
    "P j41-43": {"plain": RS + lens("jmean", 41, 42, 43) + keep(44, 45, 46)},
    "P l41-43": {"plain": RS + lens("logit", 41, 42, 43) + keep(44, 45, 46)},
    "P g36,j43,47": {"plain": keep(36) + RS + lens("jmean", 43) + keep(44, 45, 46) + lens("jmean", 47)},
    "P g24,36,j43": {"plain": keep(24, 36) + RS + lens("jmean", 43) + keep(44, 45, 46)},
    "P j42,43,47": {"plain": RS + lens("jmean", 42, 43) + keep(44, 45, 46) + lens("jmean", 47)},
    "P j44-46": {"plain": keep(12, 24, 36) + RS + lens("jmean", 44, 45, 46)},
}
SELECT, TEST = ("cand", "clean:dev"), ("clean:holdout", "cand2", "broad")
JUDGE = TableJudge()
os.makedirs("runs/e49", exist_ok=True)

def tokens(ids):
    return [VOCAB[j] or tok.convert_ids_to_tokens(j) for j in ids]

def load(s):
    qs = data.read_questions(f"data/{s}.jsonl")
    v5 = {r["id"]: r["readouts"] for r in map(json.loads, open(f"{V5RUN[s]}/{'submissions.jsonl' if s == 'clean' else 'out/readouts.jsonl'}"))}
    luna = {r["id"]: r["pass"] for r in map(json.loads, open(f"{V5RUN[s]}/results.jsonl"))}
    qs = {i: q for i, q in qs.items() if q["family"] != "conj"}  # conj: phrase golds no token readout passes (E47), and no stored states
    return qs, v5, luna

def group(s, q):
    if s != "clean": return q["family"]
    g = stratum(q)
    return {"readout-entity": "B entity", "readout-processing": "B processing", "multihop": "C two-hop"}.get(g, "two-hop (ours)" if q["family"] == "multihop" else q["family"])

class Lines:
    """New lines at v5's read position: the box tops for clean and broad, e45's NDIF tops for cand and cand2 (last position: the appended token for chat), contrast lines from e49_tops.py."""
    def __init__(self, s):
        self.s, self.box = s, t.load(f"runs/e49/box_{s}.pt") if s in ("clean", "broad") else None
        self.con = t.load(f"runs/e49/contrast_{s}.pt")
    def __call__(self, i, name, v):
        if name == "con": return tokens(self.con[i]["con"][v - 40].tolist())
        if self.box is not None: return tokens(self.box[i][name][v].tolist())
        return tokens(t.load(f"runs/e45/tops/{name}/{i}.pt")["top"][v, -1].tolist())

def build(s, variant, qs, v5, L):
    """{id: readouts} of a variant."""
    out = {}
    for i in qs:
        have = {x["layer"]: x["tokens"] for x in v5[i]}
        spec = VARIANTS[variant].get(ROUTE[tuple(sorted(have))])
        out[i] = v5[i] if spec is None else [{"layer": v, "tokens": have[v] if name == "v5" else L(i, name, v)} for name, v in sorted(spec, key=lambda x: x[1])]
    return out

def judge(s, name, qs, ro, model="luna-table"):
    """{id: pass} for readouts ro, judged in runs/e49/<model>_<s>_<name>/."""
    subs = [{"id": i, "readouts": ro[i]} for i in qs]
    judge = JUDGE if model == "luna-table" else None
    if judge: unk = judge.unknown(qs, subs)
    out = f"runs/e49/{'tab' if judge else 'luna'}_{s}_{name.replace(' ', '_').replace(',', '_')}"
    ThreadPoolExecutor().submit(evaluate, subs, name=f"e49_{s}_{name}", model=model, judge=judge, questions=qs, out_dir=out).result()
    return {r["id"]: r["pass"] for r in map(json.loads, open(f"{out}/results.jsonl"))}, (unk if judge else None)

def where(s, q):
    return f"clean:{q['split']}" if s == "clean" else s

def report(rows, arms, base="v5"):
    """rows: [(place, group, id, {arm: pass})]. Prints passes per (place, group) and the paired counts of each arm against base."""
    cells = defaultdict(list)
    for place, g, i, p in rows: cells[place, g].append(p)
    print(f"{'place / group':34s} {'n':>4s} " + " ".join(f"{a[:17]:>17s}" for a in arms))
    for (place, g), ps in sorted(cells.items()):
        b = [p[base] for p in ps]
        txt = []
        for a in arms:
            x = [p[a] for p in ps]
            txt.append(f"{sum(x):4d} (+{sum(u and not w for u, w in zip(x, b)):2d}/-{sum(w and not u for u, w in zip(x, b)):2d})")
        print(f"{place + ' / ' + g:34s} {len(ps):4d} " + " ".join(f"{s:>17s}" for s in txt))

#%% every variant with the luna table
if __name__ == "__main__" and sys.argv[1] == "tab":
    rows, unk = [], defaultdict(dict)
    for s in V5RUN:
        qs, v5, _ = load(s)
        L, res = Lines(s), {}
        for a in VARIANTS: res[a], unk[s][a] = judge(s, a, qs, build(s, a, qs, v5, L))
        rows += [(where(s, q), group(s, q), i, {a: res[a][i] for a in VARIANTS}) for i, q in qs.items()]
    print("never judged by luna:", {s: {a: f"{u:.0%}" for a, u in d.items()} for s, d in unk.items()})
    for title, places in (("SELECTION (cand, clean dev)", SELECT), ("TEST (clean holdout, cand2, broad)", TEST)):
        print(f"\n{bold}{title}{endc}")
        report([r for r in rows if r[0] in places], list(VARIANTS))
        tot = {a: sum(r[3][a] for r in rows if r[0] in places) for a in VARIANTS}
        print("total passes:", tot)
    json.dump(rows, open("runs/e49/tab_rows.json", "w"))

#%% gpt-6-luna on the questions an arm changes, and v5 again on the same questions (a second luna draw of v5: luna flips verdicts on identical readouts)
def changed(arm):
    """{set: (qs, readouts)} restricted to the questions whose readout the arm changes."""
    out = {}
    for s in V5RUN:
        qs, v5, _ = load(s)
        ro = build(s, arm, qs, v5, Lines(s))
        out[s] = ({i: q for i, q in qs.items() if ro[i] != v5[i]}, ro)
    return out

if __name__ == "__main__" and sys.argv[1] == "luna":
    rows = []
    for arm in sys.argv[2:]:
        for s, (qs, ro) in changed(arm).items():
            if not qs: continue
            _, v5, first = load(s)
            p, _ = judge(s, arm, qs, ro, model="gpt-6-luna")
            p0, _ = judge(s, "v5 redraw", qs, v5, model="gpt-6-luna")  # cached across arms: the same id gets the same verdict
            rows += [(where(s, q), group(s, q), i, {"v5 first": first[i], "v5 redraw": p0[i], arm: p[i]}) for i, q in qs.items()]
        print(f"\n{bold}{arm}, gpt-6-luna, on the questions it changes{endc} (+/- against v5's first luna draw)")
        report([r for r in rows if arm in r[3]], ["v5 first", "v5 redraw", arm], base="v5 first")
        json.dump(rows, open(f"runs/e49/luna_rows_{arm.replace(' ', '_').replace(',', '_')}.json", "w"))
        rows = []

#%% change 2: read where the last word starts. Lineups without restart lines (they need the weights), from NDIF states at both positions, on the plain prompts where the rule moves the position.
WS_LINEUPS = {"gen 12,24,36,44-46": lens("gen", 12, 24, 36, 44, 45, 46), "gen 12,24,36 + jmean 44-46": lens("gen", 12, 24, 36) + lens("jmean", 44, 45, 46), "jmean 41-47": lens("jmean", *range(41, 48))}

def ws_readouts(s, qs):
    """{(lineup, at): {id: readouts}} for at in last, ws, over the questions where word_start moves the read position."""
    loc = t.load("runs/e49/local_clean.pt") if s == "clean" else None
    out = defaultdict(dict)
    for i, q in qs.items():
        if is_chat(q): continue
        ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
        w = word_start(ids)
        if w is None or w == len(ids) - 1: continue
        for at, pos in (("last", len(ids) - 1), ("ws", w)):
            get = (lambda name, v: loc[i][f"{name}@{at}"][v]) if loc else (lambda name, v: t.load(f"runs/e45/tops/{name}/{i}.pt")["top"][v, pos])
            for name, L in WS_LINEUPS.items(): out[name, at][i] = [{"layer": v, "tokens": tokens(get(src, v).tolist())} for src, v in L]
    return out

if __name__ == "__main__" and sys.argv[1] == "ws":
    model = sys.argv[2] if len(sys.argv) > 2 else "luna-table"
    rows, unk = [], {}
    for s in ("clean", "cand", "cand2"):
        qs, _, first = load(s)
        R = ws_readouts(s, qs)
        if not R: continue
        sub = {i: qs[i] for i in next(iter(R.values()))}
        res = {}
        for (name, at), ro in R.items():
            if model != "luna-table" and name != "gen 12,24,36,44-46": continue
            res[name, at], unk[s, name, at] = judge(s, f"ws {name} @{at}", sub, ro, model=model)
        rows += [(where(s, q), group(s, q), i, {"v5 (rs, last)": first[i], **{f"{n} @{a}": r[i] for (n, a), r in res.items()}}) for i, q in sub.items()]
    print("never judged by luna:", {k: f"{u:.0%}" for k, u in unk.items() if u is not None})
    arms = list(rows[0][3])
    report(rows, arms, base=arms[1])
    json.dump(rows, open(f"runs/e49/ws_rows_{model}.json", "w"))

#%% change 2 on NDIF with the restart lines: the state at a token does not depend on later tokens, so v5 read where the last word starts is v5 run on the prompt cut after
# that token. runs/e49/ws_rows.jsonl: each plain prompt where the rule moves the position, cut there (id + "~ws"), and clean's originals of the same questions (v5 on NDIF at
# the last token; cand's are in runs/cand_v5-rsa2_ndif). A cut whose text does not tokenize back to the same ids is left out.
if __name__ == "__main__" and sys.argv[1] == "wsdata":
    rows, dropped = [], 0
    for s in ("clean", "cand", "cand2"):
        for i, q in load(s)[0].items():
            ids = tok(q["model_input"], add_special_tokens=False)["input_ids"]
            w = None if is_chat(q) else word_start(ids)
            if w is None or w == len(ids) - 1: continue
            cut = tok.decode(ids[:w + 1])
            if tok(cut, add_special_tokens=False)["input_ids"] != ids[:w + 1]: dropped += 1; continue
            base = {k: v for k, v in q.items() if k not in ("read_position", "read_token")}
            rows.append(base | {"id": i + "~ws", "model_input": cut})
            if s == "clean": rows.append(base)
    with open("runs/e49/ws_rows.jsonl", "w") as f: f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"{len(rows)} rows ({sum(r['id'].endswith('~ws') for r in rows)} cut), {dropped} cuts dropped: the text does not tokenize back")

def ws_rows():
    """v5 at the last token and at the last word's start, both on NDIF with gpt-6-luna: clean from runs/e49_ws (originals and cuts), cand from runs/cand_v5-rsa2_ndif and the cuts."""
    ws = {r["id"]: r for r in map(json.loads, open("runs/e49_ws/table.jsonl"))}
    last = {r["id"]: r["pass"] for path in ("runs/cand_v5-rsa2_ndif/table.jsonl", "runs/cand2_v5/table.jsonl") for r in map(json.loads, open(path))} | {i: r["pass"] for i, r in ws.items() if not i.endswith("~ws")}
    return [("NDIF", r["family"], i, {"v5 @last": last[i[:-3]], "v5 @word start": r["pass"]}) for i, r in ws.items() if i.endswith("~ws")]

#%% v5 at the word start against v5 at the last token, both on NDIF and judged with gpt-6-luna (after python harness.py judge e49_ws)
if __name__ == "__main__" and sys.argv[1] == "wsreport":
    rows = ws_rows()
    split = {i + "~ws": q.get("split", "") for s in ("clean", "cand", "cand2") for i, q in load(s)[0].items()}
    routes = Counter(r["route"] for r in map(json.loads, open("runs/e49_ws/table.jsonl")))
    print("routes on NDIF:", dict(routes))
    report([(f"clean:{split[i]}" if split[i] else "cand", g, i, p) for _, g, i, p in rows], ["v5 @last", "v5 @word start"], base="v5 @last")
