#%% E97, Tav side: the future lens's lines on the eval families, and what they add to v11m's lineup.
#   python e97_score.py lines            per-line votes of every lens at every visit and both positions under the luna table -> runs/e97/votes.npz; prints per-family line pass rates
#   python e97_score.py lineup           greedy choice of 1 to 3 added lines for v11m's chat route on the "sel" half of the questions (by id hash), recounted on the other half and on all
#   python e97_score.py luna <line> ...  the given lines (<lens>@<visit>) judged with gpt-6-luna on every chat-route question, recounted with v11m's own gpt-6-luna votes -> runs/e97_luna/
# Inputs: runs/e97/tops.safetensors (e97_box.py read; {lens: [n, 48, 2, 10]} token ids, position 0 the entry's, 1 a chat prompt's <|message_model|>), data/e97_eval.jsonl, and v11m's
# harness runs (runs/<run>/rows.jsonl, out/readouts.jsonl, results.jsonl with gpt-6-luna's layer votes).
# A line votes for the option named by its best-ranked option-naming token (none if that token names two), as lens_eval's scoring does; a question passes if the gold has strictly more votes.
import hashlib
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor

from safetensors import safe_open

from mechtools import *

from utils import tok, TableJudge, data
from lens_eval import scoring
from lens_eval.run import evaluate

OUT = os.environ.get("E97_OUT", "runs/e97")
EV = [json.loads(l) for l in open("data/e97_eval.jsonl")]
QS = {}
for run in dict.fromkeys(q["run"] for q in EV): QS |= data.read_questions(f"runs/{run}/rows.jsonl")
IDS = [q["id"] for q in EV]
FAM = np.array([q["family"] for q in EV])
GOLD = np.array([QS[i]["options"].index(QS[i]["intermediate"]) for i in IDS])
SEL = np.array([int(hashlib.sha1(i.encode()).hexdigest(), 16) % 2 == 0 for i in IDS])
WEAK = ["g-poem", "poem", "rba", "assoc", "g-emo", "g-lang", "g-user", "um", "kc", "mlh", "typoh", "mlt", "sc-chat"]
GUARD = ["readout", "multihop", "arith2-eq", "broad", "g-held"]
E92 = ["e92-emoji", "e92-taller", "e92-convert", "e92-speaker", "e92-rhyme", "e92-food", "e92-weather"]
CHAT = [26, 29, 37, 38, 39, 40, 44]
STR = [tok.decode([j]) or tok.convert_ids_to_tokens(j) for j in range(200058)]

def vote_of(tokens, options, names):
    """The option index a line votes for, -1 for none."""
    for x in dict.fromkeys(scoring._norm(x) for x in tokens):
        hit = [k for k, o in enumerate(options) if names(x, o)]
        if hit: return hit[0] if len(hit) == 1 else -1
    return -1

def table_names():
    judge, cache = TableJudge(), {}
    def names(x, o):
        if (x, o) not in cache: cache[x, o] = judge.names(x, o)
        return cache[x, o]
    return judge, names

def v11m_lines():
    """{id: [(layer, tokens)]} and {id: route} from v11m's NDIF readouts."""
    lines, route = {}, {}
    for run in dict.fromkeys(q["run"] for q in EV):
        for s in map(json.loads, open(f"runs/{run}/out/readouts.jsonl")):
            lines[s["id"]] = [(r["layer"], r["tokens"]) for r in s["readouts"]]
            vs = [r["layer"] for r in s["readouts"]]
            route[s["id"]] = "chat" if vs == CHAT else "plain" if len(vs) == 10 else "sum"
    return lines, route

def passes(votes, gold):
    """votes [n, k] option indices (-1 none): plurality pass [n]."""
    count = (votes[:, :, None] == np.arange(5)).sum(1)
    g = count[np.arange(len(count)), gold]
    count[np.arange(len(count)), gold] = -1
    return g > count.max(1)

if sys.argv[1] == "lines":
    judge, names = table_names()
    with safe_open(f"{OUT}/tops.safetensors", "pt") as f:
        assert json.loads(f.metadata()["ids"]) == IDS
        lenses = list(f.keys())
        tops = {k: f.get_tensor(k).numpy() for k in lenses}
    V = np.full((len(IDS), len(lenses), 48, 2), -2, dtype=np.int8)
    for li, name in enumerate(lenses):
        T = tops[name]
        for n, i in enumerate(pbar(IDS, desc=name)):
            opts = QS[i]["options"]
            for v in range(48):
                for p in (0, 1):
                    if T[n, v, p, 0] >= 0: V[n, li, v, p] = vote_of([STR[j] for j in T[n, v, p]], opts, names)
        some = random.Random(0).sample(range(len(IDS)), 400)
        subs = [{"id": IDS[n], "readouts": [{"layer": v, "tokens": [STR[j] for j in T[n, v, 0]]} for v in range(48) if T[n, v, 0, 0] >= 0]} for n in some]
        print(f"{name}: luna has never judged {judge.unknown(QS, subs):.1%} of its tokens (400 questions, every visit, entry position)", flush=True)
    lines, route = v11m_lines()
    VV = np.full((len(IDS), 48), -2, dtype=np.int8)
    for n, i in enumerate(IDS):
        for v, x in lines[i]: VV[n, v] = vote_of(x, QS[i]["options"], names)
    np.savez(f"{OUT}/votes.npz", V=V, lenses=np.array(lenses), v11m=VV, route=np.array([route[i] for i in IDS]))
    # check the recount against evaluate's own luna-table results of v11m (runs/e89_diag/luna-table/<run>_v11m)
    ok = []
    for run in dict.fromkeys(q["run"] for q in EV):
        res = {r["id"]: r["pass"] for r in map(json.loads, open(f"runs/e89_diag/luna-table/{run}_v11m/results.jsonl"))} if os.path.exists(f"runs/e89_diag/luna-table/{run}_v11m/results.jsonl") else {}
        for n, i in enumerate(IDS):
            if i in res:
                vs = VV[n][VV[n] > -2]
                ok.append(bool(passes(vs[None], GOLD[n:n + 1])[0]) == bool(res[i]))
    print(f"v11m recount against evaluate (luna table, possibly an older table): {np.mean(ok):.3f} agree on {len(ok)} questions", flush=True)

def load_votes():
    z = np.load(f"{OUT}/votes.npz")
    return z["V"], list(z["lenses"]), z["v11m"], z["route"]

if sys.argv[1] == "table":  # python e97_score.py table [position 0|1]: per-family line pass rates (the line votes gold) for every lens at its best visits
    V, lenses, VV, route = load_votes()
    p = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    fams = WEAK + GUARD + E92
    good = (V[:, :, :, p] == GOLD[:, None, None])  # [n, L, 48]
    rate = {f: good[FAM == f].mean(0) for f in fams}  # [L, 48]
    weak_mean = np.mean([rate[f] for f in WEAK], 0)
    for li, name in enumerate(lenses):
        best = np.argsort(-weak_mean[li])[:4]
        print(f"{bold}{name}{endc} position {p}: best visits on the weak mean {list(best)} ({', '.join(f'{weak_mean[li, v]:.3f}' for v in best)})")
    json.dump({"lenses": lenses, "rate": {f: r.tolist() for f, r in rate.items()}, "n": {f: int((FAM == f).sum()) for f in fams}}, open(f"{OUT}/line_rates_p{p}.json", "w"))

if sys.argv[1] == "lineup":  # python e97_score.py lineup [lens ...]: candidates are the given lenses (default every E97 lens), at the entry's position
    V, lenses, VV, route = load_votes()
    base = passes(np.where(VV > -2, VV, -1), GOLD)
    mine = [lenses.index(n) for n in sys.argv[2:]] or [li for li, n in enumerate(lenses) if n not in ("logit", "gen", "e58")]
    def recount(on, drop, lines):
        """Passes when the questions of route `on` lose v11m's lines at `drop` and gain `lines` [(lens index, visit)]."""
        keep = np.where(VV > -2, VV, -1).copy()
        keep[np.ix_(route == on, drop)] = -1
        extra = np.stack([np.where(route == on, V[:, li, v, 0], -1) for li, v in lines], 1) if lines else np.full((len(IDS), 1), -1)
        return passes(np.concatenate([keep, extra], 1), GOLD)
    for on, drop, used in (("chat", [], CHAT), ("plain", [12, 24, 36], CHAT)):  # chat: add to v11m's 7 lines; plain: v11m has 10 lines, so gen 12, 24, 36 are swapped out
        m_route = route == on
        start = recount(on, drop, [])
        cands = [(li, v) for li in mine for v in range(48) if v not in used]
        chosen = []
        for k in range(3):
            gain = {c: int((recount(on, drop, chosen + [c]) & SEL & m_route).sum()) for c in cands if c[1] not in {v for _, v in chosen}}
            best = max(gain, key=gain.get)
            chosen.append(best)
            print(f"{on} line {k + 1}: {lenses[best[0]]}@{best[1]}, sel-half passes {gain[best]} (v11m {int((base & SEL & m_route).sum())}, after the drop {int((start & SEL & m_route).sum())})", flush=True)
        for k in range(0 if drop else 1, 4):
            now = recount(on, drop, chosen[:k])
            print(f"{bold}{on} route: v11m{' - gen ' + ','.join(map(str, drop)) if drop else ''}{' + ' if k else ''}{', '.join(f'{lenses[li]}@{v}' for li, v in chosen[:k])}{endc} (route questions; gained / lost against v11m, other half then all):")
            for f in WEAK + GUARD + E92:
                m = (FAM == f) & m_route
                if not m.any(): continue
                print(f"  {f:12s} n {m.sum():4d}  v11m {base[m].mean():.2f} -> {now[m].mean():.2f}  other half +{(now & ~base & m & ~SEL).sum()} -{(~now & base & m & ~SEL).sum()}  all +{(now & ~base & m).sum()} -{(~now & base & m).sum()}")
            m = m_route
            print(f"  {'total':12s} n {m.sum():4d}  other half +{(now & ~base & m & ~SEL).sum()} -{(~now & base & m & ~SEL).sum()}; all +{(now & ~base & m).sum()} -{(~now & base & m).sum()}")
        json.dump([f"{lenses[li]}@{v}" for li, v in chosen], open(f"{OUT}/chosen_{on}.json", "w"))

if sys.argv[1] == "luna":  # python e97_score.py luna <chat|plain> <lens>@<visit> ...: those lines judged by gpt-6-luna on every question of the route, recounted with v11m's gpt-6-luna votes
    on, lines_req = sys.argv[2], [(x.split("@")[0], int(x.split("@")[1])) for x in sys.argv[3:]]
    drop = {"chat": [], "plain": [12, 24, 36]}[on]
    route = np.load(f"{OUT}/votes.npz")["route"]
    with safe_open(f"{OUT}/tops.safetensors", "pt") as f:
        tops = {name: f.get_tensor(name).numpy() for name in dict.fromkeys(n for n, _ in lines_req)}
    ids = [i for i, r in zip(IDS, route) if r == on]
    pos = {i: n for n, i in enumerate(IDS)}
    slug = on + "_" + "_".join(f"{n}@{v}" for n, v in lines_req)
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": [STR[j] for j in tops[n][pos[i], v, 0]]} for n, v in lines_req]} for i in ids]
    out_dir = f"runs/e97_luna/{slug}"
    os.makedirs(out_dir, exist_ok=True)
    print(f"{len(ids)} {on}-route questions; luna has never judged {TableJudge().unknown(QS, subs):.1%} of these tokens", flush=True)
    card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e97_{slug}", model="gpt-6-luna", questions={i: QS[i] for i in ids}, out_dir=out_dir).result()
    res = {r["id"]: r for r in map(json.loads, open(f"{out_dir}/results.jsonl"))}
    failed = sum(r["status"] == "judge_failed" for r in res.values())
    print(f"calls {card['run']['judge_calls_made']}, cost {card['run']['judge_cost_usd']}, judge_failed rows {failed}", flush=True)
    assert failed == 0, failed
    v11 = {}
    for run in dict.fromkeys(q["run"] for q in EV):
        v11 |= {r["id"]: r for r in map(json.loads, open(f"runs/{run}/results.jsonl"))}
    rows = {}
    for i in ids:
        opts, f = QS[i]["options"], QS[i]["family"]
        gold = np.array([opts.index(QS[i]["intermediate"])])
        base_v = [opts.index(o) for layer, o in v11[i]["layer_votes"].items()]
        kept = [opts.index(o) for layer, o in v11[i]["layer_votes"].items() if int(layer) not in drop]
        mine = [opts.index(res[i]["layer_votes"][str(v)]) if str(v) in res[i]["layer_votes"] else -1 for _, v in lines_req]
        b = bool(passes(np.array([base_v + [-1]]), gold)[0])
        r = rows.setdefault(f, {"n": 0, "v11m": 0, "dropped": 0, "with": [0] * len(lines_req), "gained": [0] * len(lines_req), "lost": [0] * len(lines_req), "line_gold": [0] * len(lines_req)})
        r["n"] += 1; r["v11m"] += b
        r["dropped"] += bool(passes(np.array([kept + [-1]]), gold)[0])
        for k in range(len(lines_req)):
            a = bool(passes(np.array([kept + mine[:k + 1] + [-1]]), gold)[0])
            r["with"][k] += a; r["gained"][k] += a and not b; r["lost"][k] += b and not a
            r["line_gold"][k] += int(mine[k] == gold[0])
    print(f"{bold}{'family':12s} {'n':>5s} {'v11m':>5s} {'-drop':>5s}   with the first 1..k lines (gained/lost)   each line alone: votes gold{endc}")
    for f in WEAK + GUARD + E92 + sorted(set(rows) - set(WEAK + GUARD + E92)):
        if f not in rows: continue
        r = rows[f]
        print(f"{f:12s} {r['n']:5d} {r['v11m']:5d} {r['dropped']:5d}   " + "  ".join(f"{w} (+{g}/-{l})" for w, g, l in zip(r["with"], r["gained"], r["lost"])) + f"   {r['line_gold']}")
    json.dump(rows, open(f"{out_dir}/recount.json", "w"), indent=1)

if sys.argv[1] == "poemhard":  # g-poem's hard version (E95, e95_tav.py): the gold against the 4 other endings 64 samples of the model end on most often; string match, per line, at the entry's position
    S = json.load(open("runs/e95/samples64.json"))
    n_sp = lambda w: len(tok(" " + w, add_special_tokens=False)["input_ids"])
    has_word = lambda text, w: re.search(rf"(?<!\w){re.escape(w.lower())}s?(?!\w)", text.lower()) is not None
    hard = {}
    for n, i in enumerate(IDS):
        if FAM[n] != "g-poem": continue
        q = QS[i]
        line = q["prompt"].rstrip("\n").split("\n")[-1]
        alts = [w for w, _ in Counter(x for x in S[i]["sampled"] if x).most_common() if w != q["intermediate"] and w.isalpha() and len(w) >= 2 and n_sp(w) == 1 and not has_word(line, w)][:4]
        if len(alts) == 4: hard[n] = [q["intermediate"], *alts]
    def vote(tokens, options):
        for x in tokens:
            hit = [k for k, o in enumerate(options) if x.strip().lower() == o.lower()]
            if hit: return hit[0]
        return -1
    with safe_open(f"{OUT}/tops.safetensors", "pt") as f:
        tops = {k: f.get_tensor(k).numpy() for k in f.keys()}
    print(f"{len(hard)} hard g-poem questions; per line, share where the line votes gold (string match), visits 36-47")
    for name, T in tops.items():
        r = [np.mean([vote([STR[j] for j in T[n, v, 0]], o) == 0 for n, o in hard.items()]) if T[0, v, 0, 0] >= 0 else float("nan") for v in range(36, 48)]
        print(f"  {name:13s} " + " ".join(f"{v}:{x:.2f}" for v, x in zip(range(36, 48), r)))
