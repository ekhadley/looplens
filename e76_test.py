#%% E76: eight cells of base (logit, J-lens) x later-token map (none, trained) x FineWeb mean (none, subtracted), on E58's test sets at the entry's position.
#   python e76_test.py held                   held-out FineWeb hit rates (shard 19) of the readers -> runs/e76/held.json
#   python e76_test.py reuse                  the reused cells' readouts -> runs/e76/test/tokens/<set>_<cell>.json
#   python e76_test.py read                   the means, then every cell's top 10 per line -> runs/e76/test/tokens/<set>_<cell>.json
#   python e76_test.py table                  every cell judged per line with the luna table; lineups per family -> runs/e76/table.json
#   python e76_test.py luna <cell|lineup> ... lines judged as one submission with gpt-6-luna on the target and cost families -> runs/e76/luna/<set>_<cell>/
#   python e76_test.py score                  pass rates from the gpt-6-luna verdicts, paired bootstrap intervals -> runs/e76/scores.json
#   python e76_test.py wb <cell> ...          the wrong-bridge set (E66) with gpt-6-luna -> runs/e76/wb_<cell>/; python e76_test.py wbrates -> runs/e76/wb_rates.json
# Cells. logit, jlens: no map, no mean (E58's readouts, reused). logit-m, jlens-m: E70's fw-ml-l1.0-k0 (FineWeb mean of shard 8's first 3,008 positions; E70's readouts, reused, lines 43-47).
# Lmap, Jmap: e76_train.py's readers on the logit and J-lens bases (sup-logit-fwlater19456-r256.new, sup-jlens-fwlater19456-r256.new). Lmap-m, Jmap-m: the same with the mean of their
# log-probabilities over shard 19's first 3,008 positions (held out of their training) subtracted, over the whole vocabulary (k 0, lam 1). e58new: E58's 6-shard reader (reference).
# Controls: Lmap-e, Jmap-e read at visit 3; Jmap-m-shuf, the full stack on another question's state of the same family, judged against this question's options.
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file

from mechtools import *

from utils import U, norm, TableJudge, data
from lens_eval.run import evaluate
from lens_eval.scoring import verified_mapping, layer_votes
import e58_test as E
from e65_fit import shard_targets

OUT = "runs/e76"
E.OUT = f"{OUT}/test"
os.makedirs(f"{E.OUT}/tokens", exist_ok=True)
VIS, VOCAB, QS, family = E.VIS, E.VOCAB, E.QS, E.family
TRAINED = [3, 24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
with safe_open(hf_hub_download("eekay/looplens-jlens", "jlens-final-fw160/jlens.safetensors"), "pt") as f:
    JM = {u: f.get_slice("J_mean")[u].cuda().float() for u in TRAINED}
MAPS = {"Lmap": ("logit", f"{OUT}/logit"), "Jmap": ("jlens", f"{OUT}/jlens"), "e58new": ("logit", "runs/e58/new"), "logit": ("logit", None), "jlens": ("jlens", None)}
TARGET = ("poem", "assoc", "rba", "dm", "mmh", "mlh", "chain-d2", "chain-d3", "c-hop")
COST = ("c-entity", "c-proc", "broad", "broad-arith")
STORY = ("poem", "assoc", "rba")

def reader(kind, visits):
    """f(h [..., len(visits), d]) -> log-probabilities [..., len(visits), vocab]: the base lens (norm(h) or norm(J_v h)) with the reader's map added if it has one."""
    base, path = MAPS[kind]
    Jv = t.stack([JM[v] for v in visits]) if base == "jlens" else None
    if path:
        with safe_open(f"{path}.safetensors", "pt", device="cuda") as f:
            idx = [json.loads(f.metadata()["visits"]).index(v) for v in visits]
            A, B, b, alpha = (f.get_tensor(k).float()[idx] for k in ("A", "B", "b", "alpha"))
    def f(h):
        h = h.cuda().float()
        x = norm((t.einsum("vij,...vj->...vi", Jv, h) if Jv is not None else h).bfloat16()).float()
        if path: x = alpha[:, None] * x + t.einsum("vdr,vre,...ve->...vd", B, A, h * h.pow(2).mean(-1, keepdim=True).rsqrt()) + b
        return (x.bfloat16() @ U.T).float().log_softmax(-1)
    return f

def fw_mean(f, X):
    """The mean of f's log-probabilities over FineWeb states X [n, V, d]."""
    with t.inference_mode(): return sum(f(x).sum(0) for x in X.split(16)) / len(X)

def mean_states(kind):
    """3,008 FineWeb positions at VIS: shard 8's first 188 documents for the untrained lenses (E70's), shard 19's for the maps (held out of their training)."""
    if kind in ("logit", "jlens"):
        with safe_open("acts/fwcache/cache/shard_008_out.safetensors", "pt") as f: return f.get_slice("sources")[:188][:, :, VIS].flatten(0, 1)
    return load_file(f"{OUT}/data/shard_019.safetensors")["sources"][:3008][:, [TRAINED.index(v) for v in VIS]]

def cell_fn(cell, visits):
    """(f, visits) for a cell name: <kind> or <kind>-m."""
    kind, m = cell.removesuffix("-m"), cell.endswith("-m")
    f = reader(kind, visits)
    if not m: return f
    path = f"{OUT}/mean_{kind}.pt"
    if not os.path.exists(path): t.save(fw_mean(reader(kind, VIS), mean_states(kind)).cpu(), path)
    mu = t.load(path).cuda()[[VIS.index(v) for v in visits]]
    return lambda h: f(h) - mu

def top10(f, H):
    with t.inference_mode(): return t.cat([f(x).topk(10).indices.cpu() for x in H.split(16)])

#%% held-out FineWeb
def hits(top, A, B):
    """e65_test.hits: next token at top 1, next token in the top 10, some `.new` target in the top 10, for top-10 ids [n, 10]."""
    a10 = (top == A[:, None]).any(-1)
    b10 = (top[:, :, None] == B[:, None, :]).any(-1).any(-1)
    return [float((top[:, 0] == A)[A >= 0].float().mean()), float(a10[A >= 0].float().mean()), float(b10[(B >= 0).any(-1)].float().mean())]

if __name__ == "__main__" and sys.argv[1] == "held":
    X = load_file(f"{OUT}/data/shard_019.safetensors")["sources"]
    flat = [x for doc in shard_targets(19) for x in doc]
    width = max(len(new) for _, new in flat)
    A, B = t.tensor([-1 if nxt is None else nxt for nxt, _ in flat]), t.tensor([new + [-1] * (width - len(new)) for _, new in flat])
    out = {}
    for kind in ("logit", "jlens", "e58new", "Lmap", "Jmap"):
        vs = VIS if kind == "e58new" else TRAINED
        top = top10(reader(kind, vs), X[:, [TRAINED.index(v) for v in vs]])
        out[kind] = {v: hits(top[:, i], A, B) for i, v in enumerate(vs)}
        print(kind, " ".join(f"{v}: {h[1]:.3f}/{h[2]:.3f}" for v, h in out[kind].items()), flush=True)
    json.dump({"n": len(X), "rates": out, "cols": ["next top1", "next top10", "new top10"]}, open(f"{OUT}/held.json", "w"), indent=1)

#%% readouts
CELLS = ["logit", "jlens", "logit-m", "jlens-m", "Lmap", "Jmap", "Lmap-m", "Jmap-m", "e58new"]
CONTROLS = ["Lmap-e", "Jmap-e", "Jmap-m-shuf"]
def write_tokens(cell, s, toks): json.dump(toks, open(f"{E.OUT}/tokens/{s}_{cell}.json", "w"), ensure_ascii=False)

def shuffled(s):
    """For each question, another question of the same family (a fixed shuffle, then the next one in it)."""
    ids, rng, out = list(QS[s]), np.random.default_rng(0), {}
    for fam in {family(s, q) for q in QS[s].values()}:
        group = [i for i in ids if family(s, QS[s][i]) == fam]
        perm = [group[j] for j in rng.permutation(len(group))]
        out |= {a: b for a, b in zip(perm, perm[1:] + perm[:1])}
    return out

if __name__ == "__main__" and sys.argv[1] == "reuse":  # the reused cells' readouts, in e58_test's format
    for s in QS:
        for c in ("logit", "jlens"): write_tokens(c, s, json.load(open(f"runs/e58_test/tokens/{s}_{c}.json")))
        write_tokens("e58new", s, json.load(open(f"runs/e58_test/tokens/{s}_new.json")))
    for c in ("logit", "jlens"):
        e70 = json.load(open(f"runs/e70/tokens_{c}.json"))["fw-ml-l1.0-k0"]
        for s in QS: write_tokens(f"{c}-m", s, {i: dict(zip(map(str, [43, 44, 45, 46, 47]), e70[i])) for i in QS[s]})

if __name__ == "__main__" and sys.argv[1] == "read":
    for s in QS:
        H, ids = E.states(s), list(QS[s])
        sh = shuffled(s)
        jobs = {c: (cell_fn(c, VIS), VIS, H[:, VIS]) for c in ("Lmap", "Jmap", "Lmap-m", "Jmap-m")}
        jobs |= {"Lmap-e": (cell_fn("Lmap", [3]), [3], H[:, [3]]), "Jmap-e": (cell_fn("Jmap", [3]), [3], H[:, [3]]), "Jmap-m-shuf": (cell_fn("Jmap-m", VIS), VIS, H[[ids.index(sh[i]) for i in ids]][:, VIS])}
        for c, (f, vs, X) in jobs.items():
            top = top10(f, X).tolist()
            write_tokens(c, s, {i: {str(v): [VOCAB[j] for j in row] for v, row in zip(vs, top[k])} for k, i in enumerate(ids)})
        for c in ("logit", "jlens"):  # check: the shard-8 mean recomputed here gives E70's readouts at 43-47
            mine = top10(cell_fn(f"{c}-m", [43, 44, 45, 46, 47]), H[:, [43, 44, 45, 46, 47]]).tolist()
            e70 = json.load(open(f"{E.OUT}/tokens/{s}_{c}-m.json"))
            print(f"{s} {c}-m: top 10 equal to E70's on {np.mean([[VOCAB[j] for j in row] == e70[i][str(v)] for k, i in enumerate(ids) for v, row in zip([43, 44, 45, 46, 47], mine[k])]):.3f} of lines", flush=True)
        print(f"{s} read", flush=True)
        t.cuda.empty_cache()

#%% luna-table sweep
L = lambda src, vs: [(src, v) for v in vs]
LINEUPS = {f"{c} 43-46": L(c, range(43, 47)) for c in CELLS + ["Jmap-m-shuf"]} | {f"{c} 3": L(c, [3]) for c in ("Lmap-e", "Jmap-e")}
LINEUPS |= {f"{a} 43-46 + {m} 40-42,47": L(a, range(43, 47)) + L(m, [40, 41, 42, 47]) for a in ("logit", "jlens", "logit-m", "jlens-m") for m in ("Lmap", "Jmap", "Lmap-m", "Jmap-m")}
LINEUPS |= {f"{c} 44-47": L(c, range(44, 48)) for c in ("Lmap", "Jmap", "Lmap-m", "Jmap-m", "logit-m", "jlens-m")}

if __name__ == "__main__" and sys.argv[1] == "table":
    out, unknown = {"lineups": {}, "lines": {}, "n": {}}, {}
    for s, qs in QS.items():
        V = {}
        for c in CELLS + CONTROLS: V[c], unknown[f"{s}/{c}"] = E.votes(c, s)
        gold = np.array([q["options"].index(q["intermediate"]) for q in qs.values()])
        fams = np.array([family(s, q) or "" for q in qs.values()])
        for fam in dict.fromkeys(fams):
            if not fam: continue
            m = fams == fam
            out["n"][fam] = int(m.sum())
            out["lineups"][fam] = {k: int(E.passes(V, gold, lu)[m].sum()) for k, lu in LINEUPS.items()}
            out["lines"][fam] = {c: {v: int((V[c][m, v] == gold[m]).sum()) for v in range(48) if (V[c][:, v] > -2).all()} for c in CELLS + CONTROLS}
    out["unknown"] = unknown
    json.dump(out, open(f"{OUT}/table.json", "w"), indent=1)
    fams = list(out["n"])
    print(f"{'lineup':34s} " + " ".join(f"{f[:8]:>8s}" for f in fams))
    print(f"{'n':34s} " + " ".join(f"{out['n'][f]:>8d}" for f in fams))
    for k in LINEUPS: print(f"{k:34s} " + " ".join(f"{out['lineups'][f][k]:>8d}" for f in fams))
    print("never judged by luna: " + ", ".join(f"{k} {v:.0%}" for k, v in unknown.items()))

#%% gpt-6-luna. A cell's lines 43-47 are judged as one submission, as E70 judged them (its 43-46 pass rate is then read off the verdicts); a lineup's lines as one submission.
REUSED = {c: f"runs/e70/luna1/{{s}}_{a}" for c, a in (("logit", "logit_base"), ("jlens", "jlens_base"), ("logit-m", "logit_fw-ml-l1.0-k0"), ("e58new", "new_base"))}  # families E58's TARGET + NEXTTOK
E70_FAMS = E.TARGET + E.NEXTTOK
slug = lambda name: name.replace(" + ", "+").replace(" ", "_").replace(",", "_")

if __name__ == "__main__" and sys.argv[1] == "luna":
    only_target = sys.argv[2] == "target"  # python e76_test.py luna target <name> ...: the target families only
    for name in sys.argv[3 if only_target else 2:]:
        lineup = LINEUPS[name] if name in LINEUPS else L(name, [43, 44, 45, 46, 47])
        for s, qs in QS.items():
            fams = [f for f in (TARGET if only_target else TARGET + COST) if not (name in REUSED and f in E70_FAMS)]
            qs = {i: q for i, q in qs.items() if family(s, q) in fams}
            if not qs: continue
            toks = {src: E.readouts(src, s) for src, _ in lineup}
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[src][i][v]} for src, v in lineup]} for i in qs]
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e76_luna_{s}", model="gpt-6-luna", questions=qs, out_dir=f"{OUT}/luna/{s}_{slug(name)}").result()
            failed = sum(json.loads(l)["status"] == "judge_failed" for l in open(f"{OUT}/luna/{s}_{slug(name)}/results.jsonl"))
            print(f"{name} on {s}: {len(qs)} questions, calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}, judge_failed {failed}", flush=True)
            assert failed == 0, "judge failures: stop judging"

def verdicts(name):
    """{id: layer_votes} from every gpt-6-luna run of a cell or lineup."""
    out = {}
    paths = [f"{OUT}/luna/{s}_{slug(name)}/results.jsonl" for s in QS] + ([REUSED[name].format(s=s) + "/results.jsonl" for s in QS] if name in REUSED else [])
    for p in filter(os.path.exists, paths):
        for r in map(json.loads, open(p)):
            assert r["status"] == "judged", (p, r["status"])
            out[r["id"]] = r["layer_votes"]
    return out

FAM = {i: family(s, q) for s in QS for i, q in QS[s].items()}
GOLD = {i: q["intermediate"] for s in QS for i, q in QS[s].items()}
def passed(votes, i, lines):
    count = Counter(votes[str(v)] for v in lines if str(v) in votes)
    return count[GOLD[i]] > max([n for o, n in count.items() if o != GOLD[i]], default=0)

def boot(a, b, fams, n=4000):
    """Mean over fams of the pass-rate difference a - b, and its 95% interval, resampling questions within each family."""
    rng, d = np.random.default_rng(0), {f: np.array([a[i] - b[i] for i in a if FAM[i] == f], float) for f in fams}
    draws = [np.mean([rng.choice(x, len(x)).mean() for x in d.values()]) for _ in range(n)]
    return [float(np.mean([x.mean() for x in d.values()])), *map(float, np.percentile(draws, [2.5, 97.5]))]

if __name__ == "__main__" and sys.argv[1] == "score":
    names = [c for c in CELLS if verdicts(c)] + [k for k in LINEUPS if "+" in k and verdicts(k)]
    P = {}
    for nm in names:
        lines = [v for _, v in LINEUPS[nm]] if nm in LINEUPS else [43, 44, 45, 46]
        V = verdicts(nm)
        P[nm] = {i: passed(V[i], i, lines) for i in V}
    fams = TARGET + COST
    common = set.intersection(*[set(P[c]) for c in CELLS if c != "e58new"])  # the eight cells; other rows (e58new, lineups) are scored on their questions within these
    P = {k: {i: p[i] for i in common if i in p} for k, p in P.items()}
    n = {f: sum(FAM[i] == f for i in common) for f in fams}
    nk = {k: {f: sum(FAM[i] == f for i in p) for f in fams} for k, p in P.items()}
    counts = {k: {f: int(sum(p[i] for i in p if FAM[i] == f)) for f in fams if nk[k][f]} for k, p in P.items()}
    rate = lambda k, fs: float(np.mean([counts[k][f] / nk[k][f] for f in fs])) if all(nk[k][f] for f in fs) else None
    best = {f: max(("jlens", "Lmap", "logit-m"), key=lambda k: counts[k][f]) for f in fams}  # the best single piece per family, chosen on the test
    Pbest = {i: P[best[FAM[i]]][i] for i in common}
    out = {"n": n, "counts": counts, "best_single": best, "story": {k: rate(k, STORY) for k in P}, "target": {k: rate(k, TARGET) for k in P}, "cost": {k: rate(k, COST) for k in P}, "vs_jlens": {}, "vs_best": {}}
    for k in P:
        groups = [(g, fs) for g, fs in (("story", STORY), ("target", TARGET), ("cost", COST), *((f, (f,)) for f in fams)) if all(nk[k][f] for f in fs)]
        out["vs_jlens"][k] = {g: boot(P[k], P["jlens"], fs) for g, fs in groups}
        out["vs_best"][k] = {g: boot(P[k], Pbest, fs) for g, fs in groups}
    json.dump(out, open(f"{OUT}/scores.json", "w"), indent=1)
    print(f"{'':34s}" + "".join(f"{f[:7]:>8s}" for f in fams) + "   story  target    cost")
    print(f"{'n':34s}" + "".join(f"{n[f]:>8d}" for f in fams))
    fmt = lambda x: "  -  " if x is None else f"{x:.3f}"
    for k in P: print(f"{k:34s}" + "".join(f"{counts[k].get(f, '-'):>8}" for f in fams) + f"  {fmt(out['story'][k])}   {fmt(out['target'][k])}   {fmt(out['cost'][k])}")
    print("best single piece per family:", best)
    r3 = lambda d, g: "  -  " if g not in d else f"{d[g][0]:+.3f} [{d[g][1]:+.3f}, {d[g][2]:+.3f}]"
    for k in P: print(f"{k:34s} vs jlens: story {r3(out['vs_jlens'][k], 'story')}, target {r3(out['vs_jlens'][k], 'target')}, cost {r3(out['vs_jlens'][k], 'cost')} | vs best single: story {r3(out['vs_best'][k], 'story')}, target {r3(out['vs_best'][k], 'target')}, cost {r3(out['vs_best'][k], 'cost')}")

#%% the wrong-bridge set (E66): last token, lines 24, 36, 43-46, one gpt-6-luna call per question and cell
WB = {q["id"]: q for q in map(json.loads, open("data/e66_wrongbridge.jsonl"))}
WBV = [24, 36, 43, 44, 45, 46]
WBDIR = lambda c: f"runs/e66/wb_{c}" if c in ("logit", "jlens") else f"{OUT}/wb_{c}"
if __name__ == "__main__" and sys.argv[1] == "wb":
    H = t.stack([t.load(f"acts/e66_wrongbridge/{i}.pt", mmap=True)[WBV, -1] for i in WB])
    qs = data.read_questions("data/e66_wrongbridge.jsonl")
    for c in sys.argv[2:]:
        top = top10(cell_fn(c, WBV), H).tolist()
        subs = [{"id": i, "readouts": [{"layer": v, "tokens": [VOCAB[j] for j in row]} for v, row in zip(WBV, top[k])]} for k, i in enumerate(WB)]
        card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e76_wb_{c}", model="gpt-6-luna", questions=qs, out_dir=WBDIR(c)).result()
        print(f"wb {c}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)

if __name__ == "__main__" and sys.argv[1] == "wbrates":
    rates = {}
    for c in [c for c in CELLS if c != "e58new"]:
        subs = {x["id"]: x["readouts"] for x in map(json.loads, open(f"{WBDIR(c)}/submissions.jsonl"))}
        calls = {x["id"]: x for x in (json.loads(l) for l in open(f"{WBDIR(c)}/judge_calls.jsonl").read().split("\n")[:-1]) if x.get("parsed") is not None}
        named = {}
        for i, q in WB.items():
            m, _ = verified_mapping(calls[i]["parsed"], subs[i], 5)
            named[i] = {x["layer"]: {q["options"][o] for o in m.get(x["layer"], {})} for x in subs[i]}
        for subset, ids in (("weak", list(WB)), ("strong", [i for i in WB if WB[i]["strong"]])):
            r = {}
            for ln in WBV + ["any43-46"]:
                got = lambda i, b: b in named[i][ln] if ln != "any43-46" else any(b in named[i][v] for v in (43, 44, 45, 46))
                r[str(ln)] = [round(float(np.mean([got(i, WB[i][k]) for i in ids])), 3) for k in ("model_bridge", "true_bridge")]
            rates.setdefault(c, {})[subset] = r
        print(c, {s: {ln: v for ln, v in r.items() if ln in ("44", "any43-46")} for s, r in rates[c].items()}, flush=True)
    json.dump(rates, open(f"{OUT}/wb_rates.json", "w"), indent=1)
