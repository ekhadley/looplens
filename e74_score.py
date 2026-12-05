#%% E74, Tav side: score a token dictionary as a lens. A dictionary file holds `rows` [n_visits, 200058, 2304] fp16, a predicted RMS-normed state before each token at each visit,
# with metadata `visits`. Any experiment's dictionary of this format can be scored here (window: a for a next-token dictionary, b for a later-token one; it picks the held-out metric).
#   python e74_score.py heldout <dict> <name> <a|b>   rule and rank chosen on held-out FineWeb (E65's shard 19 states) -> runs/e74/<name>/grid.json, chosen.json
#   python e74_score.py table <dict> <name>          readouts on E58's test families (nearest rows `<name>`, logit top 50 re-ranked `<name>_rr`), luna-table votes -> runs/e74/<name>/table.json
#   python e74_score.py luna <name> <draw> <lineup> ...   lineups judged as submissions with gpt-6-luna on every question -> runs/e74_luna<draw>_<set>_<lineup>/
#   python e74_score.py count <draw> <lineup> ...    pass rate by the count behind the gold's E65 template, beside logit, new, tpl_b -> runs/e74/by_count.json
#   python e74_score.py wb <dict> <name> <reader>    a reader (`<name>` or `<name>_rr`) at 24, 36, 43-46 on the wrong-bridge set, gpt-6-luna -> runs/e74/wb_<reader>/, wb_<reader>.json
# Scoring, as E65: z = W'(x - mu) and D_w = W'(row_w - mu), W the whitening onto the top k eigenvectors of E65's covariance at the visit (runs/e65/sums.safetensors).
# Rules: dot z.D; cos z.D/|D|; lda z.D - |D|^2/2; ldap lda + log((c_w + 1)/sum), c_w the token's count as a target of the window on shards 0-18. minc 1 keeps only tokens with c_w >= 1.
# Control `prior` (runs/e74/prior/chosen.json, written by hand): the log prior alone, no dictionary.
import copy
import sys
from concurrent.futures import ThreadPoolExecutor
from glob import glob
from itertools import product

from safetensors import safe_open

from mechtools import *

from utils import U, norm, local, logit_lens, data
from lens_eval.run import evaluate
from lens_eval.scoring import verified_mapping, layer_votes
import e58_test as E
import e65_test as T
from e65_fit import VISITS as EV, HELD, shard_targets

E.OUT = "runs/e74_test"
os.makedirs(f"{E.OUT}/tokens", exist_ok=True)
for s, n in product(E.QS, ("logit", "jlens", "new", "tpl_a", "tpl_b")):  # baselines' readouts, as E65 cached them
    if not os.path.exists(f"{E.OUT}/tokens/{s}_{n}.json"): os.symlink(os.path.abspath(f"runs/e65_test/tokens/{s}_{n}.json"), f"{E.OUT}/tokens/{s}_{n}.json")
STAGE = sys.argv[1]
KS, RULES, MINCS, NV = [256, 1024, 2304], ["dot", "cos", "lda", "ldap"], [0, 1], len(U)
SEL = [43, 44, 45, 46]
NH = 4096
DEV = os.environ.get("E74_DEV", "cuda")  # cpu when Tav's shared GPU is full
DT = t.float16 if DEV == "cuda" else t.float32

def counts():
    """[2, vocab]: each token's count as a next-token target (a) and as a `.new` target (b) over shards 0-18."""
    path = "runs/e74/counts.pt"
    if not os.path.exists(path):
        c = t.zeros(2, NV, dtype=t.long)
        for s in range(HELD):
            for doc in shard_targets(s):
                for nxt, new in doc:
                    if nxt is not None: c[0, nxt] += 1
                    for j in new: c[1, j] += 1
        t.save(c, path)
    return t.load(path)

EIG = {}
def eig(v):
    """E65's covariance at visit index v, eigendecomposed on the CPU (ascending eigenvalues)."""
    if v not in EIG: EIG[v] = t.linalg.eigh(T.SUMS["cov"][v])
    return EIG[v]

UC, NORM = (U.cpu().float(), copy.deepcopy(norm).cpu().float()) if DEV == "cpu" else (None, None)
def logits(h):
    """The logit lens on raw states h [b, d], on DEV."""
    return NORM(h.float()) @ UC.T if DEV == "cpu" else logit_lens(local, h.cuda().bfloat16()).float()

class Dict:
    """One dictionary file; prep(u, k) gives the whitening W [d, k] and the whitened rows D [vocab, k] (fp16, on the GPU) at visit u."""
    def __init__(self, path):
        self.f = safe_open(path, "pt")
        self.visits = json.loads(self.f.metadata()["visits"])
        self.cache = {}
    def prep(self, u, k):
        if (u, k) not in self.cache:
            self.cache.clear()
            t.cuda.empty_cache()
            ev, Q = eig(EV.index(u))
            W = (Q[:, -k:] * ev[-k:].rsqrt()).float().to(DEV)
            mu = T.SUMS["mu"][EV.index(u)].to(DEV).float()
            rows = self.f.get_slice("rows")[self.visits.index(u)]
            D = t.cat([((rows[i:i + 16384].to(DEV).float() - mu) @ W).to(DT) for i in range(0, NV, 16384)])
            self.cache[(u, k)] = (W, D, D.float().pow(2).sum(-1), mu)
        return self.cache[(u, k)]

def score(dct, u, x, k, rule, minc, window):
    """[b, vocab] fp32 for RMS-normed states x [b, d] at visit u. Rule `prior` is the control: the log prior alone, the same for every state."""
    c = counts()[0 if window == "a" else 1].to(DEV)
    if rule == "prior": return ((c + 1) / (c + 1).sum()).log().float().expand(len(x), -1).clone()
    W, D, sq, mu = dct.prep(u, k)
    x = x.to(DEV)
    raw = (((x - mu) @ W).to(DT) @ D.T).float()
    out = {"dot": lambda: raw, "cos": lambda: raw / sq.sqrt().clamp(min=1e-6), "lda": lambda: raw - sq / 2, "ldap": lambda: raw - sq / 2 + ((c + 1) / (c + 1).sum()).log()}[rule]()
    if minc: out[:, c < minc] = -t.inf
    return out

def top10(dct, u, h, cfg, rerank, window):
    """Top-10 token ids [b, 10] for raw states h [b, d] at visit u: nearest rows, or the logit lens's top 50 re-ranked by the dictionary's score."""
    s = score(dct, u, T.rms(h.float()), cfg["k"], cfg["rule"], cfg["minc"], window)
    if not rerank: return s.topk(10).indices
    cand = logits(h).topk(50).indices.to(DEV)
    return cand.gather(1, s.gather(1, cand).topk(10).indices)

#%% held-out FineWeb
if STAGE == "heldout":
    dct, name, window = Dict(sys.argv[2]), sys.argv[3], sys.argv[4]
    os.makedirs(f"runs/e74/{name}", exist_ok=True)
    X, A, B = (x[:NH] for x in T.heldout())  # the first 4,096 held-out positions, as E65 scored its other readers
    col = 1 if window == "a" else 2
    grid = []
    for u in [v for v in dct.visits if v in SEL]:
        x = T.rms(X[:, EV.index(u)].to(DEV).float())
        for k in KS:
            tops = {cfg: [] for cfg in product(RULES, MINCS)}
            for xb in x.split(512):
                for rule, minc in tops: tops[rule, minc].append(score(dct, u, xb, k, rule, minc, window).topk(10).indices)
            for (rule, minc), tp in tops.items(): grid.append({"visit": u, "k": k, "rule": rule, "minc": minc, "hits": T.hits(t.cat(tp), A, B)})
        print(f"visit {u} done", flush=True)
    json.dump({"window": window, "grid": grid}, open(f"runs/e74/{name}/grid.json", "w"), indent=1)
    mean = lambda c: np.mean([g["hits"][col] for g in grid if (g["k"], g["rule"], g["minc"]) == c])
    best = max(product(KS, RULES, MINCS), key=mean)
    cfg = dict(zip(("k", "rule", "minc"), best))
    per = {}
    for u in dct.visits:  # the chosen setting at every visit, nearest rows and re-ranked
        h = X[:, EV.index(u)].to(DEV)
        per[u] = {f"{'rr' if rr else 'near'}": T.hits(t.cat([top10(dct, u, hb, cfg, rr, window) for hb in h.split(256)]), A, B) for rr in (False, True)}
        print(u, per[u], flush=True)
    json.dump({"window": window, "grid": grid, "per_visit": per}, open(f"runs/e74/{name}/grid.json", "w"), indent=1)
    json.dump(cfg | {"window": window, "dict": sys.argv[2]}, open(f"runs/e74/{name}/chosen.json", "w"))
    print(f"{green}{name}: chosen {cfg}, mean over 43-46 {mean(best):.3f}{endc}")

#%% the test families
def readouts(name):
    """Nearest-row and re-ranked readouts of every question at every dictionary visit, written where e58_test.readouts reads them."""
    cfg = json.load(open(f"runs/e74/{name}/chosen.json"))
    dct = Dict(cfg["dict"])
    path = lambda s, rr: f"{E.OUT}/tokens/{s}_{name}{'_rr' * rr}.json"
    if all(os.path.exists(path(s, rr)) for s in E.QS for rr in (False, True)): return dct.visits
    H = {s: E.states(s) for s in E.QS}
    out = {(s, rr): {i: {} for i in E.QS[s]} for s in E.QS for rr in (False, True)}
    for u in dct.visits:  # visit outermost, so each visit's rows are whitened once
        for (s, rr), o in out.items():
            top = t.cat([top10(dct, u, hb.to(DEV), cfg, rr, cfg["window"]) for hb in H[s][:, u].float().split(256)]).tolist()
            for i, row in zip(E.QS[s], top): o[i][u] = [E.VOCAB[j] for j in row]
        print(f"{name}: visit {u} read", flush=True)
    for (s, rr), o in out.items(): json.dump(o, open(path(s, rr), "w"), ensure_ascii=False)
    return dct.visits

BASE = ["logit", "jlens", "new", "tpl_a", "tpl_b"]
L = lambda src, vs: [(src, v) for v in vs]
def lineups(name, visits):
    out = {}
    for R in BASE + [name, f"{name}_rr"]:
        out[f"{R} 43-46"] = L(R, SEL)
        out[f"{R} 24,36"] = L(R, [24, 36])
    for R in [name, f"{name}_rr"]: out[f"logit 43-46 + {R} 40-42,47"] = L("logit", SEL) + L(R, [40, 41, 42, 47])
    ok = lambda lu: all(src in BASE or v in visits for src, v in lu)
    return {k: lu for k, lu in out.items() if ok(lu)}

if STAGE == "table":
    name = sys.argv[3]
    visits = readouts(name)
    LU = lineups(name, visits)
    names = BASE + [name, f"{name}_rr"]
    out, unknown = {"lineups": {}, "lines": {}, "n": {}}, {}
    for s, qs in E.QS.items():
        V = {}
        for n in names: V[n], unknown[f"{s}/{n}"] = E.votes(n, s)
        gold = np.array([q["options"].index(q["intermediate"]) for q in qs.values()])
        fams = np.array([E.family(s, q) or "" for q in qs.values()])
        for f in dict.fromkeys(fams):
            if not f: continue
            m = fams == f
            out["n"][f] = int(m.sum())
            out["lineups"][f] = {k: int(E.passes(V, gold, lu)[m].sum()) for k, lu in LU.items()}
            out["lines"][f] = {n: {v: int((V[n][m, v] == gold[m]).sum()) for v in visits if (V[n][:, v] > -2).all()} for n in names}
    out["unknown"] = unknown
    json.dump(out, open(f"runs/e74/{name}/table.json", "w"), indent=1)
    fams = list(out["n"])
    print(f"{'lineup':36s} " + " ".join(f"{f[:8]:>8s}" for f in fams))
    print(f"{'n':36s} " + " ".join(f"{out['n'][f]:>8d}" for f in fams))
    for k in LU: print(f"{k:36s} " + " ".join(f"{out['lineups'][f][k]:>8d}" for f in fams))
    print({k: round(v, 3) for k, v in unknown.items() if name in k})

if STAGE == "luna":
    name, draw = sys.argv[2], sys.argv[3]
    LU = lineups(name, json.loads(safe_open(json.load(open(f"runs/e74/{name}/chosen.json"))["dict"], "pt").metadata()["visits"]))
    for lu in sys.argv[4:]:
        for s, qs in E.QS.items():
            toks = {src: E.readouts(src, s) for src, _ in LU[lu]}
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[src][i][v]} for src, v in LU[lu]]} for i in qs]
            slug = lu.replace(" + ", "+").replace(" ", "_").replace(",", "_")
            D = f"runs/e74_luna{draw}_{s}_{slug}"
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e74_luna_{s}", model="gpt-6-luna", questions=qs, out_dir=D).result()
            failed = sum(r["status"] == "judge_failed" for r in map(json.loads, open(f"{D}/results.jsonl")))
            print(f"{lu} on {s}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}, judge_failed {failed}", flush=True)
            assert failed == 0, D

#%% wrong-bridge set (E66 U6): does a reader name the model's bridge or the true one, at any of its lines
if STAGE == "wb":
    name, reader = sys.argv[3], sys.argv[4]
    cfg = json.load(open(f"runs/e74/{name}/chosen.json"))
    dct = Dict(sys.argv[2])
    rows = [json.loads(l) for l in open("data/e66_wrongbridge.jsonl")]
    QS, qs = {q["id"]: q for q in rows}, data.read_questions("data/e66_wrongbridge.jsonl")
    vis = [v for v in [24, 36, 43, 44, 45, 46] if v in dct.visits]
    H = t.stack([t.load(f"acts/e66_wrongbridge/{i}.pt")[:, -1] for i in QS])  # [n, 48, d]
    subs = {i: [] for i in QS}
    for u in vis:
        top = top10(dct, u, H[:, u].float().to(DEV), cfg, reader.endswith("_rr"), cfg["window"]).tolist()
        for i, row in zip(QS, top): subs[i].append({"layer": u, "tokens": [E.VOCAB[j] for j in row]})
    D = f"runs/e74/wb_{reader}"
    card = evaluate([{"id": i, "readouts": subs[i]} for i in qs], name=f"e74_wb_{reader}", model="gpt-6-luna", questions=qs, out_dir=D)
    calls = {c["id"]: c for c in (json.loads(l) for l in open(f"{D}/judge_calls.jsonl").read().split("\n")[:-1]) if c.get("parsed") is not None}
    named = {}
    for i, q in QS.items():
        m, _ = verified_mapping(calls[i]["parsed"], subs[i], 5)
        named[i] = {x["layer"]: {q["options"][o] for o in m.get(x["layer"], {})} for x in subs[i]}
    out = {}
    for subset, ids in [("weak", list(QS)), ("strong", [i for i in QS if QS[i]["strong"]])]:
        for ln in vis + ["any"]:
            got = lambda i, b: (b in named[i][ln]) if ln != "any" else any(b in x for x in named[i].values())
            mb, tb = sum(got(i, QS[i]["model_bridge"]) for i in ids), sum(got(i, QS[i]["true_bridge"]) for i in ids)
            dis = np.mean([np.mean([got(i, o) for o in QS[i]["options"] if o not in (QS[i]["model_bridge"], QS[i]["true_bridge"])]) for i in ids])
            out.setdefault(subset, {})[ln] = {"n": len(ids), "model": round(mb / len(ids), 3), "true": round(tb / len(ids), 3), "distractor": round(float(dis), 3)}
    json.dump(out, open(f"runs/e74/wb_{reader}.json", "w"), indent=1)
    print(f"calls {card['run']['judge_calls_made']}")
    for subset, r in out.items(): print(subset, {ln: f"{v['model']:.2f} / {v['true']:.2f} / {v['distractor']:.2f}" for ln, v in r.items()})

#%% pass rate (gpt-6-luna) by the number of FineWeb positions behind the gold's E65 window (b) template, as runs/e65/by_count.json
if STAGE == "count":  # python e74_score.py count <draw> <lineup> ...
    passes = lambda pattern: {r["id"]: bool(r["pass"]) for d in glob(pattern) for r in map(json.loads, open(f"{d}/results.jsonl"))}
    slug = lambda lu: lu.replace(" + ", "+").replace(" ", "_").replace(",", "_")
    P = json.load(open("runs/e65/luna_pass.json")) | {n: passes(f"runs/e58_luna1_*_{n}_43-46") for n in ("logit", "jlens", "new")} | {lu: passes(f"runs/e74_luna{sys.argv[2]}_*_{slug(lu)}") for lu in sys.argv[3:]}
    nb = {}
    for j, n in zip(T.SUMS["tok_b"].tolist(), T.SUMS["n_b"].tolist()):
        w = E.VOCAB[j].strip().lower()
        nb[w] = max(nb.get(w, 0), n)
    BINS = [("no row", 0, 10), ("10-29", 10, 30), ("30-99", 30, 100), ("100-299", 100, 300), ("300+", 300, 10**9)]
    GROUPS = {"hidden-step (poem, assoc, rba, mmh, mlh, c-hop)": ("poem", "assoc", "rba", "mmh", "mlh", "c-hop"), "c-entity": ("c-entity",), "story (poem, assoc, rba)": ("poem", "assoc", "rba")}
    out = {}
    for g, fams in GROUPS.items():
        ids = [(i, q) for s, qs in E.QS.items() for i, q in qs.items() if E.family(s, q) in fams]
        for b, lo, hi in BINS:
            m = [i for i, q in ids if lo <= nb.get(q["intermediate"].strip().lower(), 0) < hi]
            if m: out.setdefault(g, {})[b] = {"n": len(m), **{k: round(float(np.mean([P[k][i] for i in m if i in P[k]])), 3) for k in ("logit", "new", "tpl_b", *sys.argv[3:]) if any(i in P[k] for i in m)}}
    json.dump(out, open("runs/e74/by_count.json", "w"), indent=1)
    for g, r in out.items():
        print(g)
        for b, v in r.items(): print(f"  {b:8s} " + " ".join(f"{k}={x}" for k, x in v.items()))
    fam = {i: E.family(s, q) for s, qs in E.QS.items() for i, q in qs.items()}
    gold_n = {i: nb.get(q["intermediate"].strip().lower(), 0) for qs in E.QS.values() for i, q in qs.items()}
    FAMS = ["poem", "assoc", "rba", "chain-d3", "mmh", "mlh", "c-hop", "c-entity", "c-proc", "c-typo", "broad", "broad-arith"]
    lt = {n.replace(" 43-46", ""): {f: [int(sum(P[n][i] for i in m)), len(m)] for f in FAMS if (m := [i for i in fam if fam[i] == f and i in P[n]])} for n in ("logit", "jlens", "new", "tpl_a", "tpl_b", *sys.argv[3:])}
    SUBSETS = {"story": lambda i: fam[i] in ("poem", "assoc", "rba"), "entity": lambda i: fam[i] in ("c-hop", "mmh", "mlh", "c-entity"), "hidden, gold has an E65 row": lambda i: fam[i] in GROUPS["hidden-step (poem, assoc, rba, mmh, mlh, c-hop)"] and gold_n[i] >= 10,
               "hidden, no E65 row": lambda i: fam[i] in GROUPS["hidden-step (poem, assoc, rba, mmh, mlh, c-hop)"] and gold_n[i] < 10, "entity+story, gold has an E65 row": lambda i: fam[i] in ("poem", "assoc", "rba", "c-hop", "mmh", "mlh", "c-entity") and gold_n[i] >= 10}
    diffs = {}
    for a in sys.argv[3:]:
        for b in ("tpl_b", "new", "logit"):
            for sub, keep in SUBSETS.items():
                ids = [i for i in fam if keep(i) and i in P[a] and i in P[b]]
                d = np.array([P[a][i] for i in ids], float) - np.array([P[b][i] for i in ids], float)
                bs = d[np.random.default_rng(0).integers(0, len(d), (4000, len(d)))].mean(1)
                diffs[f"{a} - {b}, {sub}"] = {"n": len(ids), "a": int(sum(P[a][i] for i in ids)), "b": int(sum(P[b][i] for i in ids)), "diff": round(float(d.mean()), 3), "ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]}
    json.dump({"families": FAMS, "lineups": lt, "diffs": diffs}, open("runs/e74/luna_table.json", "w"), indent=1)
    for k, v in diffs.items(): print(f"{k:60s} {v}")
    for n, r in lt.items(): print(f"{n:16s} " + " ".join(f"{f}={a}/{b}" for f, (a, b) in r.items()))
