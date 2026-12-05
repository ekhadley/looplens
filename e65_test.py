#%% E65: future-token templates (e65_fit.py) and a tuned lens. Template settings are chosen on held-out FineWeb (shard 19), then one setting per window is
# scored on the test families with E58's machinery (e58_test.py: the entry's position, clean, broad, cand, cand2 without conj).
#   python e65_test.py grid               held-out hit rates of every template setting and of the other readers -> runs/e65/grid.json, runs/e65/chosen.json
#   python e65_test.py cover              the share of each family's golds that have a template row -> runs/e65/cover.json
#   python e65_test.py table              readouts and luna-table votes of every lens on the test families -> runs/e65_test/table.json
#   python e65_test.py luna <draw> <lineup> ...   lineups scored as submissions with gpt-6-luna -> runs/e65_luna<draw>_<set>_<lineup>/
# A template for token w at one visit is W'(mu_w - mu), with W the whitening map onto the leading k eigenvectors of the state's covariance; a state x (RMS-normed)
# is scored against it from z = W'(x - mu). Rules: dot z.D; cos z.D/|D|; lda z.D - |D|^2/2 (a Gaussian classifier with the shared covariance); ldap adds log(n_w/n).
# shrink multiplies D by max(0, 1 - (k/n_w)/|D|^2), which takes out the part of |D|^2 that sampling noise in mu_w is expected to add.
# The tuned lens is tuned-final-fw20480: for each visit the ridge least-squares affine map from the state to the final state, from cache/stats.safetensors.
import sys
from concurrent.futures import ThreadPoolExecutor
from itertools import product

from huggingface_hub import hf_hub_download
from safetensors import safe_open
from safetensors.torch import load_file, save_file

from mechtools import *

from utils import U, norm, local
from lens_eval.run import evaluate
import e58_test as E
from e65_fit import VISITS, HELD, OUT, shard_targets

E.OUT = "runs/e65_test"  # e58_test's readouts and votes write under its OUT
os.makedirs(f"{E.OUT}/tokens", exist_ok=True)
KS, RULES, MINCS = [64, 128, 256, 512, 1024, 2304], ["dot", "cos", "lda", "ldap"], [10, 30, 100]
rms = lambda h: h * h.pow(2).mean(-1, keepdim=True).rsqrt()

SUMS = load_file(f"{OUT}/sums.safetensors")
EIG = {}
def eig(v):
    if v not in EIG: EIG[v] = t.linalg.eigh(SUMS["cov"][v].cuda())  # ascending eigenvalues
    return EIG[v]

def template(w, v, k, shrink, minc):
    """One visit's templates for window w ("a" next token, "b" later new content tokens): W [d, k], D [rows, k], n [rows], token ids [rows]. v indexes VISITS."""
    keep = SUMS[f"n_{w}"] >= minc
    n, ids = SUMS[f"n_{w}"][keep].cuda().float(), SUMS[f"tok_{w}"][keep].cuda()
    ev, Q = eig(v)
    W = (Q[:, -k:] * ev[-k:].rsqrt()).float()
    D = (SUMS[f"S_{w}"][v][keep].cuda() / n[:, None] - SUMS["mu"][v].cuda().float()) @ W
    if shrink: D = D * (1 - (k / n) / D.pow(2).sum(-1)).clamp(min=0)[:, None]
    return W, D, n, ids

def scores(x, v, W, D, n, rule):
    """[b, rows] for RMS-normed states x [b, d] at visit index v."""
    raw, sq = ((x - SUMS["mu"][v].cuda().float()) @ W) @ D.T, D.pow(2).sum(-1)
    return {"dot": raw, "cos": raw / sq.sqrt().clamp(min=1e-6), "lda": raw - sq / 2, "ldap": raw - sq / 2 + (n / n.sum()).log()}[rule]

def template_lens(visits, w, k, rule, shrink, minc):
    """(lens, visits) for e58_test: lens(model, h) with h [len(visits), d] gives [len(visits), vocab], -inf for tokens with no row."""
    parts = [(VISITS.index(u), *template(w, VISITS.index(u), k, shrink, minc)) for u in visits]
    def lens(model, h):
        out = t.full((len(visits), len(U)), -t.inf, device="cuda")
        for i, (v, W, D, n, ids) in enumerate(parts): out[i, ids] = scores(rms(h[i:i + 1].float()), v, W, D, n, rule)[0]
        return out
    return lens, visits

def tuned_maps():
    """W [V, d, d] and c [V, d] with final = h W + c, for the states entering VISITS (ridge 1e-3 of the mean variance)."""
    path = f"{OUT}/tuned.safetensors"
    if not os.path.exists(path):
        with safe_open(hf_hub_download("eekay/looplens-acts", "cache/stats.safetensors", repo_type="dataset", local_dir="acts/fwcache"), "pt") as f:
            n, my, Ws, cs = int(f.metadata()["n"]), f.get_tensor("sum_y").cuda().double(), [], []
            my = my / n
            for u in VISITS:
                mx = f.get_slice("sum_x")[u].cuda().double() / n
                cxx = f.get_slice("xtx")[u].cuda().double() / n - mx[:, None] * mx[None]
                cxy = f.get_slice("xty")[u].cuda().double() / n - mx[:, None] * my[None]
                W = t.linalg.solve(cxx + 1e-3 * cxx.diagonal().mean() * t.eye(len(mx), device="cuda", dtype=t.float64), cxy)
                Ws.append(W.float().cpu())
                cs.append((my - mx @ W).float().cpu())
        save_file({"W": t.stack(Ws), "c": t.stack(cs)}, path, metadata={"visits": json.dumps(VISITS), "n": str(n)})
    return load_file(path, device="cuda")

def tuned_lens(visits):
    P, idx = tuned_maps(), [VISITS.index(u) for u in visits]
    return (lambda model, h: model.lm_head(norm((t.einsum("vd,vde->ve", h.float(), P["W"][idx]) + P["c"][idx]).bfloat16()))), visits

EARLY = [3, 12]  # read apart from E.VIS's ten visits: the judge takes at most 10 lines per question
def chosen(w, visits): return template_lens(visits, w, **json.load(open(f"{OUT}/chosen.json"))[w])
E.LENSES |= {"tpl_a": lambda: chosen("a", E.VIS), "tpl_b": lambda: chosen("b", E.VIS), "tuned": lambda: tuned_lens(E.VIS), "tpl_a_e": lambda: chosen("a", EARLY), "tpl_b_e": lambda: chosen("b", EARLY), "tuned_e": lambda: tuned_lens(EARLY)}

#%% held-out FineWeb
def heldout():
    """States [n, V, d] (bf16, CPU), next token [n] (-1 none), `.new` targets [n, width] (-1 padded), for shard 19."""
    X = load_file(f"{OUT}/heldout.safetensors")["sources"]
    flat = [x for doc in shard_targets(HELD) for x in doc]
    width = max(len(new) for _, new in flat)
    return X, t.tensor([-1 if nxt is None else nxt for nxt, _ in flat]), t.tensor([new + [-1] * (width - len(new)) for _, new in flat])

def hits(top, A, B):
    """Held-out rates for top-10 ids top [n, 10]: next token at top 1, next token in the top 10, some `.new` target in the top 10."""
    top, A, B = top.cuda(), A.cuda(), B.cuda()
    a10 = (top == A[:, None]).any(-1)
    b10 = (top[:, :, None] == B[:, None, :]).any(-1).any(-1)
    return [float((top[:, 0] == A)[A >= 0].float().mean()), float(a10[A >= 0].float().mean()), float(b10[(B >= 0).any(-1)].float().mean())]

def reader_tops(lens, visits, X):
    """Top 10 [n, len(visits), 10] of an e58_test lens (lens(model, h) with h [len(visits), d]) on states X [n, V, d]."""
    cols = [VISITS.index(v) for v in visits]
    return t.cat([t.stack([lens(local, h.cuda()).float().topk(10).indices for h in X[i:i + 16][:, cols]]).cpu() for i in range(0, len(X), 16)])

if __name__ == "__main__" and sys.argv[1] == "grid":
    X, A, B = heldout()
    out = {"visits": VISITS, "n": len(X), "templates": [], "readers": {}}
    for w, v in product("ab", range(len(VISITS))):
        x = rms(X[:, v].cuda().float())
        for k, shrink, minc in product(KS, [False, True], MINCS):
            W, D, n, ids = template(w, v, k, shrink, minc)
            for rule in RULES:
                top = ids[t.cat([scores(xb, v, W, D, n, rule).topk(10).indices for xb in x.split(2048)])]
                out["templates"].append({"w": w, "visit": VISITS[v], "k": k, "shrink": shrink, "minc": minc, "rule": rule, "rows": len(ids), "hits": hits(top, A, B)})
        print(f"window {w} visit {VISITS[v]} done", flush=True)
    for name in ("logit", "jlens", "new", "next", "tuned"):  # on the first 4,096 held-out positions
        lens, visits = E.LENSES[name]() if name != "tuned" else tuned_lens(VISITS)
        tops = reader_tops(lens, visits, X[:4096])
        out["readers"][name] = {v: hits(tops[:, i], A[:4096], B[:4096]) for i, v in enumerate(visits)}
        print(name, {v: [round(x, 3) for x in h] for v, h in out["readers"][name].items()}, flush=True)
        t.cuda.empty_cache()
    pick = {}
    for w, col in (("a", 1), ("b", 2)):  # the setting with the best mean over visits 43-46 of the window's own top-10 rate
        mean = lambda s: np.mean([r["hits"][col] for r in out["templates"] if r["w"] == w and r["visit"] in (43, 44, 45, 46) and (r["k"], r["shrink"], r["minc"], r["rule"]) == s])
        pick[w] = dict(zip(("k", "shrink", "minc", "rule"), max(product(KS, [False, True], MINCS, RULES), key=mean)))
    json.dump(out, open(f"{OUT}/grid.json", "w"))
    json.dump(pick, open(f"{OUT}/chosen.json", "w"))
    print("chosen", pick)

#%% coverage: a gold has a row when some row token, stripped and lower-cased, equals it
if __name__ == "__main__" and sys.argv[1] == "cover":
    out = {}
    for w, minc in product("ab", MINCS):
        have = {E.VOCAB[i].strip().lower() for i in SUMS[f"tok_{w}"][SUMS[f"n_{w}"] >= minc].tolist()}
        for s, qs in E.QS.items():
            for q in qs.values():
                f = E.family(s, q)
                if f: out.setdefault(f, {}).setdefault(f"{w}{minc}", []).append(q["intermediate"].strip().lower() in have)
    out = {f: {"n": len(next(iter(r.values()))), **{k: round(float(np.mean(x)), 3) for k, x in r.items()}} for f, r in out.items()}
    json.dump({"rows": {f"{w}{m}": int((SUMS[f"n_{w}"] >= m).sum()) for w, m in product("ab", MINCS)}, "families": out}, open(f"{OUT}/cover.json", "w"), indent=1)
    print("rows", {f"{w}{m}": int((SUMS[f"n_{w}"] >= m).sum()) for w, m in product("ab", MINCS)})
    for f, r in out.items(): print(f"{f:12s} " + " ".join(f"{k}={x}" for k, x in r.items()))

#%% the test families
NAMES = ["logit", "jlens", "new", "next", "tuned", "tpl_a", "tpl_b", "tuned_e", "tpl_a_e", "tpl_b_e"]
L = lambda src, vs: [(src, v) for v in vs]
LINEUPS = {f"{R} 43-46": L(R, range(43, 47)) for R in NAMES[:7]} | {f"logit 43-46 + {R} 40-42,47": L("logit", range(43, 47)) + L(R, [40, 41, 42, 47]) for R in ("new", "tpl_b", "tuned")} | {f"{R} 3": L(R, [3]) for R in ("tuned_e", "tpl_a_e", "tpl_b_e")} | {f"{R} 24,36": L(R, [24, 36]) for R in ("logit", "jlens", "tuned", "tpl_a", "tpl_b")}

if __name__ == "__main__" and sys.argv[1] == "table":
    out, unknown = {"lineups": {}, "lines": {}, "n": {}}, {}
    for s, qs in E.QS.items():
        V = {}
        for name in NAMES: V[name], unknown[f"{s}/{name}"] = E.votes(name, s)
        gold = np.array([q["options"].index(q["intermediate"]) for q in qs.values()])
        fams = np.array([E.family(s, q) or "" for q in qs.values()])
        for f in dict.fromkeys(fams):
            if not f: continue
            m = fams == f
            out["n"][f] = int(m.sum())
            out["lineups"][f] = {k: int(E.passes(V, gold, lu)[m].sum()) for k, lu in LINEUPS.items()}
            out["lines"][f] = {name: {v: [int((V[name][m, v] == gold[m]).sum()), float(((V[name][m, v] >= 0) & (V[name][m, v] != gold[m])).sum() / 4)] for v in VISITS if (V[name][:, v] > -2).all()} for name in NAMES}
    out["unknown"] = unknown
    json.dump(out, open(f"{E.OUT}/table.json", "w"), indent=1)
    fams = list(out["n"])
    print(f"{'lineup':32s} " + " ".join(f"{f[:8]:>8s}" for f in fams))
    print(f"{'n':32s} " + " ".join(f"{out['n'][f]:>8d}" for f in fams))
    for k in LINEUPS: print(f"{k:32s} " + " ".join(f"{out['lineups'][f][k]:>8d}" for f in fams))

if __name__ == "__main__" and sys.argv[1] == "luna":
    for name in sys.argv[3:]:
        for s, qs in E.QS.items():
            toks = {src: E.readouts(src, s) for src, _ in LINEUPS[name]}
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[src][i][v]} for src, v in LINEUPS[name]]} for i in qs]
            slug = name.replace(" + ", "+").replace(" ", "_").replace(",", "_")
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e65_luna_{s}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e65_luna{sys.argv[2]}_{s}_{slug}").result()
            print(f"{name} on {s}: calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)
