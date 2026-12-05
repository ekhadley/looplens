#%% E58: the later-token reader and its controls on the test families, read at the entry's position (the appended <|content_text|> token for chat, the last token for plain text).
#   python e58_test.py read                 top 10 tokens of every lens at its visits, judged per line with the luna table -> runs/e58_test/
#   python e58_test.py table                single lines and fixed lineups per family (luna table), into runs/e58_test/table.json
#   python e58_test.py luna <lineup> ...    lineups scored as submissions with gpt-6-luna on the target families -> runs/e58_luna_<set>_<lineup>/
# States: runs/sup/<set>_states.safetensors (cstates) for clean, broad and cand; acts/e45/<id>.pt at the last position for cand2 (conj left out, as in E45).
# Nothing here is trained or selected on these questions; the lineups were fixed before any test score was seen.
import sys
from concurrent.futures import ThreadPoolExecutor

from safetensors import safe_open

from mechtools import *

from utils import tok, U, norm, local, logit_lens, fitted_jlens, TableJudge, stratum, data
from lens_eval.run import evaluate

VIS = [24, 36, 40, 41, 42, 43, 44, 45, 46, 47]
OUT = "runs/e58_test"
os.makedirs(f"{OUT}/tokens", exist_ok=True)
VOCAB = tok.batch_decode([[i] for i in range(len(U))])
QS = {s: {i: q for i, q in data.read_questions(f"data/{s}.jsonl").items() if q["family"] != "conj"} for s in ("clean", "broad", "cand", "cand2")}

def family(s, q):
    if s == "clean": return {"readout-entity": "c-entity", "readout-processing": "c-proc", "multihop": "c-hop"}.get(stratum(q)) or {"typo": "c-typo", "multilingual": "c-multi"}.get(q["family"])
    if s == "broad": return "broad-arith" if q["groups"]["kind"].startswith("arith") else "broad"
    if q["family"] == "chain": return f"chain-{q['groups']['kind']}"
    return q["family"]

def states(s):
    """[n, 48, d] at the entry's position, in QS[s] order."""
    if s == "cand2": return t.stack([t.load(f"acts/e45/{i}.pt", mmap=True)[:, -1] for i in QS[s]])
    with safe_open(f"runs/sup/{s}_states.safetensors", "pt") as f:
        ids = json.loads(f.metadata()["ids"])
        H = f.get_tensor("cstates")
    return H[[ids.index(i) for i in QS[s]]]

def e58_lens(variant):
    """A reader from e58_train.py: (lens, visits). lens(model, h) with h [len(visits), d]."""
    with safe_open(f"runs/e58/{variant}.safetensors", "pt", device="cuda") as f:
        P = {k: f.get_tensor(k).float() for k in ("A", "B", "b", "alpha")}
        visits = json.loads(f.metadata()["visits"])
    def lens(model, h):
        h = h.float()
        rms = h * h.pow(2).mean(-1, keepdim=True).rsqrt()
        return model.lm_head((P["alpha"][:, None] * norm(h.bfloat16()).float() + t.einsum("vdr,vre,ve->vd", P["B"], P["A"], rms) + P["b"]).bfloat16())
    return lens, visits

LENSES = {"logit": lambda: (logit_lens, VIS), "jlens": lambda: (fitted_jlens(VIS), VIS), "new": lambda: e58_lens("new"), "all": lambda: e58_lens("all"), "next": lambda: e58_lens("next"), "emb": lambda: e58_lens("emb"), "new12": lambda: e58_lens("new12")}  # new12: the new reader on 12 shards at 5 visits, lr 3e-4 (trained after the first table)

def readouts(name, s):
    path = f"{OUT}/tokens/{s}_{name}.json"
    if not os.path.exists(path):
        lens, visits = LENSES[name]()
        H = states(s)
        out = {}
        for k, i in enumerate(QS[s]):
            top = lens(local, H[k, visits].cuda()).float().topk(10).indices.tolist()
            out[i] = {v: [VOCAB[j] for j in row] for v, row in zip(visits, top)}
        json.dump(out, open(path, "w"), ensure_ascii=False)
    return {i: {int(v): x for v, x in r.items()} for i, r in json.load(open(path)).items()}

def votes(name, s):
    """[n, 48]: the option index each line votes for under the luna table, -1 none, -2 no line."""
    toks, qs = readouts(name, s), QS[s]
    subs = [{"id": i, "readouts": [{"layer": v, "tokens": x} for v, x in toks[i].items()]} for i in qs]
    judge = TableJudge()
    unk = judge.unknown(qs, subs)
    print(f"{s} {name}: luna has never judged {unk:.1%} of these tokens against their options", flush=True)
    ThreadPoolExecutor().submit(evaluate, subs, name=f"e58_{s}_{name}", model="luna-table", judge=judge, questions=qs, out_dir=f"{OUT}/{s}_{name}").result()
    V, ids = np.full((len(qs), 48), -2), list(qs)
    for r in map(json.loads, open(f"{OUT}/{s}_{name}/results.jsonl")):
        for v in toks[r["id"]]:
            o = r["layer_votes"].get(str(v))
            V[ids.index(r["id"]), v] = qs[r["id"]]["options"].index(o) if o else -1
    return V, unk

L = lambda src, vs: [(src, v) for v in vs]
LINEUPS = {"logit 43-46": L("logit", range(43, 47)), "logit 10": L("logit", VIS), "jlens 43-46": L("jlens", range(43, 47)), "emb 0": L("emb", [0]), "logit 43-46 + emb 0": L("logit", range(43, 47)) + L("emb", [0])}
for R in ("new", "all", "next", "jlens"):
    LINEUPS |= {f"{R} 43-46": L(R, range(43, 47)), f"{R} 43-47": L(R, range(43, 48)), f"{R} 10": L(R, VIS), f"logit 43-46 + {R} 40-42,47": L("logit", range(43, 47)) + L(R, [40, 41, 42, 47]), f"logit 43,44 + {R} 45,46": L("logit", [43, 44]) + L(R, [45, 46])}

LINEUPS |= {"new 44-47": L("new", range(44, 48)), "new12 44-47": L("new12", range(44, 48)), "new12 36,44-47": L("new12", [36, 44, 45, 46, 47]), "logit 43,44 + new12 45,46": L("logit", [43, 44]) + L("new12", [45, 46]), "logit 43-46 + new12 36,47": L("logit", range(43, 47)) + L("new12", [36, 47])}  # added after the first table, for new12

def passes(V, gold, lineup):
    cols = np.stack([V[src][:, v] for src, v in lineup], 1)
    assert (cols > -2).all(), lineup
    count = (cols[:, :, None] == np.arange(5)).sum(1)
    g = count[np.arange(len(count)), gold]
    count[np.arange(len(count)), gold] = -1
    return g > count.max(1)

if __name__ == "__main__" and sys.argv[1] == "read":
    for name in LENSES:
        for s in QS:
            readouts(name, s)
        t.cuda.empty_cache()

if __name__ == "__main__" and sys.argv[1] == "table":
    out, unknown = {"lineups": {}, "lines": {}, "n": {}}, {}
    for s, qs in QS.items():
        V = {}
        for name in LENSES: V[name], unknown[f"{s}/{name}"] = votes(name, s)
        gold = np.array([q["options"].index(q["intermediate"]) for q in qs.values()])
        fams = np.array([family(s, q) or "" for q in qs.values()])
        for f in dict.fromkeys(fams):
            if not f: continue
            m = fams == f
            out["n"][f] = int(m.sum())
            out["lineups"][f] = {k: int(passes(V, gold, lu)[m].sum()) for k, lu in LINEUPS.items()}
            out["lines"][f] = {name: {v: [int((V[name][m, v] == gold[m]).sum()), float(((V[name][m, v] >= 0) & (V[name][m, v] != gold[m])).sum() / 4)] for v in ([0] if name == "emb" else [36, 44, 45, 46, 47] if name == "new12" else VIS)} for name in LENSES}  # per line: questions it votes gold, and the mean over the four distractors
    out["unknown"] = unknown
    json.dump(out, open(f"{OUT}/table.json", "w"), indent=1)
    fams = list(out["n"])
    print(f"{'lineup':32s} " + " ".join(f"{f[:8]:>8s}" for f in fams))
    print(f"{'n':32s} " + " ".join(f"{out['n'][f]:>8d}" for f in fams))
    for k in LINEUPS:
        print(f"{k:32s} " + " ".join(f"{out['lineups'][f][k]:>8d}" for f in fams))

TARGET = ("poem", "assoc", "rba", "chain-d3", "mmh", "mlh")
NEXTTOK = ("c-entity", "c-proc", "c-hop", "broad", "broad-arith")
if __name__ == "__main__" and sys.argv[1] == "luna":  # python e58_test.py luna <draw> <families: target|nexttok> <lineup> ...
    draw, fams = sys.argv[2], TARGET if sys.argv[3] == "target" else NEXTTOK
    for name in sys.argv[4:]:
        for s, qs in QS.items():
            qs = {i: q for i, q in qs.items() if family(s, q) in fams}
            if not qs: continue
            toks = {src: readouts(src, s) for src, _ in LINEUPS[name]}
            subs = [{"id": i, "readouts": [{"layer": v, "tokens": toks[src][i][v]} for src, v in LINEUPS[name]]} for i in qs]
            slug = name.replace(" + ", "+").replace(" ", "_").replace(",", "_")
            card = ThreadPoolExecutor().submit(evaluate, subs, name=f"e58_luna_{s}", model="gpt-6-luna", questions=qs, out_dir=f"runs/e58_luna{draw}_{s}_{sys.argv[3]}_{slug}").result()
            print(f"{name} on {s} ({sys.argv[3]}): calls {card['run']['judge_calls_made']}, cost ${card['run']['judge_cost_usd']}", flush=True)
